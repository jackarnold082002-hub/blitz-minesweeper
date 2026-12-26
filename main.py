#!/usr/bin/env python3
"""Minesweeper Logic Blitz - cells that are mines / safe in ALL valid placements.

Method (mirrors the reference shape, with boolean reachability instead of
exact placement counts, so no big-integer arithmetic anywhere):

1. Forced-cell deduction sweep to fixpoint: any digit whose remaining
   unknown neighbours must be all mines or all safe settles those cells,
   which shrinks (or removes) the remaining constraints.
2. The still-undecided frontier cells split into components that share
   no digit (union-find over constraints).
3. Each component is enumerated by depth-first search over bitmask
   frontier cells in reading order, pruning on every touched digit's
   running sum / remaining count.  For each mine total k of the
   component we record only two bitmasks: cells that are a mine in some
   k-placement, and cells that are safe in some k-placement.
4. Component mine totals are combined with prefix/suffix set
   convolutions; unconstrained cells (next to no digit) contribute any
   total 0..U.  A cell is a sure mine iff it is a mine in every
   globally compatible combination, and sure safe iff in none.
"""
import sys, os, glob

sys.setrecursionlimit(100000)


def read_input():
    if len(sys.argv) > 1:
        with open(sys.argv[1]) as f:
            return f.read(), None
    ins = glob.glob('/input/*.in')
    if len(ins) == 1:
        with open(ins[0]) as f:
            data = f.read()
        stem = os.path.splitext(os.path.basename(ins[0]))[0]
        return data, '/output/%s.out' % stem
    return sys.stdin.read(), None


def write_output(text, outpath):
    if outpath:
        os.makedirs('/output', exist_ok=True)
        with open(outpath, 'w') as f:
            f.write(text)
    else:
        sys.stdout.write(text)


def solve_board(R, C, M, grid):
    # Unknown cells get ids 0..N-1 in reading order.
    uid = {}
    unknowns = []
    for r in range(R):
        row = grid[r]
        for c in range(C):
            if row[c] == '?':
                uid[(r, c)] = len(unknowns)
                unknowns.append((r, c))
    N = len(unknowns)
    if N == 0:
        return (0, 0)

    # One constraint per revealed digit: (neighbour unknown ids, digit).
    constraints = []
    is_frontier = bytearray(N)
    for r in range(R):
        row = grid[r]
        for c in range(C):
            ch = row[c]
            if '0' <= ch <= '8':
                cells = []
                for dr in (-1, 0, 1):
                    nr = r + dr
                    if nr < 0 or nr >= R:
                        continue
                    nrow = grid[nr]
                    for dc in (-1, 0, 1):
                        if dr == 0 and dc == 0:
                            continue
                        nc = c + dc
                        if 0 <= nc < C and nrow[nc] == '?':
                            i = uid[(nr, nc)]
                            cells.append(i)
                            is_frontier[i] = 1
                if cells:
                    constraints.append((cells, ord(ch) - 48))

    # ---- Phase 1: forced-cell deduction sweep to fixpoint ----
    # assign[i]: -1 undecided, 0 sure safe, 1 sure mine.
    assign = [-1] * N
    changed = True
    while changed:
        changed = False
        for cells, req in constraints:
            known = 0
            open_cells = []
            for i in cells:
                a = assign[i]
                if a == 1:
                    known += 1
                elif a < 0:
                    open_cells.append(i)
            if not open_cells:
                continue
            rest = req - known
            if rest == 0:
                for i in open_cells:
                    assign[i] = 0
                changed = True
            elif rest == len(open_cells):
                for i in open_cells:
                    assign[i] = 1
                changed = True

    forced_mines = 0
    forced_safes = 0
    for a in assign:
        if a == 1:
            forced_mines += 1
        elif a == 0:
            forced_safes += 1

    # Remaining constraints over undecided cells, with adjusted totals.
    rem_constraints = []
    frontier_set = set()
    for cells, req in constraints:
        known = 0
        open_cells = []
        for i in cells:
            a = assign[i]
            if a == 1:
                known += 1
            elif a < 0:
                open_cells.append(i)
        if open_cells:
            rem_constraints.append((open_cells, req - known))
            frontier_set.update(open_cells)

    undecided = [i for i in range(N) if assign[i] < 0]
    frontier = [i for i in undecided if i in frontier_set]
    U = len(undecided) - len(frontier)  # undecided cells next to no digit
    M_left = M - forced_mines

    if not frontier:
        # Only unconstrained cells remain: settled purely by M_left.
        if U == 0:
            return (forced_mines, forced_safes)
        if M_left == U:
            return (forced_mines + U, forced_safes)
        if M_left == 0:
            return (forced_mines, forced_safes + U)
        return (forced_mines, forced_safes)

    # ---- Phase 2: component decomposition (union-find) ----
    parent = {i: i for i in frontier}

    def find(a):
        root = a
        while parent[root] != root:
            root = parent[root]
        while parent[a] != root:
            parent[a], a = root, parent[a]
        return root

    for cells, req in rem_constraints:
        first = cells[0]
        for j in cells[1:]:
            ra, rb = find(first), find(j)
            if ra != rb:
                parent[ra] = rb
    comps = {}
    for i in frontier:
        comps.setdefault(find(i), []).append(i)
    comp_list = list(comps.values())
    comp_of = {}
    for ci, cells in enumerate(comp_list):
        for i in cells:
            comp_of[i] = ci
    comp_constraints = [[] for _ in comp_list]
    for cells, req in rem_constraints:
        comp_constraints[comp_of[cells[0]]].append((cells, req))

    # ---- Phase 3: enumerate each component (boolean reachability) ----
    # Per component: totals = set of achievable mine counts;
    # mine_poss[k] / safe_poss[k] = bitmasks over the component's cells.
    #
    # The per-component search works on bitmask constraints
    # (mask of local cell bits, mines still needed) and, at every node:
    #   * propagates forced cells (a digit needing 0 or all of its
    #     remaining cells settles them at once),
    #   * splits the remaining constraint graph into independent
    #     sub-components and combines their results by total,
    #   * memoises sub-problems, which recur across branches,
    # and only branches (on a cell of the tightest digit) when the
    # remaining graph is one connected piece with no forced cell.
    def solve_component(n, init_cons):
        # init_cons: list of (mask, need).  Returns dict
        # total -> [mine_poss_mask, safe_poss_mask].
        memo = {}

        def apply_fixed(cons, cell, val):
            bit = 1 << cell
            out = []
            for mask, need in cons:
                if mask & bit:
                    mask ^= bit
                    need -= val
                    if need < 0:
                        return None
                    if mask == 0:
                        if need != 0:
                            return None
                        continue
                out.append((mask, need))
            return out

        def propagate(cons):
            # Returns (cons, fixed_mines, fixed_mine_mask,
            # fixed_safe_mask) or None on contradiction.  `cons` is
            # rewritten with all forced cells removed.
            fm = 0
            fmm = 0
            fsm = 0
            cons = list(cons)
            while True:
                forced = {}
                bad = False
                for mask, need in cons:
                    cnt = mask.bit_count()
                    if need == 0:
                        val = 0
                    elif need == cnt:
                        val = 1
                    else:
                        continue
                    mm = mask
                    while mm:
                        b = mm & -mm
                        cell = b.bit_length() - 1
                        if cell in forced and forced[cell] != val:
                            bad = True
                            break
                        forced[cell] = val
                        mm ^= b
                    if bad:
                        break
                if bad:
                    return None
                if not forced:
                    return (cons, fm, fmm, fsm)
                for cell, val in forced.items():
                    if val:
                        fm += 1
                        fmm |= 1 << cell
                    else:
                        fsm |= 1 << cell
                    cons = apply_fixed(cons, cell, val)
                    if cons is None:
                        return None

        def combine(a, b):
            # Convolution of two independent sub-results.
            out = {}
            for ka, (ma, sa) in a.items():
                for kb, (mb, sb) in b.items():
                    k = ka + kb
                    mm = ma | mb
                    ss = sa | sb
                    if k in out:
                        out[k][0] |= mm
                        out[k][1] |= ss
                    else:
                        out[k] = [mm, ss]
            return out

        def solve(cons):
            # cons: tuple of (mask, need), sorted, no forced cell.
            key = cons
            hit = memo.get(key)
            if hit is not None:
                return hit
            # Split into connected groups of constraints with a
            # union-find over cells (linear in the total mask size,
            # not quadratic in the number of constraints).
            parent = list(range(len(cons)))

            def find_root(a):
                while parent[a] != a:
                    parent[a] = parent[parent[a]]
                    a = parent[a]
                return a

            owner = {}
            for i in range(len(cons)):
                mm = cons[i][0]
                while mm:
                    b = mm & -mm
                    cell = b.bit_length() - 1
                    mm ^= b
                    if cell in owner:
                        ra, rb = find_root(i), find_root(owner[cell])
                        if ra != rb:
                            parent[ra] = rb
                    else:
                        owner[cell] = i
            by_root = {}
            for i in range(len(cons)):
                by_root.setdefault(find_root(i), []).append(cons[i])
            groups = list(by_root.values())
            if len(groups) > 1:
                result = {0: [0, 0]}
                for g in groups:
                    # Sublists of `cons` keep the canonical (initial
                    # sorted) order, so they are valid memo keys as-is.
                    result = combine(result, solve(tuple(g)))
                memo[key] = result
                return result
            # One connected piece: branch on a cell of the tightest
            # digit (least slack), trying safe then mine.
            best_mask = 0
            best_slack = 99
            for mask, need in cons:
                cnt = mask.bit_count()
                slack = need if need < cnt - need else cnt - need
                if slack < best_slack:
                    best_slack = slack
                    best_mask = mask
            cell = (best_mask & -best_mask).bit_length() - 1
            result = {}
            for val in (0, 1):
                sub = apply_fixed(list(cons), cell, val)
                if sub is None:
                    continue
                prop = propagate(sub)
                if prop is None:
                    continue
                sub_cons, fm, fmm, fsm = prop
                if sub_cons:
                    sub_res = solve(tuple(sub_cons))
                else:
                    sub_res = {0: [0, 0]}
                # Shift the sub-result by everything fixed on the way
                # (the branched cell plus propagation's forced cells).
                base_m = fmm | ((1 << cell) if val else 0)
                base_s = fsm | (0 if val else (1 << cell))
                base_k = fm + val
                for k, (mm, ss) in sub_res.items():
                    kk = k + base_k
                    nm = mm | base_m
                    ns = ss | base_s
                    if kk in result:
                        result[kk][0] |= nm
                        result[kk][1] |= ns
                    else:
                        result[kk] = [nm, ns]
            memo[key] = result
            return result

        prop = propagate(init_cons)
        if prop is None:
            return {}
        cons, fm, fmm, fsm = prop
        if not cons:
            return {fm: [fmm, fsm]}
        res = solve(tuple(sorted(cons)))
        out = {}
        for k, (mm, ss) in res.items():
            out[k + fm] = [mm | fmm, ss | fsm]
        return out

    comp_totals = []
    comp_mine_poss = []
    comp_safe_poss = []
    for ci, cells in enumerate(comp_list):
        local = {g: k for k, g in enumerate(cells)}
        init_cons = []
        for cs, req in comp_constraints[ci]:
            mask = 0
            for g in cs:
                mask |= 1 << local[g]
            init_cons.append((mask, req))
        res = solve_component(len(cells), init_cons)
        comp_totals.append(set(res.keys()))
        comp_mine_poss.append({k: v[0] for k, v in res.items()})
        comp_safe_poss.append({k: v[1] for k, v in res.items()})

    # ---- Phase 4: combine component totals under exactly M_left ----
    ncomp = len(comp_list)

    def convolve_sets(a, b):
        out = set()
        for x in a:
            for y in b:
                out.add(x + y)
        return out

    prefix = [{0}]
    for ci in range(ncomp):
        prefix.append(convolve_sets(prefix[-1], comp_totals[ci]))
    suffix = [None] * (ncomp + 1)
    suffix[ncomp] = {0}
    for ci in range(ncomp - 1, -1, -1):
        suffix[ci] = convolve_sets(comp_totals[ci], suffix[ci + 1])
    frontier_totals = prefix[ncomp]

    # Totals the whole board can still reach (sanity: M_left must be one).
    # For each component, the set of totals achievable by everything else
    # (other components + unconstrained cells).
    always_mine = forced_mines
    always_safe = forced_safes
    for ci, cells in enumerate(comp_list):
        others = convolve_sets(prefix[ci], suffix[ci + 1])
        # others_plus_u[t] == True iff t = o + u for o in others, 0<=u<=U.
        # As a set of achievable sums:
        others_u = set()
        for o in others:
            for u in range(U + 1):
                others_u.add(o + u)
        mine_poss = comp_mine_poss[ci]
        safe_poss = comp_safe_poss[ci]
        # Compatible totals for this component: k with M_left-k in others_u.
        compat = [k for k in comp_totals[ci] if (M_left - k) in others_u]
        if not compat:
            continue
        # A cell is a sure mine iff it is a mine in EVERY compatible
        # placement: for each compatible total k it must be a mine in
        # all k-placements, i.e. never safe in one (full ^ safe_poss[k]
        # is exactly the cells that are mines in every k-placement).
        # Sure safe is the dual, using mine_poss.
        full = (1 << len(cells)) - 1
        all_mine_mask = None
        all_safe_mask = None
        for k in compat:
            mm = full ^ safe_poss.get(k, 0)
            sm = full ^ mine_poss.get(k, 0)
            all_mine_mask = mm if all_mine_mask is None else (all_mine_mask & mm)
            all_safe_mask = sm if all_safe_mask is None else (all_safe_mask & sm)
        always_mine += all_mine_mask.bit_count()
        always_safe += all_safe_mask.bit_count()

    # Unconstrained cells: all alike.  One specific cell is a mine in
    # some global placement iff some frontier total f and some u>=1 with
    # f + u == M_left and u-1 <= U-1; safe in some iff some u <= U-1.
    if U > 0:
        can_mine = False
        can_safe = False
        for f in frontier_totals:
            u = M_left - f
            if 1 <= u <= U:
                can_mine = True
            if 0 <= u <= U - 1:
                can_safe = True
        if not can_mine:
            always_safe += U
        if not can_safe:
            always_mine += U

    return (always_mine, always_safe)


def main():
    data, outpath = read_input()
    lines = data.strip().splitlines()
    if not lines:
        return
    T = int(lines[0].strip())
    idx = 1
    out = []
    for _ in range(T):
        while idx < len(lines) and lines[idx].strip() == '':
            idx += 1
        R, C, M = map(int, lines[idx].split()); idx += 1
        grid = []
        for i in range(R):
            grid.append(lines[idx].rstrip('\n')); idx += 1
        a, b = solve_board(R, C, M, grid)
        out.append('%d %d' % (a, b))
    write_output('\n'.join(out) + '\n', outpath)


if __name__ == '__main__':
    main()
