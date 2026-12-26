#!/usr/bin/env python3
"""Minesweeper Logic Blitz - cells that are mines / safe in ALL valid placements."""
import sys, os, glob
from math import comb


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
    unknowns = [(r, c) for r in range(R) for c in range(C) if grid[r][c] == '?']
    uid = {cell: i for i, cell in enumerate(unknowns)}
    constraints = []  # (list of unknown indices, required sum)
    frontier_set = set()
    for r in range(R):
        for c in range(C):
            ch = grid[r][c]
            if ch.isdigit():
                req = int(ch)
                cells = []
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        if dr == 0 and dc == 0:
                            continue
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < R and 0 <= nc < C and grid[nr][nc] == '?':
                            cells.append(uid[(nr, nc)])
                            frontier_set.add(uid[(nr, nc)])
                constraints.append((cells, req))
    frontier = sorted(frontier_set)
    unconstrained = [i for i in range(len(unknowns)) if i not in frontier_set]
    U = len(unconstrained)

    # components of frontier via shared constraints
    parent = {i: i for i in frontier}
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    for cells, req in constraints:
        for j in cells[1:]:
            union(cells[0], j)
    comps = {}
    for i in frontier:
        comps.setdefault(find(i), []).append(i)
    comp_list = list(comps.values())
    comp_of = {}
    for ci, cells in enumerate(comp_list):
        for i in cells:
            comp_of[i] = ci
    comp_constraints = [[] for _ in comp_list]
    for cells, req in constraints:
        if cells:
            comp_constraints[comp_of[cells[0]]].append((cells, req))

    # enumerate each component with backtracking + pruning
    comp_counts = []       # list of dict mine_total -> #solutions
    comp_cell_counts = []  # list of dict cell_global_idx -> dict mine_total -> #solutions where cell is mine
    for ci, cells in enumerate(comp_list):
        local = {g: k for k, g in enumerate(cells)}
        cons = [([local[g] for g in cs], req) for cs, req in comp_constraints[ci]]
        cell_cons = [[] for _ in cells]
        for k, (cs, req) in enumerate(cons):
            for v in cs:
                cell_cons[v].append(k)
        k = len(cells)
        assign = [0] * k
        csum = [0] * len(cons)
        crem = [len(cs) for cs, _ in cons]
        counts = {}
        cell_counts = {g: {} for g in cells}
        order = sorted(range(k), key=lambda v: -len(cell_cons[v]))

        sys.setrecursionlimit(10000)
        def bt(pos, mines):
            if pos == k:
                if all(csum[t] == cons[t][1] for t in range(len(cons))):
                    counts[mines] = counts.get(mines, 0) + 1
                    for v in range(k):
                        if assign[v]:
                            d = cell_counts[cells[v]]
                            d[mines] = d.get(mines, 0) + 1
                return
            v = order[pos]
            for val in (0, 1):
                ok = True
                assign[v] = val
                for t in cell_cons[v]:
                    csum[t] += val; crem[t] -= 1
                    req = cons[t][1]
                    if csum[t] > req or csum[t] + crem[t] < req:
                        ok = False
                if ok:
                    bt(pos + 1, mines + val)
                for t in cell_cons[v]:
                    csum[t] -= val; crem[t] += 1
                assign[v] = 0
        bt(0, 0)
        comp_counts.append(counts)
        comp_cell_counts.append(cell_counts)

    # convolutions
    def convolve(a, b):
        out = {}
        for ka, va in a.items():
            for kb, vb in b.items():
                out[ka + kb] = out.get(ka + kb, 0) + va * vb
        return out
    ncomp = len(comp_list)
    prefix = [{0: 1}]
    for ci in range(ncomp):
        prefix.append(convolve(prefix[-1], comp_counts[ci]))
    suffix = [None] * (ncomp + 1)
    suffix[ncomp] = {0: 1}
    for ci in range(ncomp - 1, -1, -1):
        suffix[ci] = convolve(comp_counts[ci], suffix[ci + 1])
    frontier_total = prefix[ncomp]  # dict total_frontier_mines -> #ways

    unconstr_dist = {u: comb(U, u) for u in range(U + 1)}
    total_solutions = 0
    for fm, ways in frontier_total.items():
        need = M - fm
        if need in unconstr_dist:
            total_solutions += ways * unconstr_dist[need]
    if total_solutions == 0:
        return (0, 0)

    always_mine = 0
    always_safe = 0
    # frontier cells
    for ci, cells in enumerate(comp_list):
        others = convolve(prefix[ci], suffix[ci + 1])  # other comps
        # others combined with unconstrained
        others_u = {}
        for om, ow in others.items():
            for u in range(U + 1):
                others_u[om + u] = others_u.get(om + u, 0) + ow * comb(U, u)
        for g in cells:
            mine_ways = 0
            for m_i, cnt in comp_cell_counts[ci].get(g, {}).items():
                need = M - m_i
                if need in others_u:
                    mine_ways += cnt * others_u[need]
            if mine_ways == total_solutions:
                always_mine += 1
            elif mine_ways == 0:
                always_safe += 1
    # unconstrained cells
    if U > 0:
        # for a specific unconstrained cell: mine_ways = sum_u C(U-1,u-1)*frontier_total[M-u]
        mine_ways_u = 0
        for u in range(1, U + 1):
            fm = M - u
            if fm in frontier_total:
                mine_ways_u += comb(U - 1, u - 1) * frontier_total[fm]
        if mine_ways_u == total_solutions:
            always_mine += U
        elif mine_ways_u == 0:
            always_safe += U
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
