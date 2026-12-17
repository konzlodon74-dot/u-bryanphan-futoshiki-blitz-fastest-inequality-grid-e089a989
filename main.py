#!/usr/bin/env python3
"""Futoshiki solver: bitmask domains, inequality bound propagation,
hidden-single detection, and MRV backtracking."""
import os
import sys
from collections import deque


def build_tables(n, edges):
    """Precompute peers, inequality adjacency, and chain bounds."""
    cells = n * n
    peers = []
    for r in range(n):
        for c in range(n):
            ps = [r * n + cc for cc in range(n) if cc != c]
            ps += [rr * n + c for rr in range(n) if rr != r]
            peers.append(ps)
    greater = [[] for _ in range(cells)]  # greater[a]: cells b with a < b
    lesser = [[] for _ in range(cells)]   # lesser[b]: cells a with a < b
    indeg = [0] * cells
    for a, b in edges:
        greater[a].append(b)
        lesser[b].append(a)
        indeg[b] += 1
    # Longest chain ending at / starting from each cell (DAG bounds):
    # a cell at depth d in a chain must be >= d+1, and <= n - height.
    depth = [0] * cells
    height = [0] * cells
    order = []
    q = deque(i for i in range(cells) if indeg[i] == 0)
    indeg2 = indeg[:]
    while q:
        a = q.popleft()
        order.append(a)
        for b in greater[a]:
            if depth[a] + 1 > depth[b]:
                depth[b] = depth[a] + 1
            indeg2[b] -= 1
            if indeg2[b] == 0:
                q.append(b)
    for a in reversed(order):
        for b in greater[a]:
            if height[b] + 1 > height[a]:
                height[a] = height[b] + 1
    units = []
    for r in range(n):
        units.append([r * n + c for c in range(n)])
    for c in range(n):
        units.append([r * n + c for r in range(n)])
    return peers, greater, lesser, depth, height, units


def solve_one(n, givens, edges):
    cells = n * n
    full = (1 << n) - 1
    peers, greater, lesser, depth, height, units = build_tables(n, edges)
    # higher[v]: bits for values > v ; lower[v]: bits for values < v
    higher = [full & ~((1 << v) - 1) for v in range(n + 2)]
    lower = [((1 << (v - 1)) - 1) & full if v >= 1 else 0 for v in range(n + 2)]

    dom0 = []
    for i in range(cells):
        g = givens[i]
        if g:
            dom0.append(1 << (g - 1))
        else:
            lo = depth[i] + 1
            hi = n - height[i]
            dom0.append(full & higher[lo - 1] & lower[hi + 1])

    def propagate(dom, stack):
        """Prune domains in place; return False on contradiction."""
        while True:
            while stack:
                i = stack.pop()
                d = dom[i]
                if d == 0:
                    return False
                if d & (d - 1) == 0:  # singleton: clear value from peers
                    for p in peers[i]:
                        pd = dom[p]
                        if pd & d:
                            if pd == d:
                                return False
                            nd = pd & ~d
                            if nd == 0:
                                return False
                            dom[p] = nd
                            stack.append(p)
                mn = (d & -d).bit_length()  # smallest possible value
                mx = d.bit_length()         # largest possible value
                hm = higher[mn]
                for b in greater[i]:  # i < b, so b > mn
                    bd = dom[b]
                    nd = bd & hm
                    if nd != bd:
                        if nd == 0:
                            return False
                        dom[b] = nd
                        stack.append(b)
                lm = lower[mx]
                for a in lesser[i]:  # a < i, so a < mx
                    ad = dom[a]
                    nd = ad & lm
                    if nd != ad:
                        if nd == 0:
                            return False
                        dom[a] = nd
                        stack.append(a)
            # Hidden singles per row/column, via bitwise once/twice masks.
            found = False
            for unit in units:
                once = 0
                twice = 0
                assigned = 0
                for i in unit:
                    d = dom[i]
                    twice |= once & d
                    once |= d
                    if d & (d - 1) == 0:
                        assigned |= d
                if once != full:
                    return False
                hidden = once & ~twice & ~assigned
                while hidden:
                    bit = hidden & -hidden
                    hidden ^= bit
                    for i in unit:
                        if dom[i] & bit:
                            dom[i] = bit
                            stack.append(i)
                            found = True
                            break
            if not found:
                return True

    def search(dom, seeds):
        if not propagate(dom, seeds):
            return None
        # MRV: unfilled cell with fewest candidates.
        best = -1
        best_count = n + 1
        for i in range(cells):
            d = dom[i]
            if d & (d - 1):
                cnt = d.bit_count()
                if cnt < best_count:
                    best_count = cnt
                    best = i
                    if cnt == 2:
                        break
        if best < 0:
            return dom
        d = dom[best]
        while d:
            bit = d & -d
            d ^= bit
            child = dom[:]
            child[best] = bit
            got = search(child, [best])
            if got is not None:
                return got
        return None

    solved = search(dom0, list(range(cells)))
    return [d.bit_length() for d in solved]


def process(data):
    it = iter(data.split())
    try:
        t = int(next(it))
    except StopIteration:
        return ""
    out_lines = []
    for _ in range(t):
        n = int(next(it))
        k = int(next(it))
        givens = [int(next(it)) for _ in range(n * n)]
        edges = []
        for _ in range(k):
            r1 = int(next(it)); c1 = int(next(it))
            r2 = int(next(it)); c2 = int(next(it))
            edges.append((r1 * n + c1, r2 * n + c2))
        vals = solve_one(n, givens, edges)
        for r in range(n):
            out_lines.append(" ".join(map(str, vals[r * n:(r + 1) * n])))
    return "\n".join(out_lines) + ("\n" if out_lines else "")


def main(argv):
    in_dir = argv[1] if len(argv) > 1 else "/input"
    out_dir = argv[2] if len(argv) > 2 else "/output"
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = os.listdir(in_dir)
    except FileNotFoundError:
        return 0
    for name in sorted(names):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "rb") as fh:
            data = fh.read()
        result = process(data)
        with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as fh:
            fh.write(result)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
