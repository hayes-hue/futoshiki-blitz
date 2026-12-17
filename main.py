"""Futoshiki Blitz solver.

Reads a batch of Futoshiki puzzles (Latin square + inequality clues) from
/input/<id>.in and writes the solved grids to /output/<id>.out.  When no
input file is present it reads standard input and writes standard output,
which makes the public sample runnable by hand.

Method: bitmask domains per cell, constraint propagation (singleton
elimination in rows/columns, inequality bound propagation through empty
cells, hidden singles), then depth-first search branching on the
minimum-remaining-values cell.
"""

import os
import sys
from glob import glob


_STRUCTURES = {}


def _structures(n):
    """Peers and units for an n x n board, built once per board size."""
    cached = _STRUCTURES.get(n)
    if cached is not None:
        return cached
    peers = []
    for r in range(n):
        for c in range(n):
            ps = [r * n + cc for cc in range(n) if cc != c]
            ps += [rr * n + c for rr in range(n) if rr != r]
            peers.append(tuple(ps))
    units = []
    for r in range(n):
        units.append(tuple(r * n + c for c in range(n)))
    for c in range(n):
        units.append(tuple(r * n + c for r in range(n)))
    cached = (tuple(peers), tuple(units))
    _STRUCTURES[n] = cached
    return cached


def solve_one(n, grid, ineq):
    """Return the solved grid as a flat list of n*n ints, or None."""
    size = n * n
    full = (1 << n) - 1
    peers, units = _structures(n)

    # less[i]: cells that must be greater than i; greater[i]: cells that
    # must be smaller than i.
    less = [[] for _ in range(size)]
    greater = [[] for _ in range(size)]
    for a, b in ineq:
        less[a].append(b)
        greater[b].append(a)
    degree = [len(less[i]) + len(greater[i]) for i in range(size)]

    # Longest inequality chains give initial value bounds for every cell:
    # a cell with a chain of L smaller cells below it is at least L+1, and
    # a cell with a chain of U larger cells above it is at most n-U.
    lo = [0] * size
    hi = [0] * size
    for _ in range(size):
        changed = False
        for a, b in ineq:
            if lo[b] < lo[a] + 1:
                lo[b] = lo[a] + 1
                changed = True
            if hi[a] < hi[b] + 1:
                hi[a] = hi[b] + 1
                changed = True
        if not changed:
            break

    domains0 = []
    for i in range(size):
        v = grid[i]
        if v:
            domains0.append(1 << (v - 1))
        else:
            mask = full & ~((1 << lo[i]) - 1) & ((1 << (n - hi[i])) - 1)
            domains0.append(mask)

    def propagate(dom, stack):
        """Shrink domains in place; stack holds cells whose domain changed.

        Returns False on a contradiction.
        """
        in_stack = bytearray(size)
        for i in stack:
            in_stack[i] = 1
        while True:
            while stack:
                i = stack.pop()
                in_stack[i] = 0
                d = dom[i]
                if d == 0:
                    return False
                if d & (d - 1) == 0:
                    # Singleton: no peer may take this value.
                    nd_bit = ~d
                    for p in peers[i]:
                        pd = dom[p]
                        if pd & d:
                            pd &= nd_bit
                            if pd == 0:
                                return False
                            dom[p] = pd
                            if not in_stack[p]:
                                stack.append(p)
                                in_stack[p] = 1
                # Inequality bounds: i < b  =>  b > min(i), i < max(b).
                low_bit = d & -d
                # Values <= min(i) are forbidden for cells greater than i.
                forbid_b = (low_bit << 1) - 1
                for b in less[i]:
                    bd = dom[b]
                    nb = bd & ~forbid_b
                    if nb != bd:
                        if nb == 0:
                            return False
                        dom[b] = nb
                        if not in_stack[b]:
                            stack.append(b)
                            in_stack[b] = 1
                high_bit = 1 << (d.bit_length() - 1)
                # Values >= max(i) are forbidden for cells smaller than i.
                keep_a = high_bit - 1
                for a in greater[i]:
                    ad = dom[a]
                    na = ad & keep_a
                    if na != ad:
                        if na == 0:
                            return False
                        dom[a] = na
                        if not in_stack[a]:
                            stack.append(a)
                            in_stack[a] = 1
            # Hidden singles: a value that fits in only one cell of a unit
            # must go there; a value that fits nowhere is a contradiction.
            progressed = False
            for unit in units:
                seen_once = 0
                seen_twice = 0
                for i in unit:
                    d = dom[i]
                    seen_twice |= seen_once & d
                    seen_once |= d
                if seen_once != full:
                    return False
                singles = seen_once & ~seen_twice
                while singles:
                    bit = singles & -singles
                    singles ^= bit
                    for i in unit:
                        if dom[i] & bit:
                            if dom[i] != bit:
                                dom[i] = bit
                                stack.append(i)
                                in_stack[i] = 1
                                progressed = True
                            break
            if not progressed:
                return True

    def search(dom):
        # Pick the unfilled cell with fewest candidates (MRV), breaking
        # ties toward the cell in the most inequality clues.
        best = -1
        best_count = n + 1
        best_degree = -1
        for i in range(size):
            d = dom[i]
            if d & (d - 1):
                cnt = d.bit_count()
                if cnt < best_count or (cnt == best_count and degree[i] > best_degree):
                    best = i
                    best_count = cnt
                    best_degree = degree[i]
                    if cnt == 2 and degree[i] >= 4:
                        break
        if best < 0:
            return dom
        d = dom[best]
        while d:
            bit = d & -d
            d ^= bit
            child = dom[:]
            child[best] = bit
            if propagate(child, [best]):
                solved = search(child)
                if solved is not None:
                    return solved
        return None

    if not propagate(domains0, list(range(size))):
        return None
    solved = search(domains0)
    if solved is None:
        return None
    return [d.bit_length() for d in solved]


def solve_batch(data):
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    pos = 0
    t = nums[pos]
    pos += 1
    out_lines = []
    for _ in range(t):
        n = nums[pos]
        k = nums[pos + 1]
        pos += 2
        grid = nums[pos:pos + n * n]
        pos += n * n
        ineq = []
        for _ in range(k):
            r1, c1, r2, c2 = nums[pos:pos + 4]
            pos += 4
            ineq.append((r1 * n + c1, r2 * n + c2))
        solved = solve_one(n, grid, ineq)
        for r in range(n):
            out_lines.append(" ".join(map(str, solved[r * n:(r + 1) * n])))
    return "\n".join(out_lines) + "\n"


def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    inputs = sorted(glob(os.path.join(input_dir, "*.in")))
    if inputs:
        os.makedirs(output_dir, exist_ok=True)
        for path in inputs:
            with open(path, "r") as fh:
                result = solve_batch(fh.read())
            name = os.path.basename(path)[:-3] + ".out"
            with open(os.path.join(output_dir, name), "w") as fh:
                fh.write(result)
    else:
        sys.stdout.write(solve_batch(sys.stdin.read()))


if __name__ == "__main__":
    main()
