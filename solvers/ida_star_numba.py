"""IDA* compiled with Numba. Same algorithm, pruning, heuristics and node counts
as solvers/ida_star.py, but runs as machine code.

    pip install numba
    python -m scripts.run_benchmark --solver ida_numba --heuristic pdb --testset data/tier1_k14.json

heuristic: "pdb" | "manhattan" | "pdb+manhattan" | "zero"

Numba can't read the clock inside compiled code, so the search runs in chunks of
CHUNK expansions and returns to Python to check the time limit, then resumes
exactly where it stopped (the DFS keeps its own explicit stack).

Without numba installed, the same code runs as plain Python (slow, but useful
for checking correctness).
"""
from __future__ import annotations

import os
import time
from typing import List, Optional

import numpy as np

try:
    from numba import njit
    HAVE_NUMBA = True
except ImportError:                                  # fall back to plain Python
    HAVE_NUMBA = False

    def njit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda f: f

from cube.coords import DEFAULT_EDGE_SUBSET, SECOND_EDGE_SUBSET
from cube.cube import MOVE_CUBES, SOLVED, State
from .base import SearchLimit, Solver
from .heuristics import CORNER_DIST, EDGE_DIST

INF = 1000
MAXD = 64
CHUNK = 1_000_000          # expansions between clock checks
FOUND, EXHAUSTED, PAUSED = 1, 0, 2


# ------------------------------------------------------------ cube kernels --
@njit(cache=True)
def _apply(s, m, MV, out):
    for i in range(8):
        out[i] = s[MV[m, i]]
        out[8 + i] = (s[8 + MV[m, i]] + MV[m, 8 + i]) % 3
    for i in range(12):
        out[16 + i] = s[16 + MV[m, 16 + i]]
        out[28 + i] = (s[28 + MV[m, 16 + i]] + MV[m, 28 + i]) % 2


@njit(cache=True)
def _solved(s):
    for i in range(8):
        if s[i] != i or s[8 + i] != 0:
            return False
    for i in range(12):
        if s[16 + i] != i or s[28 + i] != 0:
            return False
    return True


@njit(cache=True)
def _corner_index(s):
    rank = 0
    for i in range(8):
        smaller = 0
        for j in range(i + 1, 8):
            if s[j] < s[i]:
                smaller += 1
        rank = rank * (8 - i) + smaller
    ori = 0
    for i in range(7):
        ori = ori * 3 + s[8 + i]
    return rank * 2187 + ori


@njit(cache=True)
def _edge_index(s, subset):
    # no array allocation: scan for each cubie, track used slots in a bitmask
    rank = 0
    ori = 0
    used = 0
    for i in range(6):
        pos = 0
        while s[16 + pos] != subset[i]:
            pos += 1
        free_before = 0
        for p in range(pos):
            if (used >> p) & 1 == 0:
                free_before += 1
        rank = rank * (12 - i) + free_before
        used |= 1 << pos
        ori = ori * 2 + s[28 + pos]
    return rank * 64 + ori


@njit(cache=True)
def _heuristic(s, pc, pea, peb, ea, eb, manc, mane, flags):
    # flags: [use_pdb, use_edges_b, use_manhattan]
    h = 0
    if flags[0]:
        v = np.int64(pc[_corner_index(s)])
        if v > h:
            h = v
        v = np.int64(pea[_edge_index(s, ea)])
        if v > h:
            h = v
        if flags[1]:
            v = np.int64(peb[_edge_index(s, eb)])
            if v > h:
                h = v
    if flags[2]:
        sc = 0
        se = 0
        mc = 0
        me = 0
        for p in range(8):
            d = manc[s[p] * 24 + p * 3 + s[8 + p]]
            sc += d
            if d > mc:
                mc = d
        for p in range(12):
            d = mane[s[16 + p] * 24 + p * 2 + s[28 + p]]
            se += d
            if d > me:
                me = d
        for v in ((sc + 3) // 4, (se + 3) // 4, (sc + se + 7) // 8, mc, me):
            if v > h:
                h = v
    return h


@njit(cache=True)
def _allowed(path, d, m):
    """Same pruning rules as solvers/pruning.py."""
    if d == 0:
        return True
    last = path[d - 1]
    lf = last >> 1
    f = m >> 1
    if m == (last ^ 1):
        return False
    if f != lf and f % 3 == lf % 3 and f < lf:
        return False
    if m == last and ((m & 1) == 1 or (d >= 2 and path[d - 2] == last)):
        return False
    return True


# ------------------------------------------------------------- search core --
@njit(cache=True)
def _dfs_resume(stack, next_m, path, ctx, bound, chunk, node_limit,
                MV, pc, pea, peb, ea, eb, manc, mane, flags):
    """Iterative depth-first search with cutoff `bound`, resumable.

    ctx = [depth, min_exceeded, nodes, solution_length]
    Returns FOUND, EXHAUSTED, or PAUSED (chunk used up or node limit hit).
    """
    d = ctx[0]
    best = ctx[1]
    nodes = ctx[2]
    budget = chunk
    while d >= 0:
        if next_m[d] >= 12:
            d -= 1
            continue
        m = next_m[d]
        next_m[d] += 1
        if not _allowed(path, d, m):
            continue
        child = stack[d + 1]
        _apply(stack[d], m, MV, child)
        path[d] = m
        f = d + 1 + _heuristic(child, pc, pea, peb, ea, eb, manc, mane, flags)
        if f > bound:
            if f < best:
                best = f
            continue
        if _solved(child):
            ctx[0] = d
            ctx[1] = best
            ctx[2] = nodes
            ctx[3] = d + 1
            return FOUND
        nodes += 1                                  # expand child
        d += 1
        next_m[d] = 0
        budget -= 1
        if budget == 0 or (node_limit >= 0 and nodes > node_limit):
            ctx[0] = d
            ctx[1] = best
            ctx[2] = nodes
            return PAUSED
    ctx[0] = d
    ctx[1] = best
    ctx[2] = nodes
    return EXHAUSTED


# ------------------------------------------------------------------ solver --
class NumbaIDAStarSolver(Solver):
    name = "ida_star_numba"

    def __init__(self, heuristic: str = "pdb", pdb_dir: str = "pdb",
                 max_bound: int = 30, **kw):
        super().__init__(**kw)
        self.heuristic_name = heuristic
        self.max_bound = max_bound
        self.MV = np.array(MOVE_CUBES, dtype=np.int64)
        empty = np.zeros(1, dtype=np.uint8)
        self.pc = self.pea = self.peb = empty
        use_pdb = use_b = 0
        if "pdb" in heuristic:
            self.pc = np.load(os.path.join(pdb_dir, "corners.npy"))
            self.pea = np.load(os.path.join(pdb_dir, "edges_a.npy"))
            path_b = os.path.join(pdb_dir, "edges_b.npy")
            if os.path.exists(path_b):
                self.peb = np.load(path_b)
                use_b = 1
            use_pdb = 1
        self.ea = np.array(DEFAULT_EDGE_SUBSET, dtype=np.int64)
        self.eb = np.array(SECOND_EDGE_SUBSET, dtype=np.int64)
        self.manc = np.array(CORNER_DIST, dtype=np.int64)
        self.mane = np.array(EDGE_DIST, dtype=np.int64)
        self.flags = np.array([use_pdb, use_b, int("manhattan" in heuristic)], dtype=np.int64)

    def h(self, state: State) -> int:
        s = np.array(state, dtype=np.int64)
        return int(_heuristic(s, self.pc, self.pea, self.peb, self.ea, self.eb,
                              self.manc, self.mane, self.flags))

    def _search(self, start: State) -> Optional[List[int]]:
        deadline = time.perf_counter() + self.time_limit if self.time_limit else None
        node_limit = -1 if self.node_limit is None else self.node_limit
        stack = np.zeros((MAXD + 1, 40), dtype=np.int64)
        stack[0] = np.array(start, dtype=np.int64)
        tables = (self.MV, self.pc, self.pea, self.peb, self.ea, self.eb,
                  self.manc, self.mane, self.flags)

        bound = self.h(start)
        if tuple(start) == SOLVED:
            return []
        self.nodes_expanded = 1                      # root expansion
        self.iterations = []
        while bound <= self.max_bound:
            next_m = np.zeros(MAXD + 1, dtype=np.int64)
            path = np.zeros(MAXD, dtype=np.int64)
            ctx = np.array([0, INF, self.nodes_expanded, 0], dtype=np.int64)
            while True:
                r = _dfs_resume(stack, next_m, path, ctx, bound, CHUNK, node_limit, *tables)
                self.nodes_expanded = int(ctx[2])
                if r != PAUSED:
                    break
                if node_limit >= 0 and self.nodes_expanded > node_limit:
                    raise SearchLimit("node_limit")
                if deadline is not None and time.perf_counter() > deadline:
                    raise SearchLimit("timeout")
            self.iterations.append((bound, self.nodes_expanded))
            if r == FOUND:
                return [int(m) for m in path[:ctx[3]]]
            if ctx[1] >= INF:
                return None
            bound = int(ctx[1])
            self.nodes_expanded += 1                 # root re-expanded next iteration
        return None
