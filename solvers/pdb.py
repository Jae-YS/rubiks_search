"""Pattern databases (Culberson & Schaeffer 1998; Korf 1997), quarter-turn metric.

Each database is a flat uint8 array indexed by a coordinate from cube.coords:
    corners:      corner_index(s)              88,179,840 entries (~88 MB)
    edges A / B:  edge_index(s, subset)        42,577,920 entries (~43 MB each)
pdb[i] = exact QTM distance needed to solve just that pattern (other pieces ignored).

Building = breadth-first search from the solved pattern, vectorised with NumPy so
it finishes in minutes rather than days. Every move's inverse is also a move, so
distance-from-solved equals distance-to-solved.

    python -m solvers.pdb                # build all three into pdb/
    python -m solvers.pdb --only corners
"""
from __future__ import annotations

import argparse
import os
import time
from typing import Dict, Optional, Sequence

import numpy as np

from cube.coords import (CORNER_PDB_SIZE, DEFAULT_EDGE_SUBSET, EDGE6_PDB_SIZE,
                         SECOND_EDGE_SUBSET, corner_index, edge_index)
from cube.cube import MOVE_CUBES, SOLVED, State, multiply

UNSEEN = 255
CHUNK = 4_000_000   # frontier states processed at once (memory control)


# -- corners --
def _unrank_perm(rank: int, n: int):
    digits = []
    for base in range(1, n + 1):
        digits.append(rank % base)
        rank //= base
    digits.reverse()                       # Lehmer digits, most significant first
    avail = list(range(n))
    return [avail.pop(d) for d in digits]


def _rank_perm(perm) -> int:
    n, rank = len(perm), 0
    for i in range(n):
        rank = rank * (n - i) + sum(1 for j in range(i + 1, n) if perm[j] < perm[i])
    return rank


def corner_move_tables():
    """Permutation and twist coordinates transform independently under a move."""
    perm_t = np.empty((40320, 12), dtype=np.int32)
    for r in range(40320):
        cp = tuple(_unrank_perm(r, 8))
        s = cp + SOLVED[8:]
        for m in range(12):
            perm_t[r, m] = _rank_perm(multiply(s, MOVE_CUBES[m])[0:8])
    twist_t = np.empty((2187, 12), dtype=np.int32)
    for t in range(2187):
        co, x = [], t
        for _ in range(7):
            co.append(x % 3)
            x //= 3
        co.reverse()
        co.append((-sum(co)) % 3)
        s = SOLVED[0:8] + tuple(co) + SOLVED[16:]
        for m in range(12):
            nco = multiply(s, MOVE_CUBES[m])[8:15]
            v = 0
            for c in nco:
                v = v * 3 + c
            twist_t[t, m] = v
    return perm_t, twist_t


def build_corner_pdb(verbose: bool = True) -> np.ndarray:
    perm_t, twist_t = corner_move_tables()
    dist = np.full(CORNER_PDB_SIZE, UNSEEN, dtype=np.uint8)
    dist[0] = 0
    depth = 0
    frontier = np.array([0], dtype=np.int64)
    while frontier.size:
        t0 = time.time()
        for start in range(0, frontier.size, CHUNK):
            f = frontier[start:start + CHUNK]
            p, t = f // 2187, f % 2187
            for m in range(12):
                nb = perm_t[p, m].astype(np.int64) * 2187 + twist_t[t, m]
                nb = nb[dist[nb] == UNSEEN]
                dist[nb] = depth + 1
        depth += 1
        frontier = np.flatnonzero(dist == depth)
        if verbose:
            print(f"  corners depth {depth:2d}: {frontier.size:>11,d} states "
                  f"({time.time() - t0:.1f}s)")
    assert (dist != UNSEEN).all()
    return dist


# -- edges --
def _edge_step_table() -> np.ndarray:
    """step[m, pos*2+ori] -> new pos*2+ori for any single edge cubie."""
    step = np.empty((12, 24), dtype=np.int64)
    for m in range(12):
        mc = MOVE_CUBES[m]
        perm, flip = mc[16:28], mc[28:40]
        for pos in range(12):
            new = perm.index(pos)
            for ori in range(2):
                step[m, pos * 2 + ori] = new * 2 + (ori + flip[new]) % 2
    return step


def _edge_decode(idx: np.ndarray, k: int):
    """Coordinate -> (positions, orientations), each shape (N, k)."""
    ori_bits = idx % (1 << k)
    rank = idx >> k
    digits = np.empty((idx.size, k), dtype=np.int64)
    for i in range(k - 1, -1, -1):                 # mixed radix 12,11,...,12-k+1
        base = 12 - i
        digits[:, i] = rank % base
        rank //= base
    pos = np.empty_like(digits)
    for i in range(k):                             # d-th unused position
        p = digits[:, i].copy()
        for _ in range(i + 1):                     # fixed point: p = d + #{j<i: pos_j <= p}
            p = digits[:, i] + (pos[:, :i] <= p[:, None]).sum(axis=1)
        pos[:, i] = p
    ori = np.empty_like(digits)
    for i in range(k - 1, -1, -1):
        ori[:, i] = ori_bits & 1
        ori_bits >>= 1
    return pos, ori


def _edge_encode(pos: np.ndarray, ori: np.ndarray) -> np.ndarray:
    n, k = pos.shape
    rank = np.zeros(n, dtype=np.int64)
    for i in range(k):
        d = pos[:, i] - (pos[:, :i] < pos[:, i:i + 1]).sum(axis=1)
        rank = rank * (12 - i) + d
    bits = np.zeros(n, dtype=np.int64)
    for i in range(k):
        bits = bits * 2 + ori[:, i]
    return rank * (1 << k) + bits


def build_edge_pdb(subset: Sequence[int], verbose: bool = True) -> np.ndarray:
    k = len(subset)
    step = _edge_step_table()
    dist = np.full(EDGE6_PDB_SIZE, UNSEEN, dtype=np.uint8)
    start_state = SOLVED
    dist[edge_index(start_state, subset)] = 0
    depth = 0
    frontier = np.flatnonzero(dist == 0)
    while frontier.size:
        t0 = time.time()
        for s in range(0, frontier.size, CHUNK):
            pos, ori = _edge_decode(frontier[s:s + CHUNK], k)
            code = pos * 2 + ori
            for m in range(12):
                new = step[m][code]
                nb = _edge_encode(new // 2, new % 2)
                nb = nb[dist[nb] == UNSEEN]
                dist[nb] = depth + 1
        depth += 1
        frontier = np.flatnonzero(dist == depth)
        if verbose:
            print(f"  edges {tuple(subset)} depth {depth:2d}: {frontier.size:>11,d} states "
                  f"({time.time() - t0:.1f}s)")
    assert (dist != UNSEEN).all()
    return dist


# -- heuristic --
class PatternDatabaseHeuristic:
    """h(s) = max over loaded databases. Admissible: each entry is the exact
    distance for a sub-problem that any full solution must also solve."""

    def __init__(self, directory: str = "pdb", use_second_edges: bool = True):
        self.corners = np.load(os.path.join(directory, "corners.npy"), mmap_mode="r")
        self.edges_a = np.load(os.path.join(directory, "edges_a.npy"), mmap_mode="r")
        path_b = os.path.join(directory, "edges_b.npy")
        self.edges_b = (np.load(path_b, mmap_mode="r")
                        if use_second_edges and os.path.exists(path_b) else None)

    def __call__(self, state: State) -> int:
        h = max(int(self.corners[corner_index(state)]),
                int(self.edges_a[edge_index(state, DEFAULT_EDGE_SUBSET)]))
        if self.edges_b is not None:
            h = max(h, int(self.edges_b[edge_index(state, SECOND_EDGE_SUBSET)]))
        return h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="pdb")
    ap.add_argument("--only", choices=["corners", "edges_a", "edges_b"])
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    jobs = {
        "corners": build_corner_pdb,
        "edges_a": lambda: build_edge_pdb(DEFAULT_EDGE_SUBSET),
        "edges_b": lambda: build_edge_pdb(SECOND_EDGE_SUBSET),
    }
    for name, fn in jobs.items():
        if args.only and name != args.only:
            continue
        print(f"building {name} ...")
        t0 = time.time()
        table = fn()
        np.save(os.path.join(args.out, f"{name}.npy"), table)
        hist = np.bincount(table)
        mean = float((np.arange(hist.size) * hist).sum() / table.size)
        print(f"saved {name}.npy  max={table.max()}  mean={mean:.3f}  "
              f"({time.time() - t0:.0f}s)\n")


if __name__ == "__main__":
    main()
