"""Batched search for learned heuristics. No torch import here: any object with
`batch(states: (N, D) int8 array) -> (N,) array` works as the heuristic, so the
same code runs with NeuralHeuristic, a lookup table, or a NumPy heuristic.

BatchWeightedAStar  DeepCubeA's batch-weighted A*: each step pops the `batch_size`
                    best open nodes, expands them together and scores all their
                    children in ONE heuristic call. f = g + w * h.
                    With batch_size=1 and goal_test="pop" it is ordinary
                    Weighted A* (same rule as solvers/weighted_astar.py).
BeamSearch          keeps the `width` children with the lowest h at each depth.
                    Fast, incomplete, no length guarantee.

Both are solvers.base.Solver subclasses: same SolveResult, time / node limits,
and solution replay as every other method.
"""
from __future__ import annotations

import heapq
import itertools
from typing import Dict, List, Optional, Tuple

import numpy as np

from solvers.base import SearchLimit, Solver
from .puzzle import Cube3, Puzzle


def _keys(arr: np.ndarray) -> List[bytes]:
    return [row.tobytes() for row in arr]


class BatchWeightedAStar(Solver):
    name = "batch_wastar"

    def __init__(self, heuristic, weight: float = 1.0, batch_size: int = 1000,
                 goal_test: str = "generate", max_stored: Optional[int] = 5_000_000,
                 puzzle: Puzzle = None, **kw):
        super().__init__(**kw)
        self.h, self.w, self.B = heuristic, weight, batch_size
        self.goal_test = goal_test          # "generate": stop when a goal child appears
        self.max_stored = max_stored
        self.pz = puzzle or Cube3()

    def _search(self, start) -> Optional[List[int]]:
        pz = self.pz
        s0 = np.asarray(start, dtype=np.int8)
        if pz.is_solved(s0[None])[0]:
            return []
        k0 = s0.tobytes()
        g: Dict[bytes, int] = {k0: 0}
        parent: Dict[bytes, Tuple[bytes, int]] = {}
        tie = itertools.count()
        open_heap = [(self.w * float(self.h.batch(s0[None])[0]), 0, next(tie), k0)]

        def path_to(key: bytes) -> List[int]:
            out = []
            while key in parent:
                key, m = parent[key]
                out.append(m)
            return out[::-1]

        while open_heap:
            keys, gs = [], []
            while open_heap and len(keys) < self.B:
                _, neg_g, _, k = heapq.heappop(open_heap)
                if -neg_g > g[k]:
                    continue                                    # stale
                if self.goal_test == "pop" and pz.is_solved(np.frombuffer(k, np.int8)[None])[0]:
                    return path_to(k)
                keys.append(k)
                gs.append(-neg_g)
            if not keys:
                break
            for _ in keys:
                self._tick()
            arr = np.stack([np.frombuffer(k, np.int8) for k in keys])
            kids = pz.children(arr)                            # (n, M, D)
            if self.goal_test == "generate":
                hit = pz.is_solved(kids)
                if hit.any():
                    i, m = map(int, np.argwhere(hit)[0])
                    return path_to(keys[i]) + [m]

            flat = kids.reshape(-1, pz.D)
            kid_keys = _keys(flat)
            n, M = kids.shape[0], kids.shape[1]
            new_idx, new_g = [], []
            for j, kk in enumerate(kid_keys):
                gk = gs[j // M] + 1
                if gk < g.get(kk, 1 << 30):
                    g[kk] = gk
                    parent[kk] = (keys[j // M], j % M)
                    new_idx.append(j)
                    new_g.append(gk)
            if new_idx:
                hv = self.h.batch(flat[new_idx])
                for j, gk, hj in zip(new_idx, new_g, hv):
                    heapq.heappush(open_heap, (gk + self.w * float(hj), -gk, next(tie), kid_keys[j]))
            if self.max_stored is not None and len(g) > self.max_stored:
                raise SearchLimit("memory_limit")
        return None


class BeamSearch(Solver):
    name = "beam"

    def __init__(self, heuristic, width: int = 1000, max_depth: int = 60,
                 puzzle: Puzzle = None, **kw):
        super().__init__(**kw)
        self.h, self.width, self.max_depth = heuristic, width, max_depth
        self.pz = puzzle or Cube3()

    def _search(self, start) -> Optional[List[int]]:
        pz = self.pz
        beam = np.asarray(start, dtype=np.int8)[None]
        if pz.is_solved(beam)[0]:
            return []
        paths: List[List[int]] = [[]]
        seen = {beam[0].tobytes()}
        for _ in range(self.max_depth):
            for _ in range(len(beam)):
                self._tick()
            kids = pz.children(beam)                           # (n, M, D)
            hit = pz.is_solved(kids)
            if hit.any():
                i, m = map(int, np.argwhere(hit)[0])
                return paths[i] + [m]
            flat = kids.reshape(-1, pz.D)
            M = kids.shape[1]
            keep = []
            for j, kk in enumerate(_keys(flat)):               # drop states seen before
                if kk not in seen:
                    seen.add(kk)
                    keep.append(j)
            if not keep:
                return None
            keep = np.array(keep)
            hv = self.h.batch(flat[keep])
            best = keep[np.argsort(hv, kind="stable")[: self.width]]
            beam = flat[best]
            paths = [paths[j // M] + [int(j % M)] for j in best]
        return None
