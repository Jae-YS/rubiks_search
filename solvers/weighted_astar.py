"""Weighted A* (Pohl 1970): f = g + w*h. Owner: Bhavika.

With an admissible h, a completed run returns a solution <= w * optimal.
w = 1 is plain A* (optimal, but memory-hungry on the cube).
"""
from __future__ import annotations

import heapq
import itertools
from typing import Callable, Dict, List, Optional, Tuple

from cube.cube import SOLVED, State, apply_move
from .base import SearchLimit, Solver


class WeightedAStarSolver(Solver):
    name = "weighted_astar"

    def __init__(self, heuristic: Callable[[State], float], weight: float = 1.0,
                 max_stored: Optional[int] = 5_000_000, **kw):
        super().__init__(**kw)
        self.h = heuristic
        self.w = weight
        self.max_stored = max_stored  

    def _search(self, start: State) -> Optional[List[int]]:
        tie = itertools.count()
        g: Dict[State, int] = {start: 0}
        parent: Dict[State, Tuple[State, int]] = {}
        
        open_heap = [(self.w * self.h(start), 0, next(tie), start)]
        while open_heap:
            _, neg_g, _, s = heapq.heappop(open_heap)
            gs = -neg_g
            if gs > g[s]:
                continue                      
            if s == SOLVED:
                path = []
                while s in parent:
                    s, m = parent[s]
                    path.append(m)
                return path[::-1]
            self._tick()
            for m in range(12):
                t = apply_move(s, m)
                gt = gs + 1
                if gt < g.get(t, 1 << 30):
                    g[t] = gt
                    parent[t] = (s, m)
                    heapq.heappush(open_heap, (gt + self.w * self.h(t), -gt, next(tie), t))
            if self.max_stored is not None and len(g) > self.max_stored:
                raise SearchLimit("memory_limit")
        return None
