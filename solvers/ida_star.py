"""IDA* (Korf 1985). Optimal when `heuristic` is admissible. Owner: Jae."""
from __future__ import annotations

import math
from typing import Callable, List, Optional

from cube.cube import SOLVED, State, apply_move
from .base import Solver
from .pruning import successors

_FOUND = -1


class IDAStarSolver(Solver):
    name = "ida_star"

    def __init__(self, heuristic: Callable[[State], float], max_bound: int = 30, **kw):
        super().__init__(**kw)
        self.h = heuristic
        self.max_bound = max_bound

    def _search(self, start: State) -> Optional[List[int]]:
        bound = self.h(start)
        path: List[int] = []
        self.iterations = []                      # (bound, nodes so far) per iteration
        while bound <= self.max_bound:
            t = self._dfs(start, 0, bound, path)
            self.iterations.append((bound, self.nodes_expanded))
            if t == _FOUND:
                return list(path)
            if t == math.inf:
                return None
            bound = t
        return None

    def _dfs(self, s: State, g: int, bound: float, path: List[int]) -> float:
        f = g + self.h(s)
        if f > bound:
            return f
        if s == SOLVED:
            return _FOUND
        self._tick()
        best = math.inf
        for m in successors(path):
            path.append(m)
            t = self._dfs(apply_move(s, m), g + 1, bound, path)
            if t == _FOUND:
                return _FOUND
            best = min(best, t)
            path.pop()
        return best
