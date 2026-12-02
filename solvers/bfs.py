"""Breadth-first search: ground-truth distances for shallow states (validation)."""
from __future__ import annotations

from collections import deque
from typing import List, Optional

from cube.cube import SOLVED, State, apply_move
from .base import SearchLimit, Solver


class BFSSolver(Solver):
    name = "bfs"

    def __init__(self, max_depth: int = 6, **kw):
        super().__init__(**kw)
        self.max_depth = max_depth

    def _search(self, start: State) -> Optional[List[int]]:
        if start == SOLVED:
            return []
        parent = {start: None}
        frontier = deque([(start, 0)])
        while frontier:
            s, d = frontier.popleft()
            if d >= self.max_depth:
                continue
            self._tick()
            for m in range(12):
                t = apply_move(s, m)
                if t in parent:
                    continue
                parent[t] = (s, m)
                if t == SOLVED:
                    path = []
                    while parent[t] is not None:
                        t, mv = parent[t]
                        path.append(mv)
                    return path[::-1]
                frontier.append((t, d + 1))
        return None


def distance_counts(max_depth: int) -> List[int]:
    """Number of states at each QTM distance from SOLVED (for simulator tests)."""
    seen = {SOLVED}
    layer = [SOLVED]
    counts = [1]
    for _ in range(max_depth):
        nxt = []
        for s in layer:
            for m in range(12):
                t = apply_move(s, m)
                if t not in seen:
                    seen.add(t)
                    nxt.append(t)
        counts.append(len(nxt))
        layer = nxt
    return counts
