"""Common solver interface shared by every method in the comparison."""
from __future__ import annotations

import time
import tracemalloc
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional

from cube.cube import State, apply_moves, is_solved


class SearchLimit(Exception):
    """Raised inside a search when a time / node / memory budget is exhausted."""
    def __init__(self, status: str):
        super().__init__(status)
        self.status = status


@dataclass
class SolveResult:
    status: str                       # solved | timeout | node_limit | memory_limit | failed
    moves: List[int] = field(default_factory=list)
    nodes_expanded: int = 0
    time_s: float = 0.0
    peak_mem_bytes: Optional[int] = None
    verified: bool = False            # solution replayed and reaches SOLVED
    extra: dict = field(default_factory=dict)

    @property
    def solved(self) -> bool:
        return self.status == "solved" and self.verified

    @property
    def length(self) -> Optional[int]:
        return len(self.moves) if self.solved else None


class Solver(ABC):
    """Subclasses implement `_search` and update `self.nodes_expanded`.

    Call `self._tick()` once per expansion; it enforces the budgets.
    """
    name = "solver"

    def __init__(self, time_limit: Optional[float] = None,
                 node_limit: Optional[int] = None,
                 track_memory: bool = False):
        self.time_limit = time_limit
        self.node_limit = node_limit
        self.track_memory = track_memory   # tracemalloc is accurate but slow
        self.nodes_expanded = 0
        self._deadline: Optional[float] = None

    def _tick(self) -> None:
        self.nodes_expanded += 1
        if self.node_limit is not None and self.nodes_expanded > self.node_limit:
            raise SearchLimit("node_limit")
        if (self._deadline is not None and (self.nodes_expanded & 1023) == 0
                and time.perf_counter() > self._deadline):
            raise SearchLimit("timeout")

    @abstractmethod
    def _search(self, start: State) -> Optional[List[int]]:
        """Return a move list reaching SOLVED, or None if search space exhausted."""

    def solve(self, start: State) -> SolveResult:
        self.nodes_expanded = 0
        t0 = time.perf_counter()
        self._deadline = t0 + self.time_limit if self.time_limit else None
        if self.track_memory:
            tracemalloc.start()
        status, moves = "failed", []
        try:
            out = self._search(start)
            if out is not None:
                status, moves = "solved", out
        except SearchLimit as e:
            status = e.status
        except MemoryError:
            status = "memory_limit"
        elapsed = time.perf_counter() - t0
        peak = None
        if self.track_memory:
            peak = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
        verified = status == "solved" and is_solved(apply_moves(start, moves))
        return SolveResult(status, moves, self.nodes_expanded, elapsed, peak, verified)
