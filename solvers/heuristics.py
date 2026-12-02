"""Heuristics. Each is a callable State -> number (lower bound for admissible ones).

Placeholders live here so the search code can be tested before the pattern
databases and learned heuristic exist. Add:
  * PatternDatabaseHeuristic  - max(corner PDB, edge PDB(s)) via cube.coords
  * NeuralHeuristic           - wraps h_theta, ideally with batched evaluation
"""
from __future__ import annotations

from cube.cube import State


def zero(state: State) -> int:
    return 0


def misplaced_cubies(state: State) -> int:
    """Admissible and consistent: a quarter turn moves exactly 4 corners and
    4 edges, so it can fix at most 4 of each. Weak, but correct."""
    wc = sum(1 for i in range(8) if state[i] != i or state[8 + i] != 0)
    we = sum(1 for i in range(12) if state[16 + i] != i or state[28 + i] != 0)
    return max((wc + 3) // 4, (we + 3) // 4)


def pattern_database():
    pass


HEURISTICS = {"zero": zero, "misplaced": misplaced_cubies}

