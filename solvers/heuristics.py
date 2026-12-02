"""Heuristics. Each is a callable State -> number (lower bound for admissible ones).

Placeholders live here so the search code can be tested before the pattern
databases and learned heuristic exist. Add:
  * PatternDatabaseHeuristic  - max(corner PDB, edge PDB(s)) via cube.coords
  * NeuralHeuristic           - wraps h_theta, ideally with batched evaluation
"""
from __future__ import annotations

from collections import deque
from typing import List

from cube.cube import MOVE_CUBES, State


def zero(state: State) -> int:
    return 0


def misplaced_cubies(state: State) -> int:
    """Admissible and consistent: a quarter turn moves exactly 4 corners and
    4 edges, so it can fix at most 4 of each. Weak, but correct."""
    wc = sum(1 for i in range(8) if state[i] != i or state[8 + i] != 0)
    we = sum(1 for i in range(12) if state[16 + i] != i or state[28 + i] != 0)
    return max((wc + 3) // 4, (we + 3) // 4)


def _cubie_step(pos: int, ori: int, m: int, corner: bool):
    """Where one cubie at (pos, ori) goes under move m."""
    mc = MOVE_CUBES[m]
    if corner:
        perm, twist, mod = mc[0:8], mc[8:16], 3
    else:
        perm, twist, mod = mc[16:28], mc[28:40], 2
    new_pos = perm.index(pos)           
    return new_pos, (ori + twist[new_pos]) % mod


def _build_table(n: int, mod: int, corner: bool) -> List[int]:
    table = [0] * (n * 24)
    for cubie in range(n):
        dist = {(cubie, 0): 0}
        q = deque([(cubie, 0)])
        while q:
            p, o = q.popleft()
            for m in range(12):          
                nxt = _cubie_step(p, o, m, corner)  
                if nxt not in dist:
                    dist[nxt] = dist[(p, o)] + 1
                    q.append(nxt)
        assert len(dist) == n * mod      
        for (p, o), d in dist.items():
            table[cubie * 24 + p * mod + o] = d
    return table


CORNER_DIST = _build_table(8, 3, corner=True)
EDGE_DIST = _build_table(12, 2, corner=False)


def manhattan(state: State) -> int:
    """3-D Manhattan distance (Korf 1997, adapted to QTM). Admissible:
    - each cubie needs at least its own distance  -> max(cd), max(ed)
    - one quarter turn moves 4 corners and 4 edges, changing each one's
      distance by at most 1, so the corner sum drops by at most 4 per move
      (same for edges, and the combined sum drops by at most 8)."""
    cd = [CORNER_DIST[state[p] * 24 + p * 3 + state[8 + p]] for p in range(8)]
    ed = [EDGE_DIST[state[16 + p] * 24 + p * 2 + state[28 + p]] for p in range(12)]
    sc, se = sum(cd), sum(ed)
    return max((sc + 3) // 4, (se + 3) // 4, (sc + se + 7) // 8, max(cd), max(ed))


HEURISTICS = {"zero": zero, "misplaced": misplaced_cubies, "manhattan": manhattan}
