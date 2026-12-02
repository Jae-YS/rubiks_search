"""Perfect-hash coordinates for pattern databases (Korf 1997 style).

corner_index:  all 8 corners (position + orientation)
               8! * 3^7 = 88,179,840 entries
edge_index:    a subset of 6 edge cubies (position + orientation)
               12!/6! * 2^6 = 42,577,920 entries

Both map SOLVED to 0. A PDB is then just a flat array (e.g. np.uint8, or packed
4-bit) indexed by these coordinates, filled by BFS backward from SOLVED.
"""
from __future__ import annotations

from typing import Sequence

from .cube import State

CORNER_PDB_SIZE = 40320 * 2187
EDGE6_PDB_SIZE = 665280 * 64
DEFAULT_EDGE_SUBSET = (0, 1, 2, 3, 4, 5)        # UR UF UL UB DR DF
SECOND_EDGE_SUBSET = (6, 7, 8, 9, 10, 11)       # DL DB FR FL BL BR


def _perm_rank(perm: Sequence[int]) -> int:
    """Lehmer-code rank of a full permutation of 0..n-1."""
    n, rank = len(perm), 0
    for i in range(n):
        smaller = sum(1 for j in range(i + 1, n) if perm[j] < perm[i])
        rank = rank * (n - i) + smaller
    return rank


def corner_index(state: State) -> int:
    rank = _perm_rank(state[0:8])
    ori = 0
    for i in range(7):                    # 8th orientation is implied
        ori = ori * 3 + state[8 + i]
    return rank * 2187 + ori


def edge_index(state: State, subset: Sequence[int] = DEFAULT_EDGE_SUBSET) -> int:
    """Positions and orientations of the edge cubies in `subset`; others ignored."""
    ep, eo = state[16:28], state[28:40]
    where = {cub: pos for pos, cub in enumerate(ep)}
    used = [False] * 12
    rank, ori = 0, 0
    for i, cub in enumerate(subset):
        pos = where[cub]
        rank = rank * (12 - i) + sum(1 for p in range(pos) if not used[p])
        used[pos] = True
        ori = ori * 2 + eo[pos]
    return rank * (1 << len(subset)) + ori
