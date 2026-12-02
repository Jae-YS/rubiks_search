"""Cubie-level 3x3x3 Rubik's Cube simulator, quarter-turn metric (QTM).

State representation
--------------------
A state is an immutable tuple of 40 ints, so it can be hashed and used as a
dict key / set member:

    state[0:8]   cp  corner permutation   cp[pos] = which corner cubie sits at pos
    state[8:16]  co  corner orientation   0..2, sum % 3 == 0
    state[16:28] ep  edge permutation     ep[pos] = which edge cubie sits at pos
    state[28:40] eo  edge orientation     0..1, sum % 2 == 0

Cubie naming and move definitions follow Kociemba's convention, so the facelet
strings produced by `to_facelets` can be passed directly to Kociemba's solver
(e.g. the `kociemba` pip package) for Tier-2 reference lengths.

Moves
-----
12 quarter turns, indexed 0..11:
    0 U   1 U'   2 R   3 R'   4 F   5 F'   6 D   7 D'   8 L   9 L'   10 B   11 B'
face(m) = m // 2, inverse(m) = m ^ 1. Half turns are two quarter turns (QTM).
"""
from __future__ import annotations

from typing import Iterable, List, Sequence, Tuple

State = Tuple[int, ...]

FACES = "URFDLB"
CORNERS = ("URF", "UFL", "ULB", "UBR", "DFR", "DLF", "DBL", "DRB")
EDGES = ("UR", "UF", "UL", "UB", "DR", "DF", "DL", "DB", "FR", "FL", "BL", "BR")

MOVE_NAMES = [f + s for f in FACES for s in ("", "'")]
NUM_MOVES = 12

SOLVED: State = tuple(range(8)) + (0,) * 8 + tuple(range(12)) + (0,) * 12

# Clockwise quarter turns in "replaced-by" form: after the move, position i
# holds the cubie that was previously at position cp[i] (Kociemba, cubiecube).
_CLOCKWISE = {
    "U": ([3, 0, 1, 2, 4, 5, 6, 7], [0] * 8,
          [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], [0] * 12),
    "R": ([4, 1, 2, 0, 7, 5, 6, 3], [2, 0, 0, 1, 1, 0, 0, 2],
          [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], [0] * 12),
    "F": ([1, 5, 2, 3, 0, 4, 6, 7], [1, 2, 0, 0, 2, 1, 0, 0],
          [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0]),
    "D": ([0, 1, 2, 3, 5, 6, 7, 4], [0] * 8,
          [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], [0] * 12),
    "L": ([0, 2, 6, 3, 4, 1, 5, 7], [0, 1, 2, 0, 0, 2, 1, 0],
          [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], [0] * 12),
    "B": ([0, 1, 3, 7, 4, 5, 2, 6], [0, 0, 1, 2, 0, 0, 2, 1],
          [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1]),
}


def multiply(a: State, b: State) -> State:
    """Group product: apply `a`, then `b` (b given as a 'move cube')."""
    cp = tuple(a[b[i]] for i in range(8))
    co = tuple((a[8 + b[i]] + b[8 + i]) % 3 for i in range(8))
    ep = tuple(a[16 + b[16 + i]] for i in range(12))
    eo = tuple((a[28 + b[16 + i]] + b[28 + i]) % 2 for i in range(12))
    return cp + co + ep + eo


def _build_move_cubes() -> List[State]:
    cubes = []
    for f in FACES:
        cp, co, ep, eo = _CLOCKWISE[f]
        cw = tuple(cp) + tuple(co) + tuple(ep) + tuple(eo)
        ccw = multiply(multiply(cw, cw), cw)  # X' = X X X
        cubes += [cw, ccw]
    return cubes


MOVE_CUBES: List[State] = _build_move_cubes()


def apply_move(state: State, m: int) -> State:
    return multiply(state, MOVE_CUBES[m])


def apply_moves(state: State, moves: Iterable[int]) -> State:
    for m in moves:
        state = multiply(state, MOVE_CUBES[m])
    return state


def inverse_move(m: int) -> int:
    return m ^ 1


def inverse_sequence(moves: Sequence[int]) -> List[int]:
    return [m ^ 1 for m in reversed(moves)]


def is_solved(state: State) -> bool:
    return state == SOLVED


# -- notation --
def parse_moves(text: str) -> List[int]:
    """Parse e.g. "R U R' U2" -> move indices. X2 becomes two quarter turns."""
    out: List[int] = []
    for tok in text.split():
        face = FACES.index(tok[0])
        suffix = tok[1:]
        if suffix == "":
            out.append(2 * face)
        elif suffix in ("'", "’"):
            out.append(2 * face + 1)
        elif suffix == "2":
            out += [2 * face, 2 * face]
        else:
            raise ValueError(f"bad move token: {tok!r}")
    return out


def format_moves(moves: Sequence[int]) -> str:
    return " ".join(MOVE_NAMES[m] for m in moves)


# -- validity --
def _parity(perm: Sequence[int]) -> int:
    p, seen = 0, [False] * len(perm)
    for i in range(len(perm)):
        if not seen[i]:
            j, length = i, 0
            while not seen[j]:
                seen[j] = True
                j = perm[j]
                length += 1
            p ^= (length - 1) & 1
    return p


def is_valid(state: State) -> bool:
    """True iff the state is reachable from SOLVED by face turns."""
    cp, co, ep, eo = state[0:8], state[8:16], state[16:28], state[28:40]
    return (
        sorted(cp) == list(range(8))
        and sorted(ep) == list(range(12))
        and all(0 <= x < 3 for x in co) and sum(co) % 3 == 0
        and all(0 <= x < 2 for x in eo) and sum(eo) % 2 == 0
        and _parity(cp) == _parity(ep)
    )


# -- facelets --
# Sticker indices: U1..U9 = 0..8, R = 9..17, F = 18..26, D = 27..35,
# L = 36..44, B = 45..53 (each face read row by row, Kociemba layout).
_CORNER_FACELETS = [
    (8, 9, 20), (6, 18, 38), (0, 36, 47), (2, 45, 11),
    (29, 26, 15), (27, 44, 24), (33, 53, 42), (35, 17, 51),
]
_EDGE_FACELETS = [
    (5, 10), (7, 19), (3, 37), (1, 46), (32, 16), (28, 25),
    (30, 43), (34, 52), (23, 12), (21, 41), (50, 39), (48, 14),
]
_CORNER_COLORS = [tuple(FACES.index(c) for c in name) for name in
                  ("URF", "UFL", "ULB", "UBR", "DFR", "DLF", "DBL", "DRB")]
_EDGE_COLORS = [tuple(FACES.index(c) for c in name) for name in EDGES]


def to_facelet_colors(state: State) -> List[int]:
    """54 sticker colors as ints 0..5 (U,R,F,D,L,B)."""
    f = [0] * 54
    for face in range(6):
        f[9 * face + 4] = face  # centers are fixed
    for pos in range(8):
        cub, ori = state[pos], state[8 + pos]
        for n in range(3):
            f[_CORNER_FACELETS[pos][(n + ori) % 3]] = _CORNER_COLORS[cub][n]
    for pos in range(12):
        cub, ori = state[16 + pos], state[28 + pos]
        for n in range(2):
            f[_EDGE_FACELETS[pos][(n + ori) % 2]] = _EDGE_COLORS[cub][n]
    return f


def to_facelets(state: State) -> str:
    """54-char string in URFDLB order (Kociemba solver input format)."""
    return "".join(FACES[c] for c in to_facelet_colors(state))


def from_facelets(s: str) -> State:
    """Inverse of to_facelets. Raises ValueError on an impossible sticker layout."""
    if len(s) != 54:
        raise ValueError("facelet string must have 54 characters")
    col = [FACES.index(ch) for ch in s]
    cp, co, ep, eo = [0] * 8, [0] * 8, [0] * 12, [0] * 12
    for pos in range(8):
        fac = _CORNER_FACELETS[pos]
        ori = next((o for o in range(3) if col[fac[o]] in (0, 3)), None)  # U/D sticker
        if ori is None:
            raise ValueError(f"corner at {CORNERS[pos]} has no U/D sticker")
        c1, c2 = col[fac[(ori + 1) % 3]], col[fac[(ori + 2) % 3]]
        for j in range(8):
            if _CORNER_COLORS[j][1] == c1 and _CORNER_COLORS[j][2] == c2:
                cp[pos], co[pos] = j, ori
                break
        else:
            raise ValueError(f"unrecognised corner at {CORNERS[pos]}")
    for pos in range(12):
        a, b = col[_EDGE_FACELETS[pos][0]], col[_EDGE_FACELETS[pos][1]]
        for j in range(12):
            if _EDGE_COLORS[j] == (a, b):
                ep[pos], eo[pos] = j, 0
                break
            if _EDGE_COLORS[j] == (b, a):
                ep[pos], eo[pos] = j, 1
                break
        else:
            raise ValueError(f"unrecognised edge at {EDGES[pos]}")
    state = tuple(cp) + tuple(co) + tuple(ep) + tuple(eo)
    if not is_valid(state):
        raise ValueError("sticker layout is not a reachable cube state")
    return state
