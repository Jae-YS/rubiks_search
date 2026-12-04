"""Vectorized (NumPy) puzzle operations for training and batched search.

States are int8 arrays, shape (N, D). Two puzzles share one interface:

  Cube3  3x3x3, D = 40 (same layout as cube.cube), 12 quarter-turn moves
  Cube2  2x2x2, D = 16 (corners only), 6 moves U U' R R' F F'.
         The DBL corner never moves under U/R/F, so it acts as the fixed
         reference frame (no whole-puzzle rotations): 3,674,160 states.

Moves are applied exactly as cube.cube.multiply does, so Cube3 here and the
tuple simulator always agree (tests/test_learned.py checks this).
"""
from __future__ import annotations

import numpy as np

from cube.cube import (MOVE_CUBES, SOLVED, _CORNER_COLORS, _CORNER_FACELETS,
                       _EDGE_COLORS, _EDGE_FACELETS)


def _move_tables(move_cubes, n_corners_only=False):
    """Per move: an index array P (gather) and an add array A, so that
    child = state[:, P] + A, then orientations are reduced mod 3 / mod 2."""
    P, A = [], []
    for mc in move_cubes:
        cp, co = mc[0:8], mc[8:16]
        p = list(cp) + [8 + c for c in cp]
        a = [0] * 8 + list(co)
        if not n_corners_only:
            ep, eo = mc[16:28], mc[28:40]
            p += [16 + e for e in ep] + [28 + e for e in ep]
            a += [0] * 12 + list(eo)
        P.append(p)
        A.append(a)
    return np.array(P, dtype=np.int64), np.array(A, dtype=np.int8)


class Puzzle:
    name: str
    D: int
    n_moves: int
    n_stickers: int

    def __init__(self):
        self.solved = np.array(self._solved_tuple, dtype=np.int8)

    # ---- moves -----------------------------------------------------------
    def _fix_mod(self, x):
        x[..., 8:16] %= 3
        if self.D == 40:
            x[..., 28:40] %= 2
        return x

    def apply(self, states: np.ndarray, moves: np.ndarray) -> np.ndarray:
        """One move per state: states (N, D), moves (N,) -> (N, D)."""
        out = np.take_along_axis(states, self.P[moves], axis=1) + self.A[moves]
        return self._fix_mod(out)

    def children(self, states: np.ndarray) -> np.ndarray:
        """All moves from every state: (N, D) -> (N, n_moves, D)."""
        out = states[:, self.P] + self.A[None, :, :]
        return self._fix_mod(out)

    def is_solved(self, states: np.ndarray) -> np.ndarray:
        return np.all(states == self.solved, axis=-1)

    # ---- data ------------------------------------------------------------
    def random_walks(self, n: int, max_len: int, rng: np.random.Generator,
                     min_len: int = 1):
        """n states, each a random walk of uniformly random length in
        [min_len, max_len] from solved, with no immediate reversals.
        Returns (states, lengths)."""
        lengths = rng.integers(min_len, max_len + 1, size=n)
        cur = np.repeat(self.solved[None], n, axis=0)
        out = cur.copy()
        last = np.full(n, -1)
        for t in range(1, max_len + 1):
            m = rng.integers(0, self.n_moves, size=n)
            rev = (last >= 0) & (m == (last ^ 1))
            while rev.any():                    # redraw immediate reversals
                m[rev] = rng.integers(0, self.n_moves, size=rev.sum())
                rev = (last >= 0) & (m == (last ^ 1))
            cur = self.apply(cur, m)
            last = m
            hit = lengths == t
            out[hit] = cur[hit]
        return out, lengths

    # ---- network input ---------------------------------------------------
    def sticker_colors(self, states: np.ndarray) -> np.ndarray:
        """(N, n_stickers) color ids 0..5."""
        n = states.shape[0]
        col = np.empty((n, self.n_stickers), dtype=np.int8)
        for i, c in self._fixed_stickers:
            col[:, i] = c
        for p in range(8):
            cub, ori = states[:, p].astype(np.int64), states[:, 8 + p].astype(np.int64)
            for j in range(3):
                col[:, self._cf[p][j]] = self._cc[cub, (j - ori) % 3]
        if self.D == 40:
            for p in range(12):
                cub, ori = states[:, 16 + p].astype(np.int64), states[:, 28 + p].astype(np.int64)
                for j in range(2):
                    col[:, self._ef[p][j]] = self._ec[cub, (j - ori) % 2]
        return col

    def encode(self, states: np.ndarray) -> np.ndarray:
        """One-hot sticker encoding, float32 (N, n_stickers * 6)."""
        col = self.sticker_colors(states)
        x = np.zeros((col.shape[0], self.n_stickers, 6), dtype=np.float32)
        np.put_along_axis(x, col[..., None].astype(np.int64), 1.0, axis=2)
        return x.reshape(col.shape[0], -1)

    @property
    def input_dim(self) -> int:
        return self.n_stickers * 6


class Cube3(Puzzle):
    name, D, n_moves, n_stickers = "cube3", 40, 12, 54
    _solved_tuple = SOLVED

    def __init__(self):
        self.P, self.A = _move_tables(MOVE_CUBES)
        self._cf, self._ef = _CORNER_FACELETS, _EDGE_FACELETS
        self._cc = np.array(_CORNER_COLORS, dtype=np.int8)
        self._ec = np.array(_EDGE_COLORS, dtype=np.int8)
        self._fixed_stickers = [(9 * f + 4, f) for f in range(6)]   # centers
        super().__init__()


class Cube2(Puzzle):
    """2x2x2 with the DBL corner fixed. Stickers are numbered 0..23 by
    taking the 24 corner facelets of the 3x3 layout in order."""
    name, D, n_moves, n_stickers = "cube2", 16, 6, 24
    _solved_tuple = SOLVED[0:16]

    def __init__(self):
        # U, U', R, R', F, F' are moves 0..5 of the 3x3 move set
        self.P, self.A = _move_tables(MOVE_CUBES[0:6], n_corners_only=True)
        facelets = sorted({f for trip in _CORNER_FACELETS for f in trip})
        remap = {f: i for i, f in enumerate(facelets)}
        self._cf = [tuple(remap[f] for f in trip) for trip in _CORNER_FACELETS]
        self._cc = np.array(_CORNER_COLORS, dtype=np.int8)
        self._fixed_stickers = []
        super().__init__()


PUZZLES = {"cube2": Cube2, "cube3": Cube3}


def corner_index(states: np.ndarray) -> np.ndarray:
    """Vectorized cube.coords.corner_index (0 .. 88,179,839)."""
    cp = states[:, 0:8].astype(np.int64)
    rank = np.zeros(len(states), dtype=np.int64)
    for i in range(8):
        smaller = (cp[:, i + 1:] < cp[:, i:i + 1]).sum(axis=1)
        rank = rank * (8 - i) + smaller
    ori = np.zeros(len(states), dtype=np.int64)
    for i in range(7):
        ori = ori * 3 + states[:, 8 + i]
    return rank * 2187 + ori
