"""Scramble generators for the two test tiers.

Always pass an explicit `random.Random(seed)` so test sets are reproducible.
"""
from __future__ import annotations

import random
from typing import List, Tuple

from .cube import SOLVED, State, apply_moves, is_valid, _parity


def random_walk(k: int, rng: random.Random) -> Tuple[List[int], State]:
    """Tier 1: k random quarter turns with no immediate reversal (X then X').
    k only upper-bounds the optimal distance; label with IDA*/BFS for the truth.
    """
    moves: List[int] = []
    for _ in range(k):
        while True:
            m = rng.randrange(12)
            if not moves or m != (moves[-1] ^ 1):
                break
        moves.append(m)
    return moves, apply_moves(SOLVED, moves)


def random_state(rng: random.Random) -> State:
    """Tier 2: a uniformly random reachable state (sample cubies, fix parity)."""
    cp = list(range(8)); rng.shuffle(cp)
    ep = list(range(12)); rng.shuffle(ep)
    if _parity(cp) != _parity(ep):          # permutation parities must match
        ep[0], ep[1] = ep[1], ep[0]
    co = [rng.randrange(3) for _ in range(7)]
    co.append((-sum(co)) % 3)                # twist sum must be 0 mod 3
    eo = [rng.randrange(2) for _ in range(11)]
    eo.append(sum(eo) % 2)                   # flip sum must be 0 mod 2
    state = tuple(cp) + tuple(co) + tuple(ep) + tuple(eo)
    assert is_valid(state)
    return state 
