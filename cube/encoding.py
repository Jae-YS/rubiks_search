"""Neural-network input encodings."""
from __future__ import annotations

from typing import Sequence

import numpy as np

from .cube import State, to_facelet_colors


def one_hot(state: State) -> np.ndarray:
    """324-dim float32 vector: 54 stickers x 6 colors."""
    colors = to_facelet_colors(state)
    x = np.zeros((54, 6), dtype=np.float32)
    x[np.arange(54), colors] = 1.0
    return x.reshape(-1)


def one_hot_batch(states: Sequence[State]) -> np.ndarray:
    """(N, 324) batch, for training / batched heuristic evaluation."""
    return np.stack([one_hot(s) for s in states])
