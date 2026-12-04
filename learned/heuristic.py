"""Learned heuristic wrapper with the batched interface the search code uses.

    h = NeuralHeuristic("checkpoints/cube3/iter_70000.pt")
    h.batch(states)       # (N, D) int8 array -> (N,) float array, the fast path
    h(state_tuple)        # one state at a time, for the existing solvers (slow)

Outputs are clamped at 0, and solved states always get 0.
"""
from __future__ import annotations

import numpy as np
import torch

from .model import load_checkpoint, pick_device
from .puzzle import PUZZLES


class NeuralHeuristic:
    def __init__(self, checkpoint: str, device: str = "auto", batch_size: int = 16384):
        self.device = pick_device(device)
        self.model, ck = load_checkpoint(checkpoint, self.device)
        self.puzzle = PUZZLES[ck["cfg"]["puzzle"]]()
        self.batch_size = batch_size
        self.calls = 0          # number of states evaluated (inference cost)
        self.seconds = 0.0      # time spent in batch()

    @torch.no_grad()
    def batch(self, states: np.ndarray) -> np.ndarray:
        import time
        t0 = time.perf_counter()
        out = np.empty(len(states), dtype=np.float32)
        for i in range(0, len(states), self.batch_size):
            chunk = states[i:i + self.batch_size]
            x = torch.from_numpy(self.puzzle.encode(chunk)).to(self.device)
            out[i:i + len(chunk)] = self.model(x).float().cpu().numpy()
        np.maximum(out, 0, out=out)
        out[self.puzzle.is_solved(states)] = 0
        self.calls += len(states)
        self.seconds += time.perf_counter() - t0
        return out

    def __call__(self, state) -> float:
        return float(self.batch(np.asarray(state, dtype=np.int8)[None])[0])
