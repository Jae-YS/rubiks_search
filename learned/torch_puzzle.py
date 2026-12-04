"""GPU versions of the puzzle operations used in training: random walks,
children and the one-hot encoding all run on the device, so the only thing
that crosses from CPU to GPU is nothing at all.

Each operation mirrors learned/tables.py exactly (same tables, same ops);
tests/test_learned_torch.py checks every one against the NumPy Puzzle.
States are int64 tensors of shape (N, D).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .tables import tables


class TorchPuzzle:
    def __init__(self, pz, device):
        self.pz, self.device = pz, device
        self.D, self.n_moves, self.n_stickers = pz.D, pz.n_moves, pz.n_stickers
        t = {k: torch.as_tensor(v, dtype=torch.long, device=device) for k, v in tables(pz).items()}
        self.t = t
        self.has_edges = len(t["e_slot"]) > 0

    # ---- moves -----------------------------------------------------------
    def children(self, s: torch.Tensor) -> torch.Tensor:
        """(N, D) -> (N, M, D)"""
        return torch.remainder(s[:, self.t["P"]] + self.t["A"].unsqueeze(0), self.t["mods"])

    def apply(self, s: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        """One move per state: (N, D), (N,) -> (N, D)"""
        idx = self.t["P"][m]                                   # (N, D)
        return torch.remainder(torch.gather(s, 1, idx) + self.t["A"][m], self.t["mods"])

    def is_solved(self, s: torch.Tensor) -> torch.Tensor:
        return (s == self.t["solved"]).all(dim=-1)

    # ---- data ------------------------------------------------------------
    def random_walks(self, n: int, max_len: int, gen: torch.Generator, min_len: int = 1):
        """Like Puzzle.random_walks: lengths uniform in [min_len, max_len], no
        immediate reversals (each later move is uniform over the M-1 others)."""
        dev, M = self.device, self.n_moves
        lengths = torch.randint(min_len, max_len + 1, (n,), generator=gen, device=dev)
        cur = self.t["solved"].unsqueeze(0).repeat(n, 1)
        out = cur.clone()
        m = torch.randint(0, M, (n,), generator=gen, device=dev)
        for step in range(1, max_len + 1):
            if step > 1:
                r = torch.randint(0, M - 1, (n,), generator=gen, device=dev)
                inv = torch.bitwise_xor(m, torch.ones_like(m))
                m = r + (r >= inv).long()                       # skip the inverse move
            cur = self.apply(cur, m)
            out = torch.where((lengths == step).unsqueeze(1), cur, out)
        return out, lengths

    # ---- network input ---------------------------------------------------
    def colors(self, s: torch.Tensor) -> torch.Tensor:
        t = self.t
        col = t["fixed"].unsqueeze(0).repeat(s.shape[0], 1)
        cub, ori = s[:, t["c_slot"]], s[:, 8 + t["c_slot"]]
        col[:, t["c_stk"]] = t["cc"][cub * 3 + torch.remainder(t["c_j"] - ori + 3, 3)]
        if self.has_edges:
            cub, ori = s[:, 16 + t["e_slot"]], s[:, 28 + t["e_slot"]]
            col[:, t["e_stk"]] = t["ec"][cub * 2 + torch.remainder(t["e_j"] - ori + 2, 2)]
        return col

    def encode(self, s: torch.Tensor) -> torch.Tensor:
        """(N, D) -> (N, n_stickers * 6) float32, identical to Puzzle.encode."""
        return F.one_hot(self.colors(s), 6).to(torch.float32).reshape(s.shape[0], -1)
