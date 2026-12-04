"""Cost-to-go network h_theta(s) (PyTorch). DeepCubeA-style residual MLP,
scaled down for a laptop. Only this file and train.py / heuristic.py import torch.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ResBlock(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.fc1, self.bn1 = nn.Linear(width, width), nn.BatchNorm1d(width)
        self.fc2, self.bn2 = nn.Linear(width, width), nn.BatchNorm1d(width)

    def forward(self, x):
        y = torch.relu(self.bn1(self.fc1(x)))
        y = self.bn2(self.fc2(y))
        return torch.relu(x + y)


class CostToGo(nn.Module):
    def __init__(self, input_dim: int, hidden: int = 1024, width: int = 512, blocks: int = 4):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.BatchNorm1d(hidden), nn.ReLU(),
            nn.Linear(hidden, width), nn.BatchNorm1d(width), nn.ReLU())
        self.blocks = nn.Sequential(*[ResBlock(width) for _ in range(blocks)])
        self.head = nn.Linear(width, 1)

    def forward(self, x):
        return self.head(self.blocks(self.stem(x))).squeeze(-1)


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_model(cfg: dict) -> CostToGo:
    return CostToGo(cfg["input_dim"], cfg["hidden"], cfg["width"], cfg["blocks"])


def load_checkpoint(path: str, device: torch.device):
    ck = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ck["cfg"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, ck
