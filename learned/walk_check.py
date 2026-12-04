"""Compare checkpoints by their mean prediction on random walks of each length.

If the deep columns (22, 26, 30) stop rising between checkpoints, the network
has stopped distinguishing deep states, whatever the validation MAE says.

    python3 -m learned.walk_check checkpoints/cube3_v2            # every iter_*.pt + latest.pt
    python3 -m learned.walk_check a/latest.pt b/latest.pt --device cpu

Uses its own seed, so it never touches the evaluation test sets.
"""
import argparse
import glob
import os
import re

import numpy as np

from .heuristic import NeuralHeuristic
from .puzzle import PUZZLES

LENGTHS = (5, 10, 14, 18, 22, 26, 30)


def checkpoints(paths):
    out = []
    for p in paths:
        if os.path.isdir(p):
            snaps = sorted(glob.glob(os.path.join(p, "iter_*.pt")),
                           key=lambda f: int(re.findall(r"iter_(\d+)", f)[0]))
            out += snaps + ([os.path.join(p, "latest.pt")] if os.path.exists(os.path.join(p, "latest.pt")) else [])
        else:
            out.append(p)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+", help="checkpoint files or checkpoint folders")
    ap.add_argument("--n", type=int, default=1000, help="states per walk length")
    ap.add_argument("--seed", type=int, default=5_000_011)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    files = checkpoints(args.paths)
    if not files:
        raise SystemExit("no checkpoints found")
    print(f"{'checkpoint':40s} " + " ".join(f"{L:>6d}" for L in LENGTHS))
    for f in files:
        h = NeuralHeuristic(f, device=args.device)
        rng = np.random.default_rng(args.seed)              # identical states for every checkpoint
        means = []
        for L in LENGTHS:
            s, _ = h.puzzle.random_walks(args.n, L, rng, min_len=L)
            means.append(h.batch(s).mean())
        name = os.path.join(os.path.basename(os.path.dirname(f)), os.path.basename(f))
        print(f"{name:40s} " + " ".join(f"{m:6.1f}" for m in means), flush=True)


if __name__ == "__main__":
    main()
