"""Labeled validation states for monitoring 3x3 training (train.py --val).

These are NOT the evaluation test sets: they use their own seed, so watching
them during training (or picking a checkpoint with them) never touches the
states the final comparison is reported on.

    python3 -m learned.make_val                     # 300 states, walks 1..14
    python3 -m learned.train --puzzle cube3 --val learned/data/val_cube3.json
"""
import argparse
import json
import os

import numpy as np

from cube.cube import to_facelets
from solvers.ida_star_numba import NumbaIDAStarSolver
from .puzzle import Cube3

VAL_SEED = 3_000_017


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--max-walk", type=int, default=14)
    ap.add_argument("--time-limit", type=float, default=120)
    ap.add_argument("--out", default="learned/data/val_cube3.json")
    args = ap.parse_args()

    pz = Cube3()
    states, lengths = pz.random_walks(args.n, args.max_walk, np.random.default_rng(VAL_SEED))
    ida = NumbaIDAStarSolver("pdb", time_limit=args.time_limit)
    items = []
    for i, (s, L) in enumerate(zip(states, lengths)):
        st = tuple(int(v) for v in s)
        r = ida.solve(st)
        items.append({"id": f"val_{i:04d}", "walk_length": int(L), "facelets": to_facelets(st),
                      "optimal_length": r.length if r.solved else None})
        if (i + 1) % 25 == 0:
            print(f"labeled {i + 1}/{args.n}", flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(items, open(args.out, "w"), indent=1)
    print(f"saved {args.out} ({sum(it['optimal_length'] is not None for it in items)} labeled)")


if __name__ == "__main__":
    main()
