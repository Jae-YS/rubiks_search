"""How much does taking the minimum over neighbors pull the training targets down?

    python3 -m analysis.target_bias
    python3 -m analysis.target_bias --checkpoint checkpoints/cube3_walk50/iter_70000.pt --out results/training/run2

On labeled Tier 1 states (true distance d known), compares two things with d:
  prediction  the network's estimate for the state itself
  target      1 + the smallest network estimate among the state's 12 neighbors,
              which is what training regresses the state toward (a correct target is exactly d)
Per true distance it reports the bias (mean error) and noise (spread of the error) of both.
target_minus_pred < 0 means the minimum over neighbors pulls values below the network's own
predictions: noise in the estimates turning into downward bias in the targets.

Saves <out>/target_bias.csv.
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

from cube.cube import apply_moves, from_facelets, parse_moves

MOVES = parse_moves("U U' D D' L L' R R' F F' B B'")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/cube3/iter_70000.pt")
    ap.add_argument("--per-depth", type=int, default=200, help="labeled states used per test file")
    ap.add_argument("--out", default="results/tables")
    args = ap.parse_args()
    from learned.heuristic import NeuralHeuristic
    h = NeuralHeuristic(args.checkpoint)

    rows = []
    for f in sorted(glob.glob("data/tier1_k*.json")):
        items = [i for i in json.load(open(f)) if i.get("optimal_length")][: args.per_depth]
        states = [from_facelets(i["facelets"]) for i in items]
        kids = [apply_moves(s, [m]) for s in states for m in MOVES]
        own = h.batch(np.array(states, dtype=np.int8))
        child = h.batch(np.array(kids, dtype=np.int8)).reshape(len(states), len(MOVES))
        for i, it in enumerate(items):
            d = it["optimal_length"]
            rows.append({"true": d, "pred_error": own[i] - d, "target_error": 1 + child[i].min() - d})

    t = pd.DataFrame(rows)
    s = t.groupby("true").agg(states=("true", "size"),
                              pred_bias=("pred_error", "mean"), pred_noise=("pred_error", "std"),
                              target_bias=("target_error", "mean"), target_noise=("target_error", "std"))
    s["target_minus_pred"] = s.target_bias - s.pred_bias
    print(f"checkpoint {args.checkpoint}\n")
    print(s.round(2).to_string())
    print("\ntarget_minus_pred < 0: targets sit below the network's own predictions (the minimum "
          "pulls values down).\nA correct target equals the true distance exactly (target_bias 0).")
    os.makedirs(args.out, exist_ok=True)
    s.to_csv(f"{args.out}/target_bias.csv")
    print(f"saved {args.out}/target_bias.csv")


if __name__ == "__main__":
    main()