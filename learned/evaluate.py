"""Heuristic analysis: how close is each heuristic to the true distance?

On every labeled state of a tier (optimal_length filled in by analysis.label_tier1)
reports, per true distance: mean h, mean absolute error, and how often h
overestimates (> 0 means not admissible on that state).

    python3 -m learned.evaluate --checkpoint checkpoints/cube3/iter_70000.pt
    python3 -m learned.evaluate --checkpoint ... --tier tier1 --also pdb manhattan

Saves results/tables/heuristic_error_<tier>.csv. This is final evaluation:
do not use it to choose checkpoints or settings (use learned/make_val.py for that).
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

from cube.cube import from_facelets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--tier", default="tier1")
    ap.add_argument("--also", nargs="*", default=[], choices=["pdb", "manhattan"])
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    items = [it for p in sorted(glob.glob(f"data/{args.tier}_k*.json")) for it in json.load(open(p))
             if it.get("optimal_length") is not None]
    if not items:
        raise SystemExit(f"no labeled states in data/{args.tier}_k*.json (run analysis.label_tier1)")
    tuples = [from_facelets(it["facelets"]) for it in items]
    states = np.array(tuples, dtype=np.int8)
    true = np.array([it["optimal_length"] for it in items])

    from .heuristic import NeuralHeuristic
    nh = NeuralHeuristic(args.checkpoint, device=args.device)
    preds = {"neural": nh.batch(states)}
    print(f"neural: {len(states)} states in {nh.seconds:.2f} s "
          f"({nh.seconds / len(states) * 1e6:.1f} us per state)")
    if "pdb" in args.also:
        from solvers.pdb import PatternDatabaseHeuristic
        h = PatternDatabaseHeuristic("pdb")
        preds["pdb"] = np.array([h(s) for s in tuples], dtype=float)
    if "manhattan" in args.also:
        from solvers.heuristics import manhattan
        preds["manhattan"] = np.array([manhattan(s) for s in tuples], dtype=float)

    rows = []
    for name, pred in preds.items():
        err = pred - true
        for d in sorted(set(true)) + ["all"]:
            m = np.ones_like(true, bool) if d == "all" else true == d
            rows.append({"heuristic": name, "true_distance": d, "n": int(m.sum()),
                         "mean_h": pred[m].mean(), "mae": np.abs(err[m]).mean(),
                         "bias": err[m].mean(), "over_frac": (pred[m] > true[m] + 1e-6).mean(),
                         "over1_frac": (pred[m] >= true[m] + 1).mean(),
                         "max_over": max(0.0, err[m].max())})
    df = pd.DataFrame(rows).round(3)
    print(df.to_string(index=False))
    os.makedirs("results/tables", exist_ok=True)
    out = f"results/tables/heuristic_error_{args.tier}.csv"
    df.to_csv(out, index=False)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
