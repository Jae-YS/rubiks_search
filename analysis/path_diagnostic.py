"""Heuristic values along an optimal solution: where does the network mislead the search?

    python3 -m analysis.path_diagnostic --instance tier1_k14_013
    python3 -m analysis.path_diagnostic --instance tier2_037 --checkpoint checkpoints/cube3/iter_70000.pt

Takes the verified optimal solution IDA*+PDB found for the state (from results/full,
results/tier1b or results/tier2), walks it move by move, and at every state prints the
true remaining distance, the network's prediction and the PDB's. A network value above
the true distance (by more than half a move) is marked OVER: an overestimate on the
optimal path makes A* prefer other paths, which is how an inadmissible heuristic loses
optimality.

Saves results/tables/path_<instance>.csv.
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

from cube.cube import apply_moves, from_facelets, parse_moves

RESULT_FOLDERS = ["results/full", "results/tier1b", "results/tier2"]


def test_file(instance):
    """tier1_k14_013 -> data/tier1_k14.json, tier2_037 -> data/tier2.json"""
    stem = instance.rsplit("_", 1)[0]
    return f"data/{stem}.json"


def optimal_solution(instance):
    for folder in RESULT_FOLDERS:
        for f in glob.glob(f"{folder}/ida_pdb*.csv"):
            d = pd.read_csv(f)
            r = d[(d.instance == instance) & (d.status == "solved") & d.verified.astype(bool)]
            if len(r):
                return r.iloc[-1].solution, f
    raise SystemExit(f"no verified IDA*+PDB solution for {instance} in {RESULT_FOLDERS}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", required=True)
    ap.add_argument("--checkpoint", default="checkpoints/cube3/iter_70000.pt")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    item = next((i for i in json.load(open(test_file(args.instance))) if i["id"] == args.instance), None)
    if item is None:
        raise SystemExit(f"{args.instance} not found in {test_file(args.instance)}")
    sol, src = optimal_solution(args.instance)
    moves = parse_moves(sol)

    states = [from_facelets(item["facelets"])]
    for m in moves:
        states.append(apply_moves(states[-1], [m]))

    from learned.heuristic import NeuralHeuristic
    from solvers.pdb import PatternDatabaseHeuristic
    nn = NeuralHeuristic(args.checkpoint, device=args.device).batch(np.array(states, dtype=np.int8))
    pdb = PatternDatabaseHeuristic("pdb")

    rows = [{"step": i, "move_next": sol.split()[i] if i < len(moves) else "",
             "true": len(moves) - i, "network": round(float(nn[i]), 2), "pdb": pdb(s)}
            for i, s in enumerate(states)]
    t = pd.DataFrame(rows)
    t["network_error"] = (t.network - t["true"]).round(2)
    t["over"] = np.where(t.network > t["true"] + 0.5, "OVER", "")

    print(f"{args.instance}: optimal length {len(moves)} (from {src})\n")
    print(t.to_string(index=False))
    n_over = (t.over == "OVER").sum()
    print(f"\nnetwork overestimates by more than half a move at {n_over} of {len(t)} states on the optimal path"
          + (f"; largest {t.network_error.max():.2f} at step {int(t.network_error.idxmax())}" if n_over else ""))
    os.makedirs("results/tables", exist_ok=True)
    out = f"results/tables/path_{args.instance}.csv"
    t.to_csv(out, index=False)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
