"""Weighted A* vs IDA*: which states does each solve, and how long are the solutions?

    python3 -m analysis.wastar_vs_ida results/tier1b_pilot
    python3 -m analysis.wastar_vs_ida results/tier1b_full --weights 1 5 10
"""
import argparse

import pandas as pd

from analysis.results_lib import load


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--weights", type=float, nargs="+", default=[1.0, 5.0])
    args = ap.parse_args()
    pd.set_option("display.width", 200)

    df = load(args.folder)
    ida = df[df.solver.str.contains("ida")].set_index("instance")["status"].rename("ida")
    ws = df[df.solver == "weighted_astar"].join(ida, on="instance")

    for w in args.weights:
        sub = ws[ws.weight == w]
        if sub.empty:
            continue
        print(f"\nw={w:g}: rows depth + IDA* status, columns Weighted A* status")
        print(pd.crosstab([sub.scramble_depth, sub.ida], sub.status))

    ok = ws[(ws.status == "solved") & (ws.ida != "solved")]
    print("\nSolved by Weighted A* but not by IDA*:")
    if ok.empty:
        print("  none")
    else:
        ok = ok.assign(length_over_k=(ok.length / ok.scramble_depth).round(2))
        print(ok[["instance", "scramble_depth", "weight", "length", "length_over_k",
                  "nodes_expanded", "time_s"]].sort_values(["scramble_depth", "weight"])
              .to_string(index=False))

    print("\nSolution length of all solved Weighted A* runs, vs scramble length k:")
    solved = ws[ws.status == "solved"]
    print(solved.groupby(["scramble_depth", "weight"]).agg(
        n=("length", "size"), mean_len=("length", "mean"),
        max_len=("length", "max"), mean_time_s=("time_s", "mean")).round(2))


if __name__ == "__main__":
    main()