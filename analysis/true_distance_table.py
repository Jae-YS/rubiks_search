"""True optimal distance vs scramble depth k, from the labels in data/<tier>_k*.json.

    python3 -m analysis.true_distance_table                  # Tier 1
    python3 -m analysis.true_distance_table --tier tier1b    # intermediate tier

Run analysis.label_tier1 first so optimal_length is filled in.
Saves results/tables/true_distance_<tier>.csv.
"""
import argparse
import glob
import json
import os

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="tier1")
    args = ap.parse_args()

    files = sorted(glob.glob(f"data/{args.tier}_k*.json"))
    if not files:
        raise SystemExit(f"no files match data/{args.tier}_k*.json")
    d = pd.DataFrame([it for p in files for it in json.load(open(p))])

    lab = d.dropna(subset=["optimal_length"])
    lab = lab.assign(optimal_length=lab.optimal_length.astype(int))

    table = pd.crosstab(lab.scramble_depth, lab.optimal_length, margins=True)
    print("rows: scramble depth k, columns: true optimal distance\n")
    print(table)

    shorter = (lab.optimal_length < lab.scramble_depth).groupby(lab.scramble_depth).mean()
    mean_dist = lab.groupby("scramble_depth").optimal_length.mean()
    unlabeled = d.optimal_length.isna().groupby(d.scramble_depth).sum()
    summary = pd.DataFrame({"mean_true_distance": mean_dist,
                            "fraction_shorter_than_k": shorter,
                            "unlabeled": unlabeled}).round(3)
    print("\n", summary)

    odd = lab[(lab.optimal_length - lab.scramble_depth) % 2 != 0]
    print(f"\nparity violations (distance and k differ in even/odd): {len(odd)}")

    os.makedirs("results/tables", exist_ok=True)
    out = f"results/tables/true_distance_{args.tier}.csv"
    table.to_csv(out)
    summary.to_csv(out.replace(".csv", "_summary.csv"))
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()