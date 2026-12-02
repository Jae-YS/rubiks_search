"""Does a higher weight ever solve a state that A* (w = 1) could not?

For every heuristic, depth and weight, compares each state's status at that
weight against its status at w = 1:

    gained   w = 1 failed, this weight solved   <- the cell that matters
    lost     w = 1 solved, this weight failed
    both     both solved
    neither  both failed

    python3 -m analysis.coverage_vs_astar                          # results/full
    python3 -m analysis.coverage_vs_astar results/tier1b_pilot
    python3 -m analysis.coverage_vs_astar results/full --detail    # also print each crosstab

Saves results/tables/coverage_<folder>.csv.
"""
import argparse
import os

import pandas as pd

from analysis.results_lib import load


def coverage(df):
    ws = df[df.solver == "weighted_astar"]
    rows = []
    for (h, k), g in ws.groupby(["heuristic", "scramble_depth"]):
        st = g.pivot_table(index="instance", columns="weight", values="status", aggfunc="first")
        if 1.0 not in st.columns:
            continue
        base = st[1.0] == "solved"
        for w in st.columns:
            if w == 1.0:
                continue
            pair = st[[1.0, w]].dropna()           # states run at both weights
            b, o = pair[1.0] == "solved", pair[w] == "solved"
            rows.append({"heuristic": h, "scramble_depth": k, "weight": w,
                         "n": len(pair),
                         "gained": int((~b & o).sum()),
                         "lost": int((b & ~o).sum()),
                         "both": int((b & o).sum()),
                         "neither": int((~b & ~o).sum())})
    return pd.DataFrame(rows), ws


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?", default="results/full")
    ap.add_argument("--detail", action="store_true", help="print the full status crosstabs")
    args = ap.parse_args()

    table, ws = coverage(load(args.folder))
    if table.empty:
        raise SystemExit("no Weighted A* runs with a w = 1 baseline found")
    pd.set_option("display.width", 200)
    print(table.to_string(index=False))

    total = table.gained.sum()
    print(f"\nstates solved at a higher weight but not by A*: {total}")
    if total:
        print(table[table.gained > 0].to_string(index=False))

    if args.detail:
        for (h, k), g in ws.groupby(["heuristic", "scramble_depth"]):
            st = g.pivot_table(index="instance", columns="weight", values="status", aggfunc="first")
            for w in [c for c in st.columns if c != 1.0]:
                if 1.0 in st.columns:
                    print(f"\n{h}, k={k}: rows w=1, columns w={w:g}")
                    print(pd.crosstab(st[1.0], st[w]))

    os.makedirs("results/tables", exist_ok=True)
    out = f"results/tables/coverage_{os.path.basename(args.folder.rstrip('/'))}.csv"
    table.to_csv(out, index=False)
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()