"""Compare two trained models on the same states, setting by setting.

    python3 -m analysis.compare_models results/neural_dev/run1 results/neural_dev/run2 \
        --names run1 run2 --testset data/dev_random.json

Each folder holds run_benchmark CSVs for one model (same file names in both, e.g.
neural_w2.csv). For every setting it reports, per model: states solved, failures by cause,
median length, median time; then, on the states both models solved, how often model B's
solution was shorter, equal or longer than model A's. With --testset and Kociemba fields
in it, lengths are also compared with Kociemba in quarter and half turns.

Saves <folder B>/compare_vs_<name A>.csv.
"""
import argparse
import glob
import json
import os

import pandas as pd

from analysis.results_lib import metric_lengths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a"); ap.add_argument("b")
    ap.add_argument("--names", nargs=2, default=["A", "B"])
    ap.add_argument("--testset", help="state file with kociemba_qtm / kociemba_htm (optional)")
    args = ap.parse_args()
    na, nb = args.names
    koc = {}
    if args.testset:
        koc = {i["id"]: i for i in json.load(open(args.testset)) if "kociemba_qtm" in i}

    rows = []
    for fa in sorted(glob.glob(f"{args.a}/*.csv")):
        fb = f"{args.b}/{os.path.basename(fa)}"
        if not os.path.exists(fb):
            print(f"skip {os.path.basename(fa)}: not in {args.b}")
            continue
        setting = os.path.splitext(os.path.basename(fa))[0]
        da, db = pd.read_csv(fa).set_index("instance"), pd.read_csv(fb).set_index("instance")
        common = da.index.intersection(db.index)
        da, db = da.loc[common], db.loc[common]
        r = {"setting": setting, "states": len(common)}
        for n, d in [(na, da), (nb, db)]:
            s = d[d.status == "solved"]
            r[f"{n}_solved"] = len(s)
            r[f"{n}_fail"] = ", ".join(f"{k} {v}" for k, v in d[d.status != "solved"].status.value_counts().items()) or "-"
            r[f"{n}_median_len"] = s.length.median()
            r[f"{n}_median_s"] = round(s.time_s.median(), 2)
            if koc:
                htm = s.solution.map(lambda x: metric_lengths(x)[1])
                r[f"{n}_median_htm"] = htm.median()
        both = da.index[(da.status == "solved") & (db.status == "solved")]
        diff = db.loc[both, "length"] - da.loc[both, "length"]
        r.update({"both_solved": len(both), f"{nb}_shorter": int((diff < 0).sum()),
                  "equal": int((diff == 0).sum()), f"{nb}_longer": int((diff > 0).sum()),
                  f"mean_{nb}_minus_{na}": round(diff.mean(), 2) if len(diff) else None})
        rows.append(r)

    t = pd.DataFrame(rows).set_index("setting")
    if koc:
        t["kociemba_median_qtm"] = pd.Series({i: v["kociemba_qtm"] for i, v in koc.items()}).median()
        t["kociemba_median_htm"] = pd.Series({i: v["kociemba_htm"] for i, v in koc.items()}).median()
    pd.set_option("display.width", 220)
    print(t.T.to_string())
    out = f"{args.b}/compare_vs_{na}.csv"
    t.to_csv(out)
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
