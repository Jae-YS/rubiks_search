"""Tier 2 (100 uniformly random states): every method against Kociemba.

    python3 -m analysis.tier2_summary

Reads results/tier2/*.csv and the kociemba_qtm / kociemba_htm fields of data/tier2.json.
Kociemba keeps its solutions short in half turns (HTM), so each method is compared in
both metrics. Half-turn lengths of our solutions come from results_lib.metric_lengths,
which merges commuting moves on opposite faces (R L R = R2 L).

Every length comparison uses only the states that method solved, compared with
Kociemba on those same states. Medians of different methods cover different states,
so they are not compared with each other here.

Saves to results/tables/:
  tier2_summary.csv      per method: solved, failures, lengths in both metrics vs Kociemba, time
  tier2_vs_optimal.csv   neural solutions on the states IDA* solved optimally
  tier2_vs_w10.csv       neural vs Weighted A* w=10 on the states both solved
"""
import json
import os

import pandas as pd

from analysis.results_lib import load, method_label, metric_lengths

OUT = "results/tables"


def main():
    items = {i["id"]: i for i in json.load(open("data/tier2.json"))}
    d = load("results/tier2")
    d["method"] = method_label(d)
    s = d[d.status == "solved"].copy()
    s[["qtm", "htm"]] = s.solution.apply(lambda x: pd.Series(metric_lengths(x)))
    s["koc_qtm"] = s.instance.map(lambda i: items[i]["kociemba_qtm"])
    s["koc_htm"] = s.instance.map(lambda i: items[i]["kociemba_htm"])
    if (s.qtm != s.length).any():
        print(f"note: {(s.qtm != s.length).sum()} solutions shorten when redundant moves are merged")

    rows = []
    for m, g in d.groupby("method"):
        sg = s[s.method == m]
        r = {"method": m, "states": len(g), "solved": len(sg)}
        for st, n in g[g.status != "solved"].status.value_counts().items():
            r[f"fail_{st}"] = n
        if len(sg):
            for metric in ("qtm", "htm"):
                k = sg[f"koc_{metric}"]
                r[f"median_{metric}"] = sg[metric].median()
                r[f"koc_median_{metric}"] = k.median()
                r[f"ratio_{metric}"] = round((sg[metric] / k).mean(), 3)
                r[f"shorter_{metric}"] = int((sg[metric] < k).sum())
                r[f"equal_{metric}"] = int((sg[metric] == k).sum())
                r[f"longer_{metric}"] = int((sg[metric] > k).sum())
            r["median_s"] = round(sg.time_s.median(), 3)
            if "nn_seconds" in sg and sg.nn_seconds.notna().any():
                r["nn_share"] = round((sg.nn_seconds / sg.time_s).median(), 2)
        rows.append(r)
    summary = pd.DataFrame(rows).set_index("method")
    fail_cols = [c for c in summary if c.startswith("fail_")]
    summary[fail_cols] = summary[fail_cols].fillna(0).astype(int)
    os.makedirs(OUT, exist_ok=True)
    summary.to_csv(f"{OUT}/tier2_summary.csv")
    pd.set_option("display.width", 200)
    print("== Each method vs Kociemba, on the states that method solved")
    print(summary[[c for c in ["states", "solved", "median_qtm", "koc_median_qtm", "shorter_qtm",
                               "median_htm", "koc_median_htm", "shorter_htm", "equal_htm",
                               "longer_htm", "median_s", "nn_share"] if c in summary]].to_string(), "\n")
    fails = summary[[c for c in summary if c.startswith("fail_")]]
    if len(fails.columns):
        print("== Failures by cause");  print(fails.astype(int).to_string(), "\n")

    # Neural solutions on the states IDA* solved (the only proven optima on Tier 2).
    opt = s[s.solver.str.contains("ida")].set_index("instance").qtm.rename("optimal_qtm")
    nn = s[s.heuristic == "neural"]
    vs_opt = (nn[nn.instance.isin(opt.index)].join(opt, on="instance")
              [["method", "instance", "qtm", "optimal_qtm", "koc_qtm"]].sort_values(["instance", "method"]))
    vs_opt.to_csv(f"{OUT}/tier2_vs_optimal.csv", index=False)
    print(f"== Neural vs optimal, on the {len(opt)} states IDA* solved")
    print(vs_opt.to_string(index=False) if len(vs_opt) else "none", "\n")

    # Neural vs Weighted A* w=10 on the states both solved.
    w10 = s[s.method == "weighted_astar pdb w=10"].set_index("instance").qtm
    rows = []
    for m, g in nn.groupby("method"):
        g = g.set_index("instance").qtm.reindex(w10.index).dropna()
        rows.append({"method": m, "states": len(g), "median_qtm": g.median(),
                     "w10_median_qtm": w10[g.index].median()})
    vs_w10 = pd.DataFrame(rows)
    vs_w10.to_csv(f"{OUT}/tier2_vs_w10.csv", index=False)
    print(f"== Neural vs Weighted A* w=10, on the {len(w10)} states w=10 solved")
    print(vs_w10.to_string(index=False) if len(vs_w10) else "none")
    print(f"\nsaved {OUT}/tier2_summary.csv, tier2_vs_optimal.csv, tier2_vs_w10.csv")


if __name__ == "__main__":
    main()
