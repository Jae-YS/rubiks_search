"""Neural runs next to the classical methods, on the same states.

    python3 -m analysis.neural_summary --tier tier1     # results/full + results/tier1_neural
    python3 -m analysis.neural_summary --tier tier1b    # results/tier1b + results/tier1b_neural

Classical rows are restricted to the states the neural runs used (the first 100 per depth).
Optimal lengths come from verified IDA*+PDB solutions (results_lib.optimal), falling back
to the optimal_length labels in the test sets.

Saves to results/tables/<tier>_neural_*.csv:
  solved     states solved per method and depth
  optimal    neural only: share of solved states with an optimal length, mean and max gap,
             on states whose optimal length is known (for tier1b these are the easier
             states, the ones IDA* could solve)
  failures   neural only: failures by cause (memory_limit, timeout, failed = beam found nothing)
  time       neural only: median seconds per solved state (clean only if nothing else ran)
  nodes      tier1 only, if neural w=1 batch=1 was run: median nodes expanded by neural A*,
             PDB A* and IDA* on the states all three solved
"""
import argparse
import os

import pandas as pd

from analysis.results_lib import DEFAULT_FOLDERS, load, method_label, optimal

OUT = "results/tables"
K = "scramble_depth"
NODE_METHODS = {"neural A*": "batch_wastar neural w=1 batch=1",
                "PDB A*": "weighted_astar pdb w=1",
                "IDA*": "ida_star_numba pdb"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", choices=["tier1", "tier1b"], required=True)
    args = ap.parse_args()
    nn = load(f"results/{args.tier}_neural")
    cl = load(DEFAULT_FOLDERS[args.tier])
    cl = cl[cl.instance.isin(nn.instance.unique())]
    d = pd.concat([cl, nn], ignore_index=True)
    d["method"] = method_label(d)
    opt = optimal(cl)
    d["opt"] = d.instance.map(opt).fillna(d.optimal_length)
    s = d[d.status == "solved"].copy()
    s["gap"] = s.length - s.opt
    neural = s.heuristic == "neural"

    tables = {}
    tables["solved"] = s.groupby(["method", K]).size().unstack(fill_value=0)

    g = s[neural & s.opt.notna()].groupby(["method", K]).gap
    tables["optimal"] = pd.concat({"states": g.size(), "optimal_share": g.apply(lambda x: (x == 0).mean()).round(3),
                                   "mean_gap": g.mean().round(2), "max_gap": g.max()}, axis=1)

    f = d[(d.heuristic == "neural") & (d.status != "solved")]
    tables["failures"] = (f.groupby(["method", "status"]).size().unstack(fill_value=0)
                          if len(f) else pd.DataFrame({"note": ["no neural failures"]}))

    tables["time"] = s[neural].groupby(["method", K]).time_s.median().round(3).unstack()

    if args.tier == "tier1" and NODE_METHODS["neural A*"] in set(s.method):
        n = s[s.method.isin(NODE_METHODS.values())].pivot_table(
            index=["instance", K], columns="method", values="nodes_expanded").dropna()
        n.columns = [next(k for k, v in NODE_METHODS.items() if v == c) for c in n.columns]
        nodes = n.groupby(K).median().round(0).astype(int)
        nodes["states"] = n.groupby(K).size()
        tables["nodes"] = nodes

    os.makedirs(OUT, exist_ok=True)
    pd.set_option("display.width", 200)
    for name, t in tables.items():
        t.to_csv(f"{OUT}/{args.tier}_neural_{name}.csv")
        print(f"== {name}\n{t.to_string()}\n")
    print(f"saved {OUT}/{args.tier}_neural_{{{','.join(tables)}}}.csv")


if __name__ == "__main__":
    main()
