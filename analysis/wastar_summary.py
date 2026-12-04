"""Weighted A* summary on Tier 1 (results/full) -> results/tables/wastar_summary.csv.

    python3 -m analysis.wastar_summary
"""
import os

from analysis.results_lib import load, optimal

df = load()
opt = optimal(df)
ws = df[df.solver == "weighted_astar"].join(opt, on="instance")
group = ["heuristic", "scramble_depth", "weight"]

rates = ws.groupby(group).status.value_counts(normalize=True).unstack(fill_value=0)

ok = ws[ws.status == "solved"]
base = ok[ok.weight == 1].set_index(["heuristic", "instance"])["nodes_expanded"].rename("n1")
r = ok.join(base, on=["heuristic", "instance"]).dropna(subset=["n1"])
r["ratio"] = r.nodes_expanded / r.n1
r["gap"] = r.length / r.opt

summary = r.groupby(group).agg(
    n_solved=("instance", "size"),
    median_ratio=("ratio", "median"),
    p90_ratio=("ratio", lambda x: x.quantile(0.9)),
    mean_gap=("gap", "mean"),
).join(rates).round(3)

os.makedirs("results/tables", exist_ok=True)
summary.to_csv("results/tables/wastar_summary.csv")
print(summary.to_string())