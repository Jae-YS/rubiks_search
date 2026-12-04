"""Summarize results/timing/rep*/ (serial repeats from scripts/timing_reps.sh).

    python3 -m analysis.timing_summary

For each configuration (solver, weight, depth), using only states solved in every repeat:
  median_s     median over states of each state's median time across repeats
                (the solve time to report)
  rep_spread   how much a configuration's median moved between repeats: (max - min) / median
                of the 5 per-repeat medians. Small = timings are stable.
  state_cv     median over states of each state's coefficient of variation across repeats
                (stdev / mean). Small = an individual solve is reproducible.
  vs_full      median, over the same states, of (time in results/full) / (serial time).
                Above 1 means the parallel main runs were slowed by sharing the machine.
Saves results/timing/summary.csv.
"""
import glob
import os

import pandas as pd

from analysis.results_lib import load

CFG = ["solver", "heuristic", "weight", "scramble_depth"]

def main():
    reps = sorted(glob.glob("results/timing/rep*"))
    if not reps:
        raise SystemExit("no results/timing/rep* folders; run scripts/timing_reps.sh first")
    df = pd.concat([load(r).assign(rep=os.path.basename(r)) for r in reps], ignore_index=True)
    df["weight"] = df.weight.fillna(0)          # 0 = not weighted (IDA*), so groupby keeps it

    # Only states solved in every repeat, so each state has the same number of times.
    solved = df[df.status == "solved"]
    n_rep = solved.groupby(CFG + ["instance"]).rep.nunique()
    keep = n_rep[n_rep == len(reps)].index
    s = solved.set_index(CFG + ["instance"]).loc[keep].reset_index()

    per_state = s.groupby(CFG + ["instance"]).time_s.agg(["median", "mean", "std"])
    per_state["cv"] = per_state["std"] / per_state["mean"]
    per_rep = s.groupby(CFG + ["rep"]).time_s.median().groupby(CFG)

    out = pd.DataFrame({
        "states": per_state.groupby(CFG).size(),
        "median_s": per_state.groupby(CFG)["median"].median(),
        "rep_spread": (per_rep.max() - per_rep.min()) / per_rep.median(),
        "state_cv": per_state.groupby(CFG).cv.median(),
    })

    # Compare with the parallel main runs on exactly the same states.
    if glob.glob("results/full/*.csv"):
        full = load("results/full")
        full["weight"] = full.weight.fillna(0)
        full = full[full.status == "solved"].set_index(CFG + ["instance"]).time_s
        ratio = (full.reindex(per_state.index) / per_state["median"]).dropna()
        out["vs_full"] = ratio.groupby(CFG).median()

    out = out.reset_index()
    out["weight"] = out.weight.replace(0, "-")
    print(f"{len(reps)} repeats; times in seconds; states solved in every repeat only\n")
    print(out.round(3).to_string(index=False))

    unsolved = df[df.status != "solved"].groupby(CFG).instance.nunique()
    if len(unsolved):
        print("\nstates not solved in at least one repeat (left out above):")
        print(unsolved.to_string())
    out.to_csv("results/timing/summary.csv", index=False)
    print("\nsaved results/timing/summary.csv")
    same_states(df)


def same_states(df):
    """Weighted A* weights compared on exactly the same states: per depth, the states
    every weight solved in every repeat, and the median of each state's median time."""
    wa = df[df.solver == "weighted_astar"]
    rows = []
    for (h, k), g in wa.groupby(["heuristic", "scramble_depth"]):
        solved = g[g.status == "solved"]
        n_rep = solved.groupby(["weight", "instance"]).rep.nunique()
        ok = n_rep[n_rep == g.rep.nunique()].reset_index()
        common = ok.groupby("instance").weight.nunique()
        common = common[common == g.weight.nunique()].index
        t = solved[solved.instance.isin(common)].groupby(["weight", "instance"]).time_s.median()
        for w, tw in t.groupby(level=0):
            fails = g[(g.weight == w) & (g.status != "solved")]
            rows.append({"heuristic": h, "scramble_depth": k, "weight": w, "common_states": len(common),
                         "median_s": round(tw.median(), 4),
                         "failed_runs": len(fails),
                         "failure_causes": ", ".join(f"{c} {n}" for c, n in fails.status.value_counts().items())})
    t = pd.DataFrame(rows)
    if len(t):
        t["vs_w1"] = (t.median_s / t.groupby(["heuristic", "scramble_depth"]).median_s.transform(
            lambda x: x[t.loc[x.index, "weight"] == 1].iloc[0] if (t.loc[x.index, "weight"] == 1).any() else float("nan"))).round(1)
    print("\n== Weighted A* weights on the same states (solved by every weight in every repeat)")
    print(t.to_string(index=False) if len(t) else "no Weighted A* repeats")
    t.to_csv("results/timing/same_states.csv", index=False)
    print("saved results/timing/same_states.csv")


if __name__ == "__main__":
    main()