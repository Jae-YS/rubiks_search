"""Every figure for the report, from saved results. Runs no searches.

    python3 -m analysis.make_figures              # all figures -> results/figures/
    python3 -m analysis.make_figures --only solve_rate nodes

Run scripts/make_tables.sh first: several figures read its tables in results/tables/.
Each figure is saved as PNG (for viewing) and PDF (for the paper). A figure whose
inputs are missing is skipped with a message; the others are still made.

  solve_rate      share solved vs depth, Tier 1 -> Tier 1b -> Tier 2 (main figure)
  crossover       classical methods beyond Tier 1: where Weighted A* overtakes IDA*
  nodes           median nodes expanded vs depth on Tier 1: neural A*, PDB A*, IDA*
  heuristic       predicted vs true distance for network, PDB, Manhattan; network overestimates
  tier2_tradeoff  Tier 2 solution length vs time per method, quarter and half turns, Kociemba line
  weights         Weighted A* on Tier 1: solve rate, length / optimal, and same-state time vs w
  optimality      neural: share of solved states with an optimal solution, by depth
  learning_curve  training loss, evaluation error and target values vs iteration
  path            heuristic values along the optimal solution of tier1_k14_013
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

from analysis.results_lib import load, method_label, optimal

OUT = "results/figures"
TABLES = "results/tables"
FINAL_ITER = 70000            # the frozen checkpoint, marked on the learning curve

# One style per method, used in every figure (Okabe-Ito colorblind-safe palette).
STYLE = {
    "ida_star_numba pdb":                   dict(label="IDA* + PDB", color="#0072B2", marker="o"),
    "weighted_astar pdb w=1":               dict(label="A* + PDB (w=1)", color="#777777", marker="s"),
    "weighted_astar pdb w=2":               dict(label="WA* + PDB w=2", color="#E69F00", marker="^"),
    "weighted_astar pdb w=5":               dict(label="WA* + PDB w=5", color="#D55E00", marker="v"),
    "weighted_astar pdb w=10":              dict(label="WA* + PDB w=10", color="#8B1A1A", marker="D"),
    "batch_wastar neural w=1.5 batch=1000": dict(label="Neural BWA* w=1.5", color="#CC79A7", marker="P", ls="--"),
    "batch_wastar neural w=2 batch=1000":   dict(label="Neural BWA* w=2", color="#009E73", marker="X", ls="--"),
    "beam neural width=1000":               dict(label="Neural beam 1000", color="#56B4E9", marker="*", ls="--"),
}
MAIN = ["ida_star_numba pdb", "weighted_astar pdb w=1", "weighted_astar pdb w=10",
        "batch_wastar neural w=1.5 batch=1000", "batch_wastar neural w=2 batch=1000", "beam neural width=1000"]
CLASSICAL = ["ida_star_numba pdb", "weighted_astar pdb w=1", "weighted_astar pdb w=2",
             "weighted_astar pdb w=5", "weighted_astar pdb w=10"]
H_STYLE = {"neural": dict(label="Network", color="#009E73", marker="X"),
           "pdb": dict(label="PDB", color="#0072B2", marker="o"),
           "manhattan": dict(label="Manhattan", color="#8C564B", marker="s")}
MIN_N = 10                    # bins with fewer labeled states are not plotted (too noisy)


def letters(axes):
    """Prefix each panel's title with (a), (b), ... and left-align it."""
    for i, ax in enumerate(np.atleast_1d(axes).ravel()):
        title = ax.get_title()
        ax.set_title("")
        ax.set_title(f"({chr(97 + i)}) {title}", loc="left")


plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7,
                     "figure.dpi": 100, "savefig.dpi": 200, "axes.grid": True, "grid.alpha": 0.25,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
FULL, HALF = 7.0, 3.3        # AAAI: two-column and one-column widths in inches


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"saved {OUT}/{name}.png and .pdf")


def need(*paths):
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(", ".join(missing))


# ---------------------------------------------------------------- shared data
def solve_rates():
    """Share solved per method and x position, on the states each tier's neural runs used."""
    t1n, t1bn = load("results/tier1_neural"), load("results/tier1b_neural")
    t1 = load("results/full"); t1 = t1[t1.instance.isin(t1n.instance)]
    t1b = load("results/tier1b"); t1b = t1b[t1b.instance.isin(t1bn.instance)]
    parts = []
    for df, tier in [(pd.concat([t1, t1n]), "1"), (pd.concat([t1b, t1bn]), "1b"), (load("results/tier2"), "2")]:
        df = df.copy(); df["method"] = method_label(df)
        df["x"] = 28 if tier == "2" else df.scramble_depth
        parts.append(df)
    d = pd.concat(parts)
    g = d.assign(ok=d.status == "solved").groupby(["method", "x"]).ok
    return g.mean().unstack() * 100, g.size().unstack(), sorted(d.x.unique())


def plot_tiers(ax, rate, xs, methods, tiers, **kw):
    for m in methods:
        if m not in rate.index:
            continue
        st = STYLE[m]
        for tx in tiers:                      # tiers are different state sets: never joined
            ax.plot(tx, rate.loc[m].reindex(tx), color=st["color"], marker=st["marker"],
                    ls=st.get("ls", "-"), label=st["label"], **kw)


def dedup_legend(ax_or_fig, ax, **kw):
    seen = {}
    for h, l in zip(*ax.get_legend_handles_labels()):
        seen.setdefault(l, h)
    ax_or_fig.legend(seen.values(), seen.keys(), **kw)


# ---------------------------------------------------------------- main figure
def fig_solve_rate():
    rate, n, xs = solve_rates()
    tiers = [[x for x in xs if x <= 14], [x for x in xs if 16 <= x <= 24], [28]]
    fig, ax = plt.subplots(figsize=(FULL, 3.0))
    plot_tiers(ax, rate, xs, MAIN, tiers, ms=5, lw=1.4)
    for lo, hi, name in [(5, 15, "Tier 1 (scrambles)"), (17, 25, "Tier 1b (deeper scrambles)"),
                         (26.5, 29.5, "Tier 2")]:
        ax.axvspan(lo, hi, color="0.5", alpha=0.07, lw=0)
        ax.text((lo + hi) / 2, 104, name, ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(xs, [("random" if x == 28 else str(int(x))) for x in xs])
    ax.set_xlim(4.5, 30)
    ax.set_xlabel("scramble depth k   (Tier 2: uniformly random states)")
    ax.set_ylabel("states solved (%)")
    ax.set_ylim(-3, 112)
    dedup_legend(ax, ax, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    save(fig, "fig_solve_rate")


# ---------------------------------------------------------------- classical crossover (zoom)
def fig_crossover():
    rate, n, xs = solve_rates()
    deep = [x for x in xs if x >= 18]
    fig, ax = plt.subplots(figsize=(HALF, 2.7))
    plot_tiers(ax, rate, xs, CLASSICAL, [[x for x in deep if x <= 24], [28]], ms=4, lw=1.2)
    ax.axvspan(26.5, 29.5, color="0.5", alpha=0.07, lw=0)
    ax.set_xticks(deep, [("random" if x == 28 else str(int(x))) for x in deep])
    ax.set_xlim(17, 29.5)
    ax.set_xlabel("scramble depth k"); ax.set_ylabel("states solved (%)")
    ax.set_title("Classical methods beyond Tier 1")
    dedup_legend(ax, ax, fontsize=6, loc="upper right")
    save(fig, "fig_crossover")


# ---------------------------------------------------------------- Tier 1 nodes
def fig_nodes():
    p = f"{TABLES}/tier1_neural_nodes.csv"; need(p)
    nd = pd.read_csv(p, index_col=0)
    fig, ax = plt.subplots(figsize=(HALF, 2.5))
    rows = [("IDA*", "IDA* + PDB", STYLE["ida_star_numba pdb"]),
            ("PDB A*", "A* + PDB", STYLE["weighted_astar pdb w=1"]),
            ("neural A*", "Neural A* (w=1, batch 1)", STYLE["batch_wastar neural w=2 batch=1000"])]
    for col, label, st in rows:
        ax.plot(nd.index, nd[col], color=st["color"], marker=st["marker"], label=label)
    k = nd.index.max()
    for col in ("IDA*", "PDB A*"):
        ax.annotate(f"{nd.loc[k, col] / nd.loc[k, 'neural A*']:.0f}x", (k, nd.loc[k, col]),
                    xytext=(6, 0), textcoords="offset points", va="center", fontsize=7)
    ax.set_yscale("log"); ax.set_xticks(nd.index)
    ax.set_xlabel("scramble depth k (Tier 1)"); ax.set_ylabel("median nodes expanded")
    ax.set_title("Search effort (ratios: vs neural at k=14)", fontsize=8)
    ax.set_xlim(nd.index.min() - 0.5, k + 1.5)
    ax.legend(loc="upper left")
    save(fig, "fig_nodes")


# ---------------------------------------------------------------- heuristic accuracy
def heuristic_table():
    """Tier 1 rows, plus Tier 1b rows only beyond Tier 1's range and with >= MIN_N states."""
    p1, p1b = f"{TABLES}/heuristic_error_tier1.csv", f"{TABLES}/heuristic_error_tier1b.csv"; need(p1)
    t1 = pd.read_csv(p1).assign(tier="1")
    t1 = t1[t1.true_distance.astype(str) != "all"]
    t1["true_distance"] = t1.true_distance.astype(int)
    if os.path.exists(p1b):
        t1b = pd.read_csv(p1b).assign(tier="1b")
        t1b = t1b[t1b.true_distance.astype(str) != "all"]
        t1b["true_distance"] = t1b.true_distance.astype(int)
        t1b = t1b[(t1b.true_distance > t1.true_distance.max()) & (t1b.n >= MIN_N)]
        t1 = pd.concat([t1, t1b])
    return t1.sort_values("true_distance")


def fig_heuristic():
    d = heuristic_table()
    fig, (a, b) = plt.subplots(1, 2, figsize=(FULL, 2.7))
    top = d.true_distance.max() + 1
    a.plot([0, top], [0, top], color="0.3", ls=":", lw=1, label="perfect (h = true)")
    for h, st in H_STYLE.items():
        g = d[d.heuristic == h]
        a.plot(g.true_distance, g.mean_h, color=st["color"], lw=1.3, label=st["label"])
        for tier, fill in [("1", True), ("1b", False)]:
            gt = g[g.tier == tier]
            a.scatter(gt.true_distance, gt.mean_h, color=st["color"], marker=st["marker"],
                      facecolors=st["color"] if fill else "white", s=22, zorder=3)
    for _, r in d[(d.tier == "1b") & (d.heuristic == "neural")].iterrows():
        a.annotate(f"n={int(r.n)}", (r.true_distance, r.mean_h), xytext=(0, -12),
                   textcoords="offset points", ha="center", fontsize=6, color="0.4")
    a.set_xlabel("true distance (moves)"); a.set_ylabel("mean predicted distance")
    a.scatter([], [], color="0.4", facecolors="white", marker="o", label="open: Tier 1b (IDA*-solved)")
    a.set_title("Prediction vs truth")
    a.legend(loc="upper left")

    g = d[d.heuristic == "neural"]
    st = H_STYLE["neural"]
    for tier, kw in [("1", dict(color=st["color"], alpha=0.85)),
                     ("1b", dict(color="white", edgecolor=st["color"], hatch="///"))]:
        gt = g[g.tier == tier]
        b.bar(gt.true_distance, gt.over1_frac * 100, width=1.2, label=f"Tier {tier}", **kw)
    for _, r in g[(g.tier == "1b") & (g.over1_frac == 0)].iterrows():
        b.text(r.true_distance, 0.5, "0", ha="center", va="bottom", fontsize=6, color=st["color"])
    b.legend()
    b.set_xticks(g.true_distance)
    b.set_xlabel("true distance (moves)"); b.set_ylabel("overestimated by >= 1 move (%)")
    b.set_title("Network overestimates (PDB, Manhattan: never)")
    letters([a, b])
    save(fig, "fig_heuristic")


# ---------------------------------------------------------------- Tier 2 tradeoff
def fig_tier2_tradeoff():
    p = f"{TABLES}/tier2_summary.csv"; need(p, "data/tier2.json")
    s = pd.read_csv(p, index_col=0)
    items = json.load(open("data/tier2.json"))
    koc = {"qtm": np.median([i["kociemba_qtm"] for i in items]),
           "htm": np.median([i["kociemba_htm"] for i in items])}
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.7), sharex=True)
    for ax, metric, name in [(axes[0], "qtm", "quarter turns"), (axes[1], "htm", "half turns")]:
        ax.axhline(koc[metric], color="0.3", ls=":", lw=1, label="Kociemba median (all 100 states)")
        ax.text(0.99, koc[metric], f"Kociemba {koc[metric]:g}", transform=ax.get_yaxis_transform(),
                ha="right", va="bottom", fontsize=6, color="0.3")
        for m, st in STYLE.items():
            if m not in s.index or not s.loc[m, "solved"]:
                continue
            r = s.loc[m]
            ax.scatter(r.median_s, r[f"median_{metric}"], color=st["color"], marker=st["marker"],
                       s=25 + 0.7 * r.solved, label=st["label"], zorder=3, edgecolors="white", lw=0.5)
            ax.annotate(f"{int(r.solved)}/100", (r.median_s, r[f"median_{metric}"]), xytext=(5, 3),
                        textcoords="offset points", fontsize=6)
        ax.set_xscale("log"); ax.set_xlabel("median time per solved state (s, log)")
        ax.set_ylabel(f"median length ({name})")
    axes[0].set_title("Quarter turns (problem metric)")
    axes[1].set_title("Half turns (Kociemba's metric)")
    dedup_legend(fig, axes[0], ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.13))
    fig.text(0.5, -0.17, "Labels: states solved. Medians cover each method's solved states. "
             "Classical times are from parallel runs (about 1.6x slower than serial).",
             ha="center", fontsize=6, color="0.4")
    letters(axes)
    save(fig, "fig_tier2_tradeoff")


# ---------------------------------------------------------------- weights on Tier 1
def fig_weights():
    d = load("results/full")
    d = d[(d.solver == "weighted_astar") & (d.heuristic == "pdb")].copy()
    d["opt"] = d.instance.map(optimal(load("results/full")))
    has_timing = os.path.exists("results/timing/same_states.csv")
    fig, axes = plt.subplots(1, 3 if has_timing else 2, figsize=(FULL, 2.4))
    depths = sorted(d.scramble_depth.unique())
    cmap = plt.get_cmap("viridis")
    col = {k: cmap(0.9 * i / max(1, len(depths) - 1)) for i, k in enumerate(depths)}
    for k in depths:
        g = d[d.scramble_depth == k]
        rate = g.assign(ok=g.status == "solved").groupby("weight").ok.mean() * 100
        ratio = g[g.status == "solved"].assign(r=lambda x: x.length / x.opt).groupby("weight").r.mean()
        axes[0].plot(rate.index, rate, marker="o", ms=3.5, color=col[k], label=f"k={k}")
        axes[1].plot(ratio.index, ratio, marker="o", ms=3.5, color=col[k], label=f"k={k}")
    axes[0].set_ylabel("states solved (%)"); axes[0].set_title("Solve rate (500 per k)")
    axes[1].set_ylabel("mean length / optimal"); axes[1].set_title("Solution quality")
    axes[1].axhline(1, color="0.3", ls=":", lw=1)
    axes[0].legend(fontsize=6, loc="lower left")
    if has_timing:
        t = pd.read_csv("results/timing/same_states.csv")
        for k in depths:
            g = t[(t.scramble_depth == k) & (t.heuristic == "pdb")]
            if len(g):
                axes[2].plot(g.weight, g.median_s, marker="o", ms=3.5, color=col[k],
                             label=f"k={k} ({int(g.common_states.iloc[0])} states)")
        axes[2].set_yscale("log"); axes[2].set_ylabel("median time (s, log)")
        axes[2].set_title("Time, same states (serial)"); axes[2].legend(fontsize=6)
    for ax in axes:
        ax.set_xlabel("weight w"); ax.set_xticks([1, 1.5, 2, 3, 5], ["1", "1.5", "2", "3", "5"])
    letters(axes)
    save(fig, "fig_weights")


# ---------------------------------------------------------------- neural optimality
def fig_optimality():
    parts = []
    for tier in ("tier1", "tier1b"):
        p = f"{TABLES}/{tier}_neural_optimal.csv"
        if os.path.exists(p):
            parts.append(pd.read_csv(p).assign(tier=tier))
    if not parts:
        raise FileNotFoundError(f"{TABLES}/tier1_neural_optimal.csv")
    d = pd.concat(parts)
    dropped = d[d.states < MIN_N].groupby("scramble_depth").states.max()
    d = d[d.states >= MIN_N]
    fig, ax = plt.subplots(figsize=(HALF, 2.6))
    for m in MAIN[3:] + ["batch_wastar neural w=1 batch=1"]:
        st = STYLE.get(m, dict(label="Neural A* w=1 (batch 1)", color="#444444", marker=".", ls=":"))
        g = d[d.method == m].sort_values("scramble_depth")
        for tier, fill in [("tier1", True), ("tier1b", False)]:
            gt = g[g.tier == tier]
            if len(gt):
                ax.plot(gt.scramble_depth, gt.optimal_share * 100, color=st["color"], marker=st["marker"],
                        mfc=st["color"] if fill else "white", ls=st.get("ls", "-"), label=st["label"])
    for k, nn in d[d.tier == "tier1b"].groupby("scramble_depth").states.max().items():
        ax.annotate(f"n={nn}", (k, 44), ha="center", fontsize=6, color="0.4")
    ax.set_ylim(40, 103)
    ax.set_xticks(sorted(d.scramble_depth.unique()))
    ax.set_xlabel("scramble depth k"); ax.set_ylabel("solved optimally (%)")
    ax.set_title("Neural optimality (open: Tier 1b, IDA*-solved)", fontsize=8)
    dedup_legend(ax, ax, fontsize=6, loc="lower left", bbox_to_anchor=(0, 0.08))
    if len(dropped):
        fig.text(0.5, -0.04, "Tier 1b: only labeled (IDA*-solved) states. Not shown, fewer than %d: " % MIN_N
                 + ", ".join(f"k={k} (n={v})" for k, v in dropped.items()), ha="center", fontsize=5.5, color="0.4")
    save(fig, "fig_optimality")


# ---------------------------------------------------------------- learning curve
def fig_learning_curve():
    p = "results/training/log.csv"; need(p)
    log = pd.read_csv(p).drop_duplicates("iter", keep="last").sort_values("iter")   # resumed runs repeat rows
    step = log["iter"].diff().mode().iloc[0]
    jump = log["iter"].diff() > 2 * step
    gaps = pd.DataFrame({"start": log["iter"].shift()[jump], "iter": log["iter"][jump]})
    # A NaN row inside each logging gap, so lines break instead of bridging missing data.
    filler = pd.DataFrame({"iter": gaps["iter"] - step})
    log = pd.concat([log, filler]).sort_values("iter")
    ev = log[log.eval_mae.notna() | log.loss.isna()]
    hours = log.train_seconds.max() / 3600

    fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.4))
    a, b, c = axes
    a.plot(ev["iter"], ev.eval_mae, marker="o", ms=2.5, color="#009E73", label="mean abs. error")
    a.plot(ev["iter"], ev.eval_bias, marker="o", ms=2.5, color="#CC79A7", label="bias")
    a.axhline(0, color="0.3", ls=":", lw=1)
    a.set_ylabel("moves"); a.set_title("Validation error"); a.legend()
    b.plot(log["iter"], log.target_mean, lw=1, color="#0072B2", label="mean target")
    b.plot(log["iter"], log.target_max, lw=1, color="#E69F00", label="max target")
    b.set_ylabel("cost-to-go target"); b.set_title("Bootstrapped targets"); b.legend()
    c.plot(log["iter"], log.loss, lw=0.8, color="0.35")
    c.set_yscale("log"); c.set_ylabel("training loss (MSE, log)")
    c.set_title("Loss")
    c.text(0.97, 0.05, "rises as targets grow;\ndrops at target-network syncs", transform=c.transAxes,
           ha="right", va="bottom", fontsize=6, color="0.4")
    for ax in axes:
        ax.set_xlabel("iteration")
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:g}k"))
        if log["iter"].max() >= FINAL_ITER:
            ax.axvline(FINAL_ITER, color="0.3", ls="--", lw=0.8)
        for _, g in gaps.iterrows():
            ax.axvspan(g.start, g["iter"], color="0.5", alpha=0.12, lw=0)
    a.text(FINAL_ITER, a.get_ylim()[1], " final model", fontsize=6, va="top", color="0.3")
    fig.text(0.5, -0.03, f"{hours:.1f} h of training on one GPU. Shaded: iterations missing from the log "
             "(training continued from the saved checkpoint).", ha="center", fontsize=6, color="0.4")
    letters(axes)
    save(fig, "fig_learning_curve")


# ---------------------------------------------------------------- one-state diagnostic
def fig_path():
    p = f"{TABLES}/path_tier1_k14_013.csv"; need(p)
    t = pd.read_csv(p)
    fig, ax = plt.subplots(figsize=(HALF, 2.5))
    ax.plot(t.step, t["true"], color="0.3", ls=":", marker=".", label="true remaining")
    ax.plot(t.step, t.network, color=H_STYLE["neural"]["color"], marker="X", ms=4, label="network")
    ax.plot(t.step, t.pdb, color=H_STYLE["pdb"]["color"], marker="o", ms=3, label="PDB")
    over = t[t.over == "OVER"]
    if len(over):
        ax.fill_between(t.step, t["true"], t.network, where=t.network > t["true"] + 0.5,
                        color="#D55E00", alpha=0.18, lw=0, label="network overestimates")
        worst = t.loc[t.network_error.idxmax()]
        ax.annotate(f"+{worst.network_error:.1f}", (worst.step, worst.network), xytext=(6, 2),
                    textcoords="offset points", fontsize=7, color="#D55E00")
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set_xlabel("step along the optimal solution"); ax.set_ylabel("distance to solved")
    ax.set_title("tier1_k14_013: values along the optimal path", fontsize=8)
    ax.legend(fontsize=6)
    save(fig, "fig_path")


FIGURES = {"solve_rate": fig_solve_rate, "crossover": fig_crossover, "nodes": fig_nodes, "heuristic": fig_heuristic,
           "tier2_tradeoff": fig_tier2_tradeoff, "weights": fig_weights, "optimality": fig_optimality,
           "learning_curve": fig_learning_curve, "path": fig_path}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", choices=list(FIGURES))
    args = ap.parse_args()
    made, skipped = 0, []
    for name in args.only or FIGURES:
        try:
            FIGURES[name]()
            made += 1
        except (FileNotFoundError, SystemExit) as e:
            skipped.append(f"{name}: missing {e}")
    print(f"\n{made} figure(s) in {OUT}/")
    for s in skipped:
        print("skipped", s)


if __name__ == "__main__":
    main()
