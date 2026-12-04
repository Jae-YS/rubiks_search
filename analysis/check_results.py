"""Sanity checks on benchmark results. Every count should be 0.

    python3 -m analysis.check_results                    # Tier 1 (results/full)
    python3 -m analysis.check_results --tier tier1b      # results/tier1b
    python3 -m analysis.check_results --tier tier2 --folders results/tier2
"""
import argparse
import glob
import json

from cube.cube import from_facelets
from solvers.heuristics import manhattan
from solvers.pdb import PatternDatabaseHeuristic
from analysis.results_lib import DEFAULT_FOLDERS, key_cols, load, optimal


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="tier1")
    ap.add_argument("--folders", nargs="+", help="result folders (default depends on --tier)")
    args = ap.parse_args()
    folders = args.folders or DEFAULT_FOLDERS.get(args.tier)
    if not folders:
        raise SystemExit(f"no default result folders for {args.tier}; pass --folders")
    print(f"tier {args.tier}, folders {folders}\n")

    # Duplicates are checked per folder: pilot and full runs share their first states on purpose.
    dups = 0
    for f in folders:
        if glob.glob(f"{f}/*.csv"):
            d = load(f, dedupe=False)
            dups += d.duplicated(key_cols(d)).sum()
    print("duplicate rows within a folder:", dups)
    df = load(folders)

    print("solved but not verified:",
          ((df.status == "solved") & ~df.verified.astype(bool)).sum())

    opt = optimal(df)
    ws = df[df.solver == "weighted_astar"].join(opt, on="instance")
    ok = ws[ws.status == "solved"].dropna(subset=["opt"])
    w1 = ok[ok.weight == 1]
    print("w=1 not optimal:", (w1.length != w1.opt).sum())
    print("bound violations:", (ok.length > ok.weight * ok.opt + 1e-9).sum())

    ida_m = df[df.solver.str.contains("ida") & (df.heuristic == "manhattan")
               & (df.status == "solved")].set_index("instance")["length"]
    both = ida_m.index.intersection(opt.index)
    print("IDA* Manhattan vs PDB length mismatches:", (ida_m[both] != opt[both]).sum())

    pdb = PatternDatabaseHeuristic("pdb")
    viol, n, parity, label_diff = {"manhattan": 0, "pdb": 0}, 0, 0, 0
    for path in glob.glob(f"data/{args.tier}_k*.json"):
        for it in json.load(open(path)):
            if it["id"] in opt.index:
                s, o = from_facelets(it["facelets"]), opt[it["id"]]
                viol["manhattan"] += int(manhattan(s) > o)
                viol["pdb"] += int(pdb(s) > o)
                parity += int((o - it["scramble_depth"]) % 2 != 0)
                label = it.get("optimal_length")
                label_diff += int(label is not None and label != o)
                n += 1
    print(f"heuristic above optimal, over {n} solved states:", viol)
    print("parity violations (optimal and k differ in even/odd):", parity)
    print("JSON labels that disagree with results:", label_diff)


if __name__ == "__main__":
    main()
