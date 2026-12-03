"""Write optimal_length into data/<tier>_k*.json from verified IDA*+PDB solutions.

    python3 -m analysis.label_tier1                          # Tier 1, from results/full
    python3 -m analysis.label_tier1 --tier tier1b            # from results/tier1b_pilot + tier1b_full
    python3 -m analysis.label_tier1 --tier tier1b --folders results/tier1b_full

Unsolved states keep optimal_length = null. The first run makes a *.json.bak copy
of each file; later runs leave that backup alone, so it stays the original.
If a state already has a label that disagrees with the results, the script stops.
"""
import argparse
import glob
import json
import os
import shutil

from analysis.results_lib import DEFAULT_FOLDERS, load, optimal


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="tier1")
    ap.add_argument("--folders", nargs="+", help="result folders (default depends on --tier)")
    args = ap.parse_args()
    folders = args.folders or DEFAULT_FOLDERS.get(args.tier)
    if not folders:
        raise SystemExit(f"no default result folders for {args.tier}; pass --folders")

    opt = optimal(load(folders))
    paths = sorted(glob.glob(f"data/{args.tier}_k*.json"))
    if not paths:
        raise SystemExit(f"no files match data/{args.tier}_k*.json")

    for path in paths:
        items = json.load(open(path))
        conflicts = [(it["id"], it["optimal_length"], int(opt[it["id"]])) for it in items
                     if it["id"] in opt.index and it.get("optimal_length") is not None
                     and it["optimal_length"] != int(opt[it["id"]])]
        if conflicts:
            raise SystemExit(f"{path}: existing labels disagree with results "
                             f"(id, old, new): {conflicts[:5]}")

        if not os.path.exists(path + ".bak"):
            shutil.copy(path, path + ".bak")
        for it in items:
            if it["id"] in opt.index:
                it["optimal_length"] = int(opt[it["id"]])
        json.dump(items, open(path, "w"), indent=1)
        n = sum(it.get("optimal_length") is not None for it in items)
        print(f"{path}: {n}/{len(items)} labeled")


if __name__ == "__main__":
    main()
