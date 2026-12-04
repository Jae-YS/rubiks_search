"""Build one clean Tier 1b results folder from the scattered runs.

    python3 -m scripts.consolidate_tier1b            # writes results/tier1b/

Tier 1b was run in pieces (a 20-state pilot, a 100-state run at k = 18/20, a 200-state
run at k = 22/24, and restarts after the PDB rebuild). This copies, for every
configuration in GRID, the first N states from the first source folder that has at
least N of them, into results/tier1b/<config>.csv. Every configuration then covers
exactly the same states. Nothing is deleted or modified in the source folders.

It writes results/tier1b/SOURCES.txt (which file each CSV came from) and prints the
run_benchmark command for every configuration that no source has enough states for.
"""
import os

import pandas as pd

N = 100
DEPTHS = [18, 20, 22, 24]
WEIGHTS = [1, 2, 5, 10]                      # Weighted A* weights in the main grid
SOURCES = ["results/tier1b_full",            # searched in this order
           "results/tier1b_k22k24_stopped",
           "results/archive/tier1b_k22k24_stopped"]
OUT = "results/tier1b"


def configs():
    for k in DEPTHS:
        yield f"ida_pdb_k{k}", k, ["--solver", "ida_numba"]
        for w in WEIGHTS:
            yield f"wastar_pdb_w{w}_k{k}", k, ["--solver", "wastar", "--weight", str(w)]


def first_n(path):
    """Rows for instances 0..N-1, or None if the file doesn't have all of them."""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return None
    d = pd.read_csv(path)
    idx = d.instance.str.rsplit("_", n=1).str[1].astype(int)
    d = d[idx < N]
    return d if d.instance.nunique() == N and len(d) == N else None


def main():
    os.makedirs(OUT, exist_ok=True)
    sources, missing = [], []
    for name, k, args in configs():
        for folder in SOURCES:
            d = first_n(f"{folder}/{name}.csv")
            if d is not None:
                d.to_csv(f"{OUT}/{name}.csv", index=False)
                sources.append(f"{name}.csv  <-  {folder}/{name}.csv (first {N} states)")
                break
        else:
            missing.append((name, k, args))

    with open(f"{OUT}/SOURCES.txt", "w") as fh:
        fh.write(f"Tier 1b, first {N} states per depth, built by scripts/consolidate_tier1b.py\n\n")
        fh.write("\n".join(sources) + "\n")
    print(f"copied {len(sources)} configurations into {OUT}/ (see {OUT}/SOURCES.txt)")

    if not missing:
        print("nothing missing: the grid is complete")
        return
    print(f"\nmissing {len(missing)} (about 2 h each for Weighted A*; run at most 2 at once):")
    for name, k, args in missing:
        print(f"  python3 -m scripts.run_benchmark {' '.join(args)} --heuristic pdb "
              f"--testset data/tier1b_k{k}.json --limit {N} --time-limit 300 "
              f"--out {OUT}/{name}.csv > {OUT}/{name}.log 2>&1")


if __name__ == "__main__":
    main()
