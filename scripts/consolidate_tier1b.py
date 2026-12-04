"""Build (or check) the clean Tier 1b folder, results/tier1b/, from the archived runs.

    python3 -m scripts.consolidate_tier1b            # rebuild results/tier1b/ and SOURCES.txt
    python3 -m scripts.consolidate_tier1b --check    # only verify the folder matches; writes nothing

Tier 1b was run in pieces: a 20-state pilot, a 100-state run at k = 18/20, a 200-state run
at k = 22/24, and restarts after a PDB rebuild. Those runs are in results/archive/. For each
configuration in the grid, this copies the first N states from the first archived run that
has all of them, so every configuration in results/tier1b/ covers exactly the same states.

Three configurations were missing from every archived run and were run directly into
results/tier1b/ afterwards (run_benchmark --limit 100). They are kept as they are and listed
in SOURCES.txt as direct runs.
"""
import argparse
import io
import os

import pandas as pd

N = 100
DEPTHS = [18, 20, 22, 24]
WEIGHTS = [1, 2, 5, 10]                               # Weighted A* weights in the grid
ARCHIVE = ["results/archive/tier1b_full",             # searched in this order
           "results/archive/tier1b_k22k24_stopped"]
OUT = "results/tier1b"


def configs():
    for k in DEPTHS:
        yield f"ida_pdb_k{k}"
        for w in WEIGHTS:
            yield f"wastar_pdb_w{w}_k{k}"


def first_n(path):
    """Rows for instances 0..N-1, or None if the file doesn't have all of them exactly once."""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return None
    d = pd.read_csv(path)
    idx = d.instance.str.rsplit("_", n=1).str[1].astype(int)
    d = d[idx < N]
    return d if d.instance.nunique() == N and len(d) == N else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="verify results/tier1b/ only; write nothing")
    args = ap.parse_args()

    lines, missing, differ = [], [], []
    for name in configs():
        out = f"{OUT}/{name}.csv"
        src = next((f for f in ARCHIVE if first_n(f"{f}/{name}.csv") is not None), None)
        if src is not None:
            buf = io.StringIO()
            first_n(f"{src}/{name}.csv").to_csv(buf, index=False)
            if args.check:
                if not os.path.exists(out) or open(out).read() != buf.getvalue():
                    differ.append(name)
            else:
                os.makedirs(OUT, exist_ok=True)
                open(out, "w").write(buf.getvalue())
            lines.append(f"{name}.csv  <-  {src}/{name}.csv (first {N} states)")
        elif first_n(out) is not None:
            run = pd.read_csv(out).run_id.iloc[0]
            lines.append(f"{name}.csv  <-  direct run into {OUT}/ (run_benchmark --limit {N}, run_id {run})")
        else:
            missing.append(name)

    sources = (f"Tier 1b: first {N} states per depth, every configuration on the same states.\n"
               f"Built by: python3 -m scripts.consolidate_tier1b\n\n" + "\n".join(lines) + "\n")
    if args.check:
        same = os.path.exists(f"{OUT}/SOURCES.txt") and open(f"{OUT}/SOURCES.txt").read() == sources
        print(f"{len(lines) - len(differ)} of {len(lines)} configurations match their source"
              + ("" if same else "; SOURCES.txt is out of date (run without --check to rewrite it)"))
        for name in differ:
            print(f"  DIFFERS from archive: {name}.csv")
    else:
        open(f"{OUT}/SOURCES.txt", "w").write(sources)
        print(f"wrote {len(lines)} configurations and {OUT}/SOURCES.txt")
    for name in missing:
        print(f"  MISSING (in no archived run and not in {OUT}/): {name}")


if __name__ == "__main__":
    main()
