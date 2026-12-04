import glob
import os
import pandas as pd

KEY = ["solver", "heuristic", "weight", "instance"]

# Where each tier's results live, used when a script is not given --folders.
DEFAULT_FOLDERS = {
    "tier1": ["results/full"],
    "tier1b": ["results/tier1b"],          # built by scripts/consolidate_tier1b.py
}


def load(folders="results/full", dedupe=True):
    """Load result CSVs from one folder or a list of folders.

    With dedupe, a (solver, heuristic, weight, instance) row that appears in
    several runs or folders is kept once, from the latest run_id.
    """
    if isinstance(folders, str):
        folders = [folders]
    files = [f for d in folders for f in sorted(glob.glob(f"{d}/*.csv"))]
    empty = [f for f in files if os.path.getsize(f) == 0]   # job still on its first state, or crashed
    for f in empty:
        print(f"warning: skipping empty file {f}")
    files = [f for f in files if f not in empty]
    if not files:
        raise SystemExit(f"no result CSVs with data in {folders}")
    df = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
    df.loc[df.solver != "weighted_astar", "weight"] = float("nan")   # fixes old IDA* rows
    if dedupe:
        df = df.sort_values("run_id").drop_duplicates(KEY, keep="last")
    return df


def optimal(df):
    """True optimal length for each instance, from verified IDA* + PDB solutions."""
    ida = df[df.solver.str.contains("ida") & (df.heuristic == "pdb")
             & (df.status == "solved") & df.verified.astype(bool)]
    return ida.set_index("instance")["length"].rename("opt")
