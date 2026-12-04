import glob
import os

import pandas as pd

KEY = ["solver", "heuristic", "weight", "instance"]
KEY_EXTRA = ["checkpoint", "batch_size", "beam_width"]   # neural runs only


def key_cols(df):
    """Columns that identify one result: KEY, plus the neural settings when present."""
    return KEY + [c for c in KEY_EXTRA if c in df.columns]


# Where each tier's results live, used when a script is not given --folders.
DEFAULT_FOLDERS = {
    "tier1": ["results/full"],
    "tier1b": ["results/tier1b"],          # built by scripts/consolidate_tier1b.py
}


def load(folders="results/full", dedupe=True):
    """Load result CSVs from one folder or a list of folders.

    Empty CSVs (a job still on its first state, or crashed) are skipped with a warning.
    With dedupe, a row with the same key_cols (solver, heuristic, weight, instance, and
    for neural runs checkpoint, batch_size, beam_width) is kept once, from the latest run_id.
    """
    if isinstance(folders, str):
        folders = [folders]
    files = [f for d in folders for f in sorted(glob.glob(f"{d}/*.csv"))]
    empty = [f for f in files if os.path.getsize(f) == 0]
    for f in empty:
        print(f"warning: skipping empty file {f}")
    files = [f for f in files if f not in empty]
    if not files:
        raise SystemExit(f"no result CSVs with data in {folders}")
    df = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
    # The weight only means something for (classical or neural) Weighted A*; blank it elsewhere.
    weighted = (df.solver == "weighted_astar") | df.solver.astype(str).str.startswith("batch_wastar")
    df.loc[~weighted, "weight"] = float("nan")
    if dedupe:
        df = df.sort_values("run_id").drop_duplicates(key_cols(df), keep="last")
    return df


def optimal(df):
    """True optimal length for each instance, from verified IDA* + PDB solutions."""
    ida = df[df.solver.str.contains("ida") & (df.heuristic == "pdb")
             & (df.status == "solved") & df.verified.astype(bool)]
    return ida.set_index("instance")["length"].rename("opt")