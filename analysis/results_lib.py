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


def method_label(df):
    """One readable name per configuration, used by every summary table and figure, e.g.
    'ida_star_numba pdb', 'weighted_astar pdb w=2', 'batch_wastar neural w=2 batch=1000',
    'beam neural width=1000'."""
    def part(col, fmt):
        if col not in df.columns:
            return pd.Series("", index=df.index)
        return df[col].map(lambda v: "" if pd.isna(v) or v == "" else fmt.format(float(v)))
    return (df.solver + " " + df.heuristic + part("weight", " w={:g}")
            + part("batch_size", " batch={:g}") + part("beam_width", " width={:g}"))


_AXIS = {"U": 0, "D": 0, "L": 1, "R": 1, "F": 2, "B": 2}
_TURNS = {"": 1, "'": 3, "2": 2}


def metric_lengths(solution):
    """(quarter-turn length, half-turn length) of a move string such as "R U2 L' R".

    Consecutive moves on the same axis commute (R L R = R2 L), so each such run is
    reduced to its net turn per face before counting: a net quarter turn is 1 move in
    both metrics, a net half turn is 2 quarter turns or 1 half turn.
    """
    if not isinstance(solution, str) or not solution.strip():
        return 0, 0
    qtm = htm = 0
    run, axis = {}, None
    def flush():
        nonlocal qtm, htm
        for net in run.values():
            net %= 4
            if net:
                qtm += 2 if net == 2 else 1
                htm += 1
    for tok in solution.split():
        face, turns = tok[0], _TURNS[tok[1:]]
        if _AXIS[face] != axis:
            flush(); run, axis = {}, _AXIS[face]
        run[face] = run.get(face, 0) + turns
    flush()
    return qtm, htm
