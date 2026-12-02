import glob
import pandas as pd

KEY = ["solver", "heuristic", "weight", "instance"]


def load(folder="results/full", dedupe=True):
    df = pd.concat((pd.read_csv(f) for f in glob.glob(f"{folder}/*.csv")), ignore_index=True)
    df.loc[df.solver != "weighted_astar", "weight"] = float("nan")   # fixes old IDA* rows
    if dedupe:
        df = df.sort_values("run_id").drop_duplicates(KEY, keep="last")
    return df


def optimal(df):
    """True optimal length for each instance, from verified IDA* + PDB solutions."""
    ida = df[df.solver.str.contains("ida") & (df.heuristic == "pdb")
             & (df.status == "solved") & df.verified.astype(bool)]
    return ida.set_index("instance")["length"].rename("opt")