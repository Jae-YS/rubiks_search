import json
import sys
from array import array

import numpy as np
import pandas as pd

from cube.cube import from_facelets
from solvers.pdb import PatternDatabaseHeuristic
from solvers.weighted_astar import WeightedAStarSolver
from analysis.results_lib import load      # created in step 2.1

folder = sys.argv[1] if len(sys.argv) > 1 else "results/full"
df = load(folder)
ws = df[(df.solver == "weighted_astar") & (df.heuristic == "pdb")]
st = ws.pivot_table(index="instance", columns="weight", values="status", aggfunc="first")
cands = st[(st[1.0] == "solved") & (st[5.0] == "memory_limit")].index
if len(cands) == 0:
    sys.exit("no state solved at w=1 but memory-limited at w=5")
inst = cands[0]
k = int(inst.split("_k")[1].split("_")[0])
item = next(x for x in json.load(open(f"data/tier1_k{k}.json")) if x["id"] == inst)
state = from_facelets(item["facelets"])
print(f"state {inst} (k={k})\n")

pdb = PatternDatabaseHeuristic("pdb")
curves = {}
for w in (1.0, 5.0):
    log = array("b")
    def h(s, log=log):
        v = pdb(s)
        log.append(int(v))
        return v
    r = WeightedAStarSolver(h, weight=w, max_stored=2_000_000).solve(state)
    a = np.frombuffer(log, dtype=np.int8)
    best = np.minimum.accumulate(a)
    curves[w] = best
    marks = np.linspace(0, len(a) - 1, 11).astype(int)
    print(f"w={w}: {r.status}, length={r.length}, expanded={r.nodes_expanded}, generated={len(a)}")
    print(f"  lowest h so far at 0%,10%,...,100%: {best[marks].tolist()}")
    print(f"  how many generated states had each h value (h=0,1,2,...): {np.bincount(a).tolist()}\n")

try:
    import matplotlib.pyplot as plt
    for w, best in curves.items():
        plt.plot(best, label=f"w = {w:g}")
    plt.xscale("log")
    plt.xlabel("states generated")
    plt.ylabel("lowest PDB value seen so far")
    plt.legend()
    plt.title(f"Weighted A* progress on {inst}")
    plt.savefig(f"results/diagnose_{inst}.png", dpi=150, bbox_inches="tight")
    print(f"plot saved to results/diagnose_{inst}.png")
except ImportError:
    print("(pip install matplotlib for the plot)")