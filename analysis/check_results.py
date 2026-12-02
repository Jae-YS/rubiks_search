import glob
import json

from cube.cube import from_facelets
from solvers.heuristics import manhattan
from solvers.pdb import PatternDatabaseHeuristic
from analysis.results_lib import KEY, load, optimal

raw = load(dedupe=False)
print("duplicate rows:", raw.duplicated(KEY).sum())
df = load()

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
viol, n = {"manhattan": 0, "pdb": 0}, 0
for path in glob.glob("data/tier1_k*.json"):
    for it in json.load(open(path)):
        if it["id"] in opt.index:
            s, o = from_facelets(it["facelets"]), opt[it["id"]]
            viol["manhattan"] += int(manhattan(s) > o)
            viol["pdb"] += int(pdb(s) > o)
            n += 1
print(f"heuristic above optimal, over {n} labeled states:", viol)