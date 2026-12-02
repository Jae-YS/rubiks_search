import glob
import json
import shutil

from analysis.results_lib import load, optimal

opt = optimal(load())
for path in sorted(glob.glob("data/tier1_k*.json")):
    shutil.copy(path, path + ".bak")
    items = json.load(open(path))
    n = 0
    for it in items:
        if it["id"] in opt.index:
            it["optimal_length"] = int(opt[it["id"]])
            n += 1
    json.dump(items, open(path, "w"), indent=1)
    print(f"{path}: labeled {n}/{len(items)}")