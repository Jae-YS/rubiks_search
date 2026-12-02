"""Generate the shared, seeded evaluation sets.

    python -m scripts.make_testsets            # Tier 1 (k=6..14) + Tier 2
    python -m scripts.make_testsets --depths 18 20 22 24 --n 200 --tag tier1b

Neural training states must come from a DIFFERENT seed (see README).
"""
import argparse
import json
import os
import random

from cube.cube import format_moves, to_facelets
from cube.scramble import random_state, random_walk

EVAL_SEED = 20261129


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--depths", type=int, nargs="+", default=[6, 8, 10, 12, 14])
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--n-random", type=int, default=100)
    ap.add_argument("--seed", type=int, default=EVAL_SEED)
    ap.add_argument("--tag", default="tier1")
    ap.add_argument("--out", default="data")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    for k in args.depths:
        rng = random.Random(f"{args.seed}-{args.tag}-{k}")   # one stream per depth
        items = []
        for i in range(args.n):
            moves, s = random_walk(k, rng)
            items.append({"id": f"{args.tag}_k{k}_{i:03d}", "scramble_depth": k,
                          "scramble": format_moves(moves), "facelets": to_facelets(s),
                          "optimal_length": None})   # filled in by labeling runs
        path = os.path.join(args.out, f"{args.tag}_k{k}.json")
        json.dump(items, open(path, "w"), indent=1)
        print(f"wrote {path} ({len(items)} states)")

    if args.tag == "tier1":
        rng = random.Random(f"{args.seed}-tier2")
        items = [{"id": f"tier2_{i:03d}", "facelets": to_facelets(random_state(rng)),
                  "kociemba_qtm": None} for i in range(args.n_random)]
        path = os.path.join(args.out, "tier2.json")
        json.dump(items, open(path, "w"), indent=1)
        print(f"wrote {path} ({len(items)} states)")


if __name__ == "__main__":
    main()
