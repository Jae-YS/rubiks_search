"""Quick check: does the learned heuristic solve Tier 1 states, and how close
to optimal? Runs Batch Weighted A* (and optionally beam search) with a
checkpoint on a few labeled Tier 1 states. Standalone: no run_benchmark changes.

    python3 -m learned.quick_search_test --checkpoint checkpoints/cube3/iter_70000.pt
    python3 -m learned.quick_search_test --checkpoint ... --depths 10 14 --n 20 --weights 1 2 --beam-width 1000
    python3 -m learned.quick_search_test --checkpoint ... --testset data/dev_random.json --n 30

--testset runs on any test-set JSON. States without optimal_length (Tier 2, the
dev set) are fine: the optimality columns are just left blank for them.

Prints one line per state and a summary; saves results/neural_quicktest.csv.
This is a sanity check, not the final benchmark.
"""
import argparse
import csv
import json
import os

import numpy as np

from cube.cube import from_facelets
from .heuristic import NeuralHeuristic
from .search import BatchWeightedAStar, BeamSearch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--depths", type=int, nargs="+", default=[10, 14])
    ap.add_argument("--testset", help="run on this JSON file instead of the Tier 1 depths")
    ap.add_argument("--n", type=int, default=20, help="states per depth")
    ap.add_argument("--weights", type=float, nargs="+", default=[1.0])
    ap.add_argument("--batch-size", type=int, default=1000)
    ap.add_argument("--beam-width", type=int, default=0, help="> 0 also runs beam search")
    ap.add_argument("--time-limit", type=float, default=120)
    ap.add_argument("--max-stored", type=int, default=5_000_000)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="results/neural_quicktest.csv")
    args = ap.parse_args()

    nh = NeuralHeuristic(args.checkpoint, device=args.device)
    configs = [(f"bwas w={w:g}", lambda w=w: BatchWeightedAStar(
        nh, weight=w, batch_size=args.batch_size, max_stored=args.max_stored,
        time_limit=args.time_limit)) for w in args.weights]
    if args.beam_width > 0:
        configs.append((f"beam {args.beam_width}", lambda: BeamSearch(
            nh, width=args.beam_width, time_limit=args.time_limit)))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    rows = []
    if args.testset:
        label = os.path.splitext(os.path.basename(args.testset))[0]
        sets = [(label, json.load(open(args.testset))[: args.n])]
    else:
        sets = [(k, [it for it in json.load(open(f"data/tier1_k{k}.json"))
                     if it.get("optimal_length") is not None][: args.n]) for k in args.depths]
    for k, items in sets:
        for name, make in configs:
            for it in items:
                calls0, secs0 = nh.calls, nh.seconds
                r = make().solve(from_facelets(it["facelets"]))
                opt = it.get("optimal_length")
                row = {"config": name, "k": k, "instance": it["id"], "status": r.status,
                       "length": r.length, "optimal": opt,
                       "nodes_expanded": r.nodes_expanded, "time_s": round(r.time_s, 2),
                       "nn_states": nh.calls - calls0, "nn_seconds": round(nh.seconds - secs0, 2)}
                rows.append(row)
                gap = f"{r.length / opt:.2f}x" if r.solved and opt else "-"
                print(f"{name:12s} {str(k):<6} {it['id']}: {r.status:12s} len={r.length} "
                      f"opt={opt if opt is not None else '-'} ({gap})  nodes={r.nodes_expanded:,} "
                      f"t={r.time_s:.1f}s (nn {row['nn_seconds']}s)", flush=True)

    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print("\nsummary")
    for name, _ in configs:
        for k, _items in sets:
            sub = [r for r in rows if r["config"] == name and r["k"] == k]
            ok = [r for r in sub if r["status"] == "solved"]
            line = f"  {name:12s} {str(k):<6} solved {len(ok)}/{len(sub)}"
            if ok:
                line += (f"  median length {np.median([r['length'] for r in ok]):.0f}"
                         f"  median nodes {int(np.median([r['nodes_expanded'] for r in ok])):,}"
                         f"  median time {np.median([r['time_s'] for r in ok]):.1f}s")
                lab = [r for r in ok if r["optimal"]]
                if lab:
                    gaps = [r["length"] / r["optimal"] for r in lab]
                    line += (f"  optimal {sum(g == 1 for g in gaps)}/{len(lab)}"
                             f"  mean length/optimal {np.mean(gaps):.3f}")
            fails = {}
            for r in sub:
                if r["status"] != "solved":
                    fails[r["status"]] = fails.get(r["status"], 0) + 1
            if fails:
                line += "  failed: " + ", ".join(f"{v} {s}" for s, v in fails.items())
            print(line)
    print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()