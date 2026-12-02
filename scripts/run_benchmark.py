"""Run one solver configuration over a test set and append rows to a CSV.

    python -m scripts.run_benchmark --solver ida --heuristic misplaced \
        --testset data/tier1_k6.json --limit 20 --time-limit 60
    python -m scripts.run_benchmark --solver wastar --weight 2 --testset data/tier1_k8.json
"""
import argparse
import csv
import json
import os
import platform
import time

from cube.cube import format_moves, from_facelets
from solvers.bfs import BFSSolver
from solvers.heuristics import HEURISTICS
from solvers.ida_star import IDAStarSolver
from solvers.weighted_astar import WeightedAStarSolver

FIELDS = ["run_id", "solver", "heuristic", "weight", "instance", "scramble_depth",
          "status", "verified", "length", "optimal_length", "nodes_expanded",
          "time_s", "peak_mem_bytes", "solution"]


def build(args):
    kw = dict(time_limit=args.time_limit, node_limit=args.node_limit,
              track_memory=args.track_memory)
    if args.heuristic == "pdb":
        from solvers.pdb import PatternDatabaseHeuristic
        h = PatternDatabaseHeuristic("pdb")
    else:
        h = HEURISTICS[args.heuristic]
    if args.solver == "ida":
        return IDAStarSolver(h, **kw)
    if args.solver == "wastar":
        return WeightedAStarSolver(h, weight=args.weight, **kw)
    if args.solver == "bfs":
        return BFSSolver(max_depth=args.bfs_depth, **kw)
    raise ValueError(args.solver)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--solver", choices=["ida", "wastar", "bfs"], required=True)
    ap.add_argument("--heuristic", choices=sorted(HEURISTICS) + ["pdb"], default="misplaced")
    ap.add_argument("--weight", type=float, default=1.0)
    ap.add_argument("--testset", required=True)
    ap.add_argument("--limit", type=int, default=None, help="only first N instances")
    ap.add_argument("--time-limit", type=float, default=60.0)
    ap.add_argument("--node-limit", type=int, default=None)
    ap.add_argument("--bfs-depth", type=int, default=6)
    ap.add_argument("--track-memory", action="store_true")
    ap.add_argument("--out", default="results/results.csv")
    args = ap.parse_args()

    items = json.load(open(args.testset))[: args.limit]
    solver = build(args)
    run_id = time.strftime("%Y%m%d-%H%M%S")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    new = not os.path.exists(args.out)
    with open(args.out, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for it in items:
            r = solver.solve(from_facelets(it["facelets"]))
            w.writerow({"run_id": run_id, "solver": solver.name,
                        "heuristic": args.heuristic,
                        "weight": args.weight if args.solver == "wastar" else "",
                        "instance": it["id"], "scramble_depth": it.get("scramble_depth"),
                        "status": r.status, "verified": r.verified, "length": r.length,
                        "optimal_length": it.get("optimal_length"),
                        "nodes_expanded": r.nodes_expanded, "time_s": f"{r.time_s:.4f}",
                        "peak_mem_bytes": r.peak_mem_bytes,
                        "solution": format_moves(r.moves) if r.solved else ""})
            print(f"{it['id']}: {r.status:12s} len={r.length} "
                  f"nodes={r.nodes_expanded} t={r.time_s:.2f}s")
    print(f"appended to {args.out}  (python {platform.python_version()})")


if __name__ == "__main__":
    main()
