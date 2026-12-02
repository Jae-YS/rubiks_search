"""Run one solver configuration over a test set and append rows to a CSV.

    python -m scripts.run_benchmark --solver ida --heuristic misplaced \
        --testset data/tier1_k6.json --limit 20 --time-limit 60
    python -m scripts.run_benchmark --solver ida_numba --heuristic pdb \
        --testset data/tier1_k14.json --limit 20
    python -m scripts.run_benchmark --solver wastar --weight 2 --testset data/tier1_k8.json
"""
import argparse
import csv
import json
import os
import platform
import random
import time

from cube.cube import format_moves, from_facelets
from cube.scramble import random_walk
from solvers.bfs import BFSSolver
from solvers.heuristics import HEURISTICS
from solvers.ida_star import IDAStarSolver
from solvers.weighted_astar import WeightedAStarSolver

FIELDS = ["run_id", "solver", "heuristic", "weight", "instance", "scramble_depth",
          "status", "verified", "length", "optimal_length", "nodes_expanded",
          "time_s", "peak_mem_bytes", "solution"]

NUMBA_HEURISTICS = {"pdb", "manhattan", "pdb+manhattan", "zero"}


def build(args):
    kw = dict(time_limit=args.time_limit, node_limit=args.node_limit,
              track_memory=args.track_memory)

    if args.solver == "ida_numba":
        if args.heuristic not in NUMBA_HEURISTICS:
            raise SystemExit(f"ida_numba supports {sorted(NUMBA_HEURISTICS)}, "
                             f"not '{args.heuristic}'")
        from solvers.ida_star_numba import NumbaIDAStarSolver
        return NumbaIDAStarSolver(args.heuristic, **kw)

    if args.heuristic == "pdb+manhattan":
        raise SystemExit("pdb+manhattan is only available with --solver ida_numba")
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


def warm_up(solver):
    """Solve one easy state so one-time costs (Numba compilation, loading
    tables) aren't counted in the first instance's time."""
    _, s = random_walk(4, random.Random(0))
    solver.solve(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--solver", choices=["ida", "ida_numba", "wastar", "bfs"], required=True)
    ap.add_argument("--heuristic", choices=sorted(HEURISTICS) + ["pdb", "pdb+manhattan"],
                    default="misplaced")
    ap.add_argument("--weight", type=float, default=1.0)
    ap.add_argument("--testset", required=True)
    ap.add_argument("--limit", type=int, default=None, help="only first N instances")
    ap.add_argument("--time-limit", type=float, default=60.0)
    ap.add_argument("--node-limit", type=int, default=None)
    ap.add_argument("--bfs-depth", type=int, default=6)
    ap.add_argument("--track-memory", action="store_true")
    ap.add_argument("--out", default="results/results.csv")
    args = ap.parse_args()

    with open(args.testset) as fh:
        items = json.load(fh)[: args.limit]

    solver = build(args)
    warm_up(solver)

    run_id = time.strftime("%Y%m%d-%H%M%S")
    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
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
            fh.flush()                       # keep finished rows if the run is stopped
            print(f"{it['id']}: {r.status:12s} len={r.length} "
                  f"nodes={r.nodes_expanded} t={r.time_s:.2f}s")
    print(f"appended to {args.out}  (python {platform.python_version()})")


if __name__ == "__main__":
    main()