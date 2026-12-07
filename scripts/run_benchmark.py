"""Run one solver configuration over a test set and append rows to a CSV.

    python -m scripts.run_benchmark --solver ida --heuristic misplaced \
        --testset data/tier1_k6.json --limit 20 --time-limit 60
    python -m scripts.run_benchmark --solver ida_numba --heuristic pdb \
        --testset data/tier1_k14.json --limit 20
    python -m scripts.run_benchmark --solver wastar --weight 2 --testset data/tier1_k8.json

Learned heuristic (needs torch; --heuristic is ignored, the network is the heuristic):
    python -m scripts.run_benchmark --solver neural_wastar --weight 2 \
        --checkpoint checkpoints/cube3/iter_70000.pt --testset data/tier2.json --out results/tier2/neural_w2.csv
    python -m scripts.run_benchmark --solver neural_beam --beam-width 1000 \
        --checkpoint checkpoints/cube3/iter_70000.pt --testset data/tier2.json --out results/tier2/neural_beam1000.csv

Neural rows are written like every other row (status, verified, length, solution, ...),
so check_results and the analysis scripts read them the same way. Their columns:
  solver     batch_wastar  or  beam        heuristic  neural
  plus five extra columns: checkpoint, batch_size, beam_width, nn_states, nn_seconds.
  checkpoint/batch_size/beam_width tell settings apart (analysis.results_lib.key_cols uses them);
  nn_* = states the network scored and the time spent in it, for this state only.
A CSV keeps the columns it was created with, so classical and neural runs need separate files.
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
NEURAL_FIELDS = ["checkpoint", "batch_size", "beam_width", "nn_states", "nn_seconds"]

NUMBA_HEURISTICS = {"pdb", "manhattan", "pdb+manhattan", "zero"}
NEURAL_SOLVERS = {"neural_wastar", "neural_beam"}


def build(args):
    """Returns (solver, neural heuristic or None)."""
    kw = dict(time_limit=args.time_limit, node_limit=args.node_limit,
              track_memory=args.track_memory)

    if args.solver in NEURAL_SOLVERS:
        if not args.checkpoint:
            raise SystemExit(f"--solver {args.solver} needs --checkpoint")
        from learned.heuristic import NeuralHeuristic      # imports torch only here
        from learned.search import BatchWeightedAStar, BeamSearch
        nh = NeuralHeuristic(args.checkpoint, device=args.device)
        if args.solver == "neural_wastar":
            s = BatchWeightedAStar(nh, weight=args.weight, batch_size=args.batch_size,
                                   max_stored=args.max_stored, **kw)
        else:
            s = BeamSearch(nh, width=args.beam_width, **kw)
        return s, nh

    if args.solver == "ida_numba":
        if args.heuristic not in NUMBA_HEURISTICS:
            raise SystemExit(f"ida_numba supports {sorted(NUMBA_HEURISTICS)}, "
                             f"not '{args.heuristic}'")
        from solvers.ida_star_numba import NumbaIDAStarSolver
        return NumbaIDAStarSolver(args.heuristic, progress=args.progress, **kw), None

    if args.heuristic == "pdb+manhattan":
        raise SystemExit("pdb+manhattan is only available with --solver ida_numba")
    if args.heuristic == "pdb":
        from solvers.pdb import PatternDatabaseHeuristic
        h = PatternDatabaseHeuristic("pdb")
    else:
        h = HEURISTICS[args.heuristic]

    if args.solver == "ida":
        return IDAStarSolver(h, **kw), None
    if args.solver == "wastar":
        return WeightedAStarSolver(h, weight=args.weight, max_stored=args.max_stored, **kw), None
    if args.solver == "bfs":
        return BFSSolver(max_depth=args.bfs_depth, **kw), None
    raise ValueError(args.solver)


def warm_up(solver):
    """Solve one easy state so one-time costs (Numba compilation, loading
    tables, moving the network to the GPU) aren't counted in the first instance's time."""
    _, s = random_walk(4, random.Random(0))
    solver.solve(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--solver", choices=["ida", "ida_numba", "wastar", "bfs"] + sorted(NEURAL_SOLVERS),
                    required=True)
    ap.add_argument("--heuristic", choices=sorted(HEURISTICS) + ["pdb", "pdb+manhattan"],
                    default="misplaced")
    ap.add_argument("--weight", type=float, default=1.0)
    ap.add_argument("--testset", required=True)
    ap.add_argument("--limit", type=int, default=None, help="only first N instances")
    ap.add_argument("--time-limit", type=float, default=60.0)
    ap.add_argument("--node-limit", type=int, default=None)
    ap.add_argument("--bfs-depth", type=int, default=6)
    ap.add_argument("--track-memory", action="store_true")
    ap.add_argument("--max-stored", type=int, default=5_000_000,
                    help="wastar / neural_wastar: memory cap in stored states (default 5M, ~4 GB)")
    ap.add_argument("--progress", type=float, default=0, metavar="SECONDS",
                    help="ida_numba only: print search progress about every SECONDS (printing only)")
    ap.add_argument("--out", default="results/results.csv")
    nn = ap.add_argument_group("learned heuristic (--solver neural_wastar / neural_beam)")
    nn.add_argument("--checkpoint", help="e.g. checkpoints/cube3/iter_70000.pt")
    nn.add_argument("--batch-size", type=int, default=1000, help="neural_wastar: nodes expanded per step")
    nn.add_argument("--beam-width", type=int, default=1000, help="neural_beam: states kept per depth")
    nn.add_argument("--device", default="auto", help="auto, mps, cuda or cpu")
    args = ap.parse_args()

    neural = args.solver in NEURAL_SOLVERS
    fields = FIELDS + NEURAL_FIELDS if neural else FIELDS

    # Appending to a CSV with different columns would shift every value: refuse instead.
    new = not os.path.exists(args.out) or os.path.getsize(args.out) == 0
    if not new:
        with open(args.out, newline="") as fh:
            header = next(csv.reader(fh), [])
        if header != fields:
            raise SystemExit(f"{args.out} has different columns ({'neural' if 'nn_states' in header else 'classical'} "
                             f"run). Use a separate --out file for {'neural' if neural else 'classical'} runs.")

    with open(args.testset) as fh:
        items = json.load(fh)[: args.limit]

    solver, nh = build(args)
    warm_up(solver)

    if neural:
        heuristic = "neural"
        print(f"network {args.checkpoint} on {nh.device}; solver {solver.name}")
    else:
        heuristic = args.heuristic
    weighted = args.solver in ("wastar", "neural_wastar")

    run_id = time.strftime("%Y%m%d-%H%M%S")
    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    with open(args.out, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        if new:
            w.writeheader()
        for it in items:
            if neural:
                calls0, secs0 = nh.calls, nh.seconds
            r = solver.solve(from_facelets(it["facelets"]))
            row = {"run_id": run_id, "solver": solver.name,
                   "heuristic": heuristic,
                   "weight": args.weight if weighted else "",
                   "instance": it["id"], "scramble_depth": it.get("scramble_depth"),
                   "status": r.status, "verified": r.verified, "length": r.length,
                   "optimal_length": it.get("optimal_length"),
                   "nodes_expanded": r.nodes_expanded, "time_s": f"{r.time_s:.4f}",
                   "peak_mem_bytes": r.peak_mem_bytes,
                   "solution": format_moves(r.moves) if r.solved else ""}
            if neural:
                row.update(checkpoint=args.checkpoint,
                           batch_size=args.batch_size if args.solver == "neural_wastar" else "",
                           beam_width=args.beam_width if args.solver == "neural_beam" else "",
                           nn_states=nh.calls - calls0,
                           nn_seconds=f"{nh.seconds - secs0:.4f}")
            w.writerow(row)
            fh.flush()                       # keep finished rows if the run is stopped
            print(f"{it['id']}: {r.status:12s} len={r.length} "
                  f"nodes={r.nodes_expanded} t={r.time_s:.2f}s")
    print(f"appended to {args.out}  (python {platform.python_version()})")


if __name__ == "__main__":
    main()