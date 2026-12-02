"""Where did Weighted A* get lost?

1. Runs Weighted A* on one state and records the first state it generates at
   each new lowest PDB value (h = 9, 8, 7, ...).
2. Solves each recorded state with numba IDA* to get its true distance.
   Each solve runs in its own process with a hard timeout, so a deep state
   can never hang the script.

Run from the repo root:
    python3 -m analysis.diagnosis.diagnose_true_distance
    python3 -m analysis.diagnosis.diagnose_true_distance --instance tier1_k12_000 --weight 5 --timeout 300

Results are printed as they come in and saved to results/diagnostics/diag_<instance>_w<weight>.csv.
Phase 1 is cached in results/diagnostics/diag_<instance>_w<weight>_states.json, so re-runs
skip straight to phase 2.
"""
import argparse
import csv
import json
import multiprocessing as mp
import os
import time


def _solve_worker(facelets, time_limit, queue):
    # Runs in a separate process: load everything here, not in the parent.
    from cube.cube import from_facelets
    from solvers.ida_star_numba import NumbaIDAStarSolver
    solver = NumbaIDAStarSolver("pdb", time_limit=time_limit)
    r = solver.solve(from_facelets(facelets))
    # Every fully searched bound proves there is no solution that short.
    its = getattr(solver, "iterations", [])
    last_bound = int(its[-1][0]) if its else None
    queue.put((r.status, r.length, r.nodes_expanded, last_bound))


def collect_states(instance, weight, max_stored, cache):
    if os.path.exists(cache):
        print(f"phase 1: using cached states from {cache}")
        return json.load(open(cache))

    from cube.cube import from_facelets, to_facelets
    from solvers.pdb import PatternDatabaseHeuristic
    from solvers.weighted_astar import WeightedAStarSolver

    k = int(instance.split("_k")[1].split("_")[0])
    tier = instance.split("_k")[0]
    item = next(x for x in json.load(open(f"data/{tier}_k{k}.json")) if x["id"] == instance)
    start = from_facelets(item["facelets"])

    pdb = PatternDatabaseHeuristic("pdb")
    best, count, firsts = [10 ** 9], [0], []

    def h(s):
        v = pdb(s)
        count[0] += 1
        if v < best[0]:
            best[0] = v
            firsts.append({"h": int(v), "generated": count[0], "facelets": to_facelets(s)})
        return v

    print(f"phase 1: Weighted A* (w={weight}, max_stored={max_stored:,}) on {instance} ...", flush=True)
    t0 = time.perf_counter()
    r = WeightedAStarSolver(h, weight=weight, max_stored=max_stored).solve(start)
    print(f"  {r.status} after {count[0]:,} states generated, {time.perf_counter() - t0:.0f} s", flush=True)
    print(f"  recorded {len(firsts)} new-lowest-h states\n", flush=True)
    json.dump(firsts, open(cache, "w"), indent=1)
    return firsts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", default="tier1_k12_000")
    ap.add_argument("--weight", type=float, default=5.0)
    ap.add_argument("--max-stored", type=int, default=2_000_000)
    ap.add_argument("--timeout", type=float, default=300, help="seconds per IDA* solve")
    args = ap.parse_args()

    outdir = "results/diagnostics"
    os.makedirs(outdir, exist_ok=True)
    tag = f"diag_{args.instance}_w{args.weight:g}"
    firsts = collect_states(args.instance, args.weight, args.max_stored, f"{outdir}/{tag}_states.json")

    out_path = f"{outdir}/{tag}.csv"
    from cube.cube import _parity, from_facelets
    soft = max(1.0, args.timeout - 20)        # solver stops itself first, then reports
    with open(out_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["h", "generated", "true_distance", "proven_at_least", "status",
                    "nodes_expanded", "seconds"])
        print(f"phase 2: true distance of each state (IDA* + PDB, {args.timeout:g} s limit each)", flush=True)
        for f in firsts:
            queue = mp.Queue()
            p = mp.Process(target=_solve_worker, args=(f["facelets"], soft, queue))
            t0 = time.perf_counter()
            p.start()
            p.join(args.timeout)
            secs = time.perf_counter() - t0
            if p.is_alive():
                p.terminate()
                p.join()
                status, length, nodes, last_bound = "killed", None, None, None
            elif not queue.empty():
                status, length, nodes, last_bound = queue.get()
            else:
                status, length, nodes, last_bound = "crashed", None, None, None

            # IDA* fully searched bound b, so the distance is > b. Every quarter turn flips the
            # corner-permutation parity, so the distance has the same parity as that permutation.
            at_least = None
            if length is None and last_bound is not None:
                par = _parity(from_facelets(f["facelets"])[0:8])
                at_least = last_bound + 1 if (last_bound + 1) % 2 == par else last_bound + 2
            if length is not None:
                shown = length
            elif at_least is not None:
                shown = f">= {at_least} (proven; not solved in {soft:g} s)"
            else:
                shown = f"> {f['h']} (not solved in {args.timeout:g} s)"
            print(f"  h = {f['h']:2d}  (after {f['generated']:>10,} states)   "
                  f"true distance = {shown}   [{secs:.0f} s]", flush=True)
            w.writerow([f["h"], f["generated"], length, at_least, status, nodes, f"{secs:.1f}"])
            fh.flush()

    print(f"\nsaved {out_path}")


if __name__ == "__main__":
    main()