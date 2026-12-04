"""Add Kociemba two-phase reference lengths to data/tier2.json.

    python3 -m analysis.label_tier2                 # one solve per state (fast)
    python3 -m analysis.label_tier2 --tighten 20    # also search for shorter solutions, down to 20 HTM
    python3 -m analysis.label_tier2 --tighten 20 --path data/dev_random.json   # another state file

Kociemba solves in the half-turn metric (HTM). Every solution is replayed on our
simulator, then converted to QTM by counting each X2 as 2 moves. The lengths are
references, not optimal: the two-phase algorithm returns the first solution it
finds under max_depth.

--tighten N re-solves with max_depth = (best length - 1) until it reaches N HTM or
Kociemba finds nothing shorter. Shorter HTM usually also means shorter QTM, but not
always, so the shortest-QTM solution found is the one that gets kept.

Fields written per state: kociemba_solution, kociemba_htm, kociemba_qtm, kociemba_s.
"""
import argparse
import json
import statistics
import time

import kociemba

from cube.cube import apply_moves, from_facelets, is_solved, parse_moves



def solve_checked(facelets, max_depth):
    """One Kociemba solve, replayed on our simulator. Returns (solution, htm, qtm)."""
    sol = kociemba.solve(facelets, max_depth=max_depth)
    moves = parse_moves(sol)                       # QTM: "U2" becomes two moves
    if not is_solved(apply_moves(from_facelets(facelets), moves)):
        raise RuntimeError(f"Kociemba solution does not solve the cube: {sol}")
    return sol, len(sol.split()), len(moves)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tighten", type=int, default=None, metavar="HTM",
                    help="keep searching for shorter solutions down to this many HTM moves")
    ap.add_argument("--max-depth", type=int, default=24, help="first solve's HTM limit")
    ap.add_argument("--path", default="data/tier2.json", help="state file to label (git keeps the original)")
    args = ap.parse_args()
    PATH = args.path

    items = json.load(open(PATH))

    for i, it in enumerate(items):
        t0 = time.perf_counter()
        best = last = solve_checked(it["facelets"], args.max_depth)
        if args.tighten is not None:
            limit = last[1] - 1                    # ask for a solution shorter in HTM
            while limit >= args.tighten:
                try:
                    last = solve_checked(it["facelets"], limit)
                except ValueError:                 # nothing within that HTM depth
                    break
                if last[2] < best[2]:              # keep the shortest in QTM
                    best = last
                limit = last[1] - 1
        sol, htm, qtm = best
        it.update(kociemba_solution=sol, kociemba_htm=htm, kociemba_qtm=qtm,
                  kociemba_s=round(time.perf_counter() - t0, 3))
        print(f"{it['id']}: {htm} HTM / {qtm} QTM  ({it['kociemba_s']} s)")
        if (i + 1) % 10 == 0:                      # save progress as we go
            json.dump(items, open(PATH, "w"), indent=1)

    json.dump(items, open(PATH, "w"), indent=1)
    q = [it["kociemba_qtm"] for it in items]
    h = [it["kociemba_htm"] for it in items]
    print(f"\n{len(items)} states. QTM mean {statistics.mean(q):.2f}, "
          f"median {statistics.median(q)}, range {min(q)}-{max(q)}. "
          f"HTM mean {statistics.mean(h):.2f}.")
    print(f"saved {PATH}")


if __name__ == "__main__":
    main()
