# Optimal, Bounded-Suboptimal, and Learned Approaches to the 3×3 Rubik's Cube

Jae Young Seo & Bhavika Jain — CS5100.

This repo has a cube simulator, a shared solver interface, several search algorithms (BFS, IDA\*, Weighted A\*),
admissible heuristics (misplaced cubies, 3-D Manhattan, pattern databases), seeded test sets, a parallel
benchmark harness, and analysis scripts. Everything uses the quarter-turn metric (QTM).

**New to the code?** [docs/CODE_GUIDE.md](docs/CODE_GUIDE.md) walks through what each part does, how the parts
connect, and why they were built that way.

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt                    # numpy, numba, pandas, matplotlib
python3 -m unittest discover -s tests -t .         # 22 tests, ~15 s
python3 -m solvers.pdb                             # build pattern databases into pdb/ (~170 MB, a few minutes)
```
The test sets in `data/` are committed. Regenerate them with `python3 -m scripts.make_testsets` only if you need to.
Generation is deterministic, so the default seed gives back the same files.

## Running solvers
`run_benchmark` runs one configuration over one test set and appends one row per state to a CSV
(default `results/results.csv`):
```bash
python3 -m scripts.run_benchmark --solver ida_numba --heuristic pdb --testset data/tier1_k14.json --limit 20
python3 -m scripts.run_benchmark --solver wastar --heuristic pdb --weight 2 --testset data/tier1_k8.json --limit 20
python3 -m scripts.run_benchmark --solver ida --heuristic manhattan --testset data/tier1_k6.json --limit 20
```
| `--solver`  | algorithm                       | heuristics allowed                          |
|-------------|---------------------------------|---------------------------------------------|
| `ida`       | IDA\*, pure Python              | `zero`, `misplaced`, `manhattan`, `pdb`     |
| `ida_numba` | IDA\*, Numba-compiled (fast)    | `zero`, `manhattan`, `pdb`, `pdb+manhattan` |
| `wastar`    | Weighted A\* (`--weight w`)     | `zero`, `misplaced`, `manhattan`, `pdb`     |
| `bfs`       | breadth-first (`--bfs-depth`)   | n/a                                         |

Other flags: `--time-limit` (seconds per state, default 60), `--node-limit`, `--track-memory`, `--out`.
`--heuristic` defaults to `misplaced`.

## Full experiment
`scripts/run_all.sh` runs the whole benchmark grid in parallel, one process per performance core:
```bash
bash scripts/run_all.sh test          # unit tests + Numba-vs-Python IDA* check + tiny run -> results/selftest/
bash scripts/run_all.sh pilot [JOBS]  # 20 states per job, for timing -> results/pilot/
bash scripts/run_all.sh full  [JOBS]  # real run (needs test to have passed) -> results/full/
```
The default grid covers depths k = 6, 8, 10, 12, 14 with a 300 s limit per state:
- IDA\*+PDB and WA\*+PDB (w = 1, 1.5, 2, 3, 5) on 500 states each.
- For k ≤ 12 only: IDA\*+Manhattan and WA\*+Manhattan (w = 1, 2, 5) on 100 states each.

That makes 46 jobs. A re-run skips jobs that already finished. `results/` and `pdb/` are git-ignored.

Three environment variables override the grid. This example runs the deeper `tier1b` sets and writes to `results/tier1b_pilot/`:
```bash
TIER=tier1b DEPTHS="24" WEIGHTS="1 1.25 1.5" bash scripts/run_all.sh pilot
```

Supporting scripts:
- `bash scripts/timing_reps.sh` runs a subset 5 times, one job at a time, for clean timings, and writes to
  `results/timing/rep{1..5}/`. The subset is IDA\*+PDB and WA\*+PDB (w = 1, 2, 5) at k = 6, 10, 14, on 20 states.
- `bash scripts/record_env.sh` writes machine, OS, Python, package versions and the git commit to
  `results/ENVIRONMENT.txt`, plus `results/requirements-frozen.txt`. It only works on macOS. Fill in the
  `parallel_jobs` line by hand.

## Analysis
These scripts are in `analysis/` and read `results/full/*.csv` unless a folder is given. Run them as modules
from the repo root:
```bash
python3 -m analysis.check_results          # sanity checks: duplicates, unverified, w-bound, admissibility (all should be 0)
python3 -m analysis.wastar_summary         # WA* solve rates, node ratio vs w=1, mean length/optimal -> results/wastar_summary.csv
python3 -m analysis.coverage_vs_astar [FOLDER] [--detail]   # does w > 1 solve states A* couldn't? -> results/tables/coverage_*.csv
python3 -m analysis.true_distance_table [--tier tier1b]     # true distance vs scramble depth -> results/tables/true_distance_*.csv
python3 -m analysis.label_tier1            # writes optimal_length into data/tier1_k*.json (backs up to *.json.bak)
```
There are two diagnostic scripts for the question "why does Weighted A\* run out of memory?":
```bash
python3 -m analysis.diagnosis.diagnose_wastar [FOLDER]      # lowest-h-so-far curves, w=1 vs w=5 -> results/diagnose_<id>.png
python3 -m analysis.diagnosis.diagnose_true_distance --instance tier1_k12_000 --weight 5 --timeout 300
                                                            # true distance of WA*'s best states -> results/diagnostics/
```

## Layout
```
cube/cube.py                 cubie state (40-int tuple), 12 QTM moves, notation, facelets <-> state, validity
cube/scramble.py             Tier-1 random walks (no immediate reversal), Tier-2 uniform random states
cube/coords.py               perfect-hash indices for PDBs: all corners (88,179,840), 6-edge subset (42,577,920)
cube/encoding.py             324-dim one-hot (54 stickers x 6 colors), for the learned heuristic
solvers/base.py              Solver ABC + SolveResult (status, moves, nodes, time, peak mem, verified)
solvers/pruning.py           optimality-preserving move pruning (used by both IDA*s)
solvers/heuristics.py        zero, misplaced cubies, 3-D Manhattan (all admissible)
solvers/pdb.py               builds pattern databases (vectorised BFS) + PatternDatabaseHeuristic
solvers/bfs.py               BFS solver + distance counts (ground truth for tests)
solvers/ida_star.py          IDA*, Python (reference implementation)                    (Jae)
solvers/ida_star_numba.py    IDA*, Numba (same nodes/lengths as Python, much faster)    (Jae)
solvers/weighted_astar.py    Weighted A*                                               (Bhavika)
scripts/make_testsets.py     seeded test sets -> data/
scripts/run_benchmark.py     one solver config over one test set -> CSV
scripts/run_all.sh           parallel experiment grid (test / pilot / full; TIER, DEPTHS, WEIGHTS overrides)
scripts/timing_reps.sh       serial timing repeats on a subset
scripts/record_env.sh        record hardware / software environment for the report
analysis/results_lib.py      load + dedupe result CSVs, optimal lengths from IDA*+PDB
analysis/check_results.py    consistency checks on results/full
analysis/wastar_summary.py   Weighted A* summary table
analysis/coverage_vs_astar.py  per-state solved/failed at w > 1 vs w = 1
analysis/true_distance_table.py  scramble depth vs true optimal distance
analysis/label_tier1.py      fill optimal_length in the Tier-1 test sets
analysis/diagnosis/          WA* memory-limit diagnostics (progress curves, true distance of best states)
tests/                       simulator + solver correctness
data/tier1_k{6..14}.json     500 random-walk states each, optimal_length labeled
data/tier1b_k{18..24}.json   200 deeper random-walk states each, not labeled yet
data/tier2.json              100 uniformly random states
```

## Conventions (keep these fixed for every method)
- Moves: `0 U, 1 U', 2 R, 3 R', 4 F, 5 F', 6 D, 7 D', 8 L, 9 L', 10 B, 11 B'`, with `inverse(m) = m ^ 1` and `face(m) = m // 2`.
- The quarter-turn metric is used everywhere, so `parse_moves("U2")` expands to two moves.
- Facelet strings use Kociemba's URFDLB order, so `to_facelets(state)` can go straight into the `kociemba` package.
  To convert its half-turn output to QTM, count each `X2` as 2.
- The evaluation seed is `20261129` (in `scripts/make_testsets.py`). Neural training data must use a different seed
  and should be checked for overlap with the eval sets.
- Every `SolveResult` is replayed, and only `verified` solutions count as solved.
- `track_memory=True` uses tracemalloc. It is accurate but slows search by 2× or more, so use it on a subset or report process RSS instead.

## What's verified
- **Simulator:** move ∘ inverse = identity, X⁴ = identity, order of (R U R′ U′) = 6 and of (R U) = 105, and QTM distance
  counts of 1/12/114/1068/10011 for depths 0–4. The tests also check the sticker layout after U and R, the
  facelet round-trip, uniform-state validity, and PDB index consistency.
- **Solvers:** IDA\* lengths equal BFS lengths, and Weighted A\* stays within w × optimal (w = 1 is exactly optimal).
  Limits are reported correctly. `run_all.sh test` also checks that the Numba IDA\* matches the Python IDA\*
  in both length and node count, for both Manhattan and PDB.
- **Results:** `analysis.check_results` on the current `results/full` reports 0 for every check: no unverified
  solves, no w-bound violations, no Manhattan-vs-PDB length mismatches, and no heuristic above optimal on any of
  the 2,500 labeled states.

## Not done yet
- Learned (neural) heuristic: `cube/encoding.py` is ready, and `torch` is commented out in `requirements.txt`.
- Tier-2 reference lengths from `kociemba`: `tier2.json` has `kociemba_qtm: null`, and `run_all.sh` doesn't run Tier 2.
- `tier1b` optimal labels: `label_tier1.py` and `check_results.py` only look at `data/tier1_k*.json`.
