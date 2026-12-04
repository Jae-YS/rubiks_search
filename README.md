# Optimal, Bounded-Suboptimal, and Learned Approaches to the 3×3 Rubik's Cube

Jae Young Seo & Bhavika Jain — CS5100.

This repo has a cube simulator, a shared solver interface, classical search (BFS, IDA\*, Weighted A\*) with
admissible heuristics (misplaced cubies, 3-D Manhattan, pattern databases), a DeepCubeA-style learned heuristic
with batched search (`learned/`), seeded test sets at three difficulty tiers, a parallel benchmark harness, and
the analysis scripts that turn saved runs into the report's tables and figures. Everything uses the quarter-turn
metric (QTM).

**New to the code?** [docs/CODE_GUIDE.md](docs/CODE_GUIDE.md) walks through what each part does, how the parts
connect, and why they were built that way. [learned/README.md](learned/README.md) has the training details.

## Setup
```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt                    # pinned: numpy, numba, torch, kociemba, pandas, matplotlib, tqdm
python3 -m unittest discover -s tests -t .         # 35 tests, ~15 s (2 skip without learned/data/cube2_dist.npy)
python3 -m solvers.pdb                             # build pattern databases into pdb/ (~170 MB, a few minutes)
```
The test sets in `data/` are committed, with their labels. Regenerate them with `python3 -m scripts.make_testsets`
only if you need to. Generation is deterministic, so the default seed gives back the same files.

The neural runs need the trained network at `checkpoints/cube3/iter_70000.pt`. `checkpoints/` is git-ignored,
so get the file from a teammate (or retrain it, see [learned/README.md](learned/README.md)).

## Test sets
| file | states | what | labels |
|------|--------|------|--------|
| `data/tier1_k{6,8,10,12,14}.json` | 500 each | random walks of k quarter turns | `optimal_length`: all 2,500 |
| `data/tier1b_k{18,20,22,24}.json` | 200 each | deeper random walks | `optimal_length` where IDA\* finished: 53 / 20 / 15 / 4 |
| `data/tier2.json` | 100 | uniformly random states | `kociemba_qtm`, `kociemba_htm`, `kociemba_solution` (references, not optimal) |
| `data/dev_random.json` | 30 | random states for choosing neural search settings | Kociemba references |
| `learned/data/val_cube3.json` | 300 | separately seeded walks, for monitoring training | `optimal_length` |

Only the first 100 states per depth were used for Tier 1b and for every neural run.

## Running solvers
`run_benchmark` runs one configuration over one test set and appends one row per state to a CSV
(default `results/results.csv`):
```bash
python3 -m scripts.run_benchmark --solver ida_numba --heuristic pdb --testset data/tier1_k14.json --limit 20
python3 -m scripts.run_benchmark --solver wastar --heuristic pdb --weight 2 --testset data/tier1_k8.json --limit 20
python3 -m scripts.run_benchmark --solver neural_wastar --weight 2 --checkpoint checkpoints/cube3/iter_70000.pt \
    --testset data/tier2.json --time-limit 300 --out results/tier2/neural_w2.csv
python3 -m scripts.run_benchmark --solver neural_beam --beam-width 1000 --checkpoint checkpoints/cube3/iter_70000.pt \
    --testset data/tier2.json --time-limit 300 --out results/tier2/neural_beam1000.csv
```
| `--solver`      | algorithm                                     | heuristics allowed                          |
|-----------------|-----------------------------------------------|---------------------------------------------|
| `ida`           | IDA\*, pure Python                            | `zero`, `misplaced`, `manhattan`, `pdb`     |
| `ida_numba`     | IDA\*, Numba-compiled (fast)                  | `zero`, `manhattan`, `pdb`, `pdb+manhattan` |
| `wastar`        | Weighted A\* (`--weight w`)                   | `zero`, `misplaced`, `manhattan`, `pdb`     |
| `bfs`           | breadth-first (`--bfs-depth`)                 | n/a                                         |
| `neural_wastar` | batch Weighted A\* (`--weight`, `--batch-size`) | the network (`--checkpoint`)              |
| `neural_beam`   | beam search (`--beam-width`)                  | the network (`--checkpoint`)                |

Other flags: `--time-limit` (seconds per state, default 60; every reported run used 300), `--node-limit`,
`--track-memory`, `--out`. `--heuristic` defaults to `misplaced`. Neural-only flags: `--max-stored` (memory cap,
default 5M states) and `--device` (`auto`, `mps`, `cuda`, `cpu`).

Neural rows have five extra columns (`checkpoint`, `batch_size`, `beam_width`, `nn_states`, `nn_seconds`), so
classical and neural runs must go to **separate CSV files**. `run_benchmark` refuses to append to a file with
different columns.

## Full experiment
`scripts/run_all.sh` runs the classical grid in parallel:
```bash
bash scripts/run_all.sh test          # unit tests + Numba-vs-Python IDA* check + tiny run -> results/selftest/
bash scripts/run_all.sh pilot [JOBS]  # 20 states per job, for timing -> results/pilot/
bash scripts/run_all.sh full  [JOBS]  # real run (needs test to have passed) -> results/full/
```
The default grid covers depths k = 6, 8, 10, 12, 14 with a 300 s limit per state:
- IDA\*+PDB and WA\*+PDB (w = 1, 1.5, 2, 3, 5) on 500 states each.
- For k ≤ 12 only: IDA\*+Manhattan and WA\*+Manhattan (w = 1, 2, 5) on 100 states each.

IDA\* and Weighted A\* jobs run in two pools at once, so the memory-heavy Weighted A\* jobs never exceed `WJOBS`
(default: as many ~4 GB jobs as fit in 70% of RAM). A re-run skips jobs that already finished.

Environment variables override the grid:

| variable  | default        | effect |
|-----------|----------------|--------|
| `TIER`    | `tier1`        | test-set prefix; anything else writes to `results/${TIER}_$MODE/` |
| `DEPTHS`  | `14 12 10 8 6` | depths to run |
| `WEIGHTS` | `1 1.5 2 3 5`  | WA\*+PDB weights (Manhattan stays at 1, 2, 5) |
| `N`       | mode default   | states per job (capped at the test-set size) |
| `WJOBS`   | from RAM       | Weighted A\* jobs at once |

```bash
TIER=tier1b DEPTHS="18 20" WEIGHTS="1 2 5 10" N=100 caffeinate -i bash scripts/run_all.sh full
```

The neural runs and the Tier 2 classical runs were launched by hand with `run_benchmark` (see the examples
above), one job at a time, on the first 100 states, with a 300 s limit. Their outputs are `results/tier1_neural/`,
`results/tier1b_neural/` and `results/tier2/`.

Supporting scripts:
- `bash scripts/timing_reps.sh` runs a subset 5 times, one job at a time, for clean timings
  (`results/timing/rep{1..5}/`): IDA\*+PDB and WA\*+PDB (w = 1, 2, 5) at k = 6, 10, 14, on 20 states.
- `bash scripts/memory_subset.sh` measures peak memory with tracemalloc on the same subset (`results/memory/`).
  Use it only for memory: tracemalloc slows search 2× or more.
- `bash scripts/record_env.sh` writes machine, OS, Python, package versions and the git commit to
  `results/ENVIRONMENT.txt`, plus `results/requirements-frozen.txt`. macOS only. Fill in the `parallel_jobs`
  line by hand.

## Results tables and figures
Everything the report uses is rebuilt from the saved runs, without running any search, by:
```bash
bash scripts/make_tables.sh 2>&1 | tee results/tables/make_tables.log   # tables -> results/tables/, results/timing/
python3 -m analysis.make_figures                                        # figures (PNG + PDF) -> results/figures/
```
`make_tables.sh` runs the correctness checks first, then the classical, timing, neural, Tier 2 and
heuristic-error tables. Step 5 needs torch and the checkpoint, and is skipped without them.
`make_figures --only solve_rate nodes ...` makes a subset.

The individual scripts are in `analysis/` (run as modules from the repo root):
```bash
python3 -m analysis.check_results [--tier T] [--folders ...]   # sanity checks, every count should be 0
python3 -m analysis.true_distance_table [--tier tier1b]        # true distance vs scramble depth
python3 -m analysis.wastar_summary                             # WA* solve rates, node ratio vs w=1 -> results/tables/
python3 -m analysis.coverage_vs_astar [FOLDER] [--detail]      # does w > 1 solve states A* couldn't?
python3 -m analysis.wastar_vs_ida FOLDER [--weights ...]       # WA* vs IDA* per state
python3 -m analysis.timing_summary                             # serial timing repeats + same-state WA* times
python3 -m analysis.neural_summary --tier tier1|tier1b         # neural vs classical on the same states
python3 -m analysis.tier2_summary                              # every method vs Kociemba, QTM and HTM
python3 -m learned.evaluate --checkpoint CK --tier T --also pdb manhattan   # heuristic error vs true distance
python3 -m analysis.path_diagnostic --instance tier1_k14_013   # h along an optimal path (network vs PDB)
```
Labelling (already done; outputs are committed):
```bash
python3 -m analysis.label_tier1 [--tier tier1b] [--folders ...]  # optimal_length from IDA*+PDB results
python3 -m analysis.label_tier2 [--tighten 20] [--path FILE]     # Kociemba reference lengths
```
WA\* memory-limit diagnostics (these run new searches):
```bash
python3 -m analysis.diagnosis.diagnose_wastar [FOLDER]
python3 -m analysis.diagnosis.diagnose_true_distance --instance tier1_k12_000 --weight 5 --timeout 300
```

## Layout
```
cube/cube.py                 cubie state (40-int tuple), 12 QTM moves, notation, facelets <-> state, validity
cube/scramble.py             Tier-1 random walks (no immediate reversal), Tier-2 uniform random states
cube/coords.py               perfect-hash indices for PDBs: all corners (88,179,840), 6-edge subset (42,577,920)
cube/encoding.py             324-dim one-hot (54 stickers x 6 colors), reference for the network input
solvers/base.py              Solver ABC + SolveResult (status, moves, nodes, time, peak mem, verified)
solvers/pruning.py           optimality-preserving move pruning (used by both IDA*s)
solvers/heuristics.py        zero, misplaced cubies, 3-D Manhattan (all admissible)
solvers/pdb.py               builds pattern databases (vectorised BFS) + PatternDatabaseHeuristic
solvers/bfs.py               BFS solver + distance counts (ground truth for tests)
solvers/ida_star.py          IDA*, Python (reference implementation)                    (Jae)
solvers/ida_star_numba.py    IDA*, Numba (same nodes/lengths as Python, much faster)    (Jae)
solvers/weighted_astar.py    Weighted A*                                               (Bhavika)
learned/                     learned heuristic: vectorised puzzle, network, training, batched search
                             (see learned/README.md)
scripts/make_testsets.py     seeded test sets -> data/
scripts/run_benchmark.py     one solver config (classical or neural) over one test set -> CSV
scripts/run_all.sh           parallel classical grid (test / pilot / full; TIER, DEPTHS, WEIGHTS, N, WJOBS)
scripts/timing_reps.sh       serial timing repeats on a subset
scripts/memory_subset.sh     peak memory (tracemalloc) on a subset
scripts/make_tables.sh       every results table from saved runs
scripts/record_env.sh        record hardware / software environment for the report
analysis/results_lib.py      load + dedupe CSVs, optimal lengths, method labels, QTM/HTM lengths
analysis/check_results.py    consistency checks on any tier
analysis/label_tier1.py      fill optimal_length in data/<tier>_k*.json
analysis/label_tier2.py      Kociemba reference lengths for data/tier2.json
analysis/*_summary.py, coverage_vs_astar.py, wastar_vs_ida.py, true_distance_table.py   tables
analysis/path_diagnostic.py  heuristic values along one optimal path
analysis/make_figures.py     every report figure
analysis/diagnosis/          WA* memory-limit diagnostics (progress curves, true distance of best states)
tests/                       simulator, solver and learned-code correctness
data/                        test sets (see the table above)
results/                     saved runs and tables (see below)
```

What's in `results/` (committed):

| folder | contents |
|--------|----------|
| `full/` | Tier 1 classical grid |
| `tier1b/` | Tier 1b classical, first 100 states per depth (`SOURCES.txt` lists where each file came from) |
| `tier2/` | Tier 2: IDA\*+PDB, WA\*+PDB w = 5, 10, neural BWA\* w = 1.5, 2, neural beam 1000 |
| `tier1_neural/`, `tier1b_neural/` | neural runs: BWA\* w = 1.5, 2, beam 1000, and (Tier 1) w = 1 batch 1 |
| `timing/`, `memory/` | serial timing repeats and peak-memory subset, with summaries |
| `training/` | training `config.json` and `log.csv` of the final network |
| `tables/` | output of `make_tables.sh` |

Also committed: `neural_dev/` (exploratory runs used to pick neural settings), `archive/` (superseded pilot /
partial runs that `tier1b/SOURCES.txt` points to) and `diagnostics/`. Per-job `.log` files, `.done` markers and
`jobs.txt` are git-ignored (the CSVs hold the same rows). Local only: `figures/`, `selftest/` and `pilot/`. Top-level `ENVIRONMENT.txt`, `requirements-frozen.txt` and `pdb_build.log` are committed.

## Conventions (keep these fixed for every method)
- Moves: `0 U, 1 U', 2 R, 3 R', 4 F, 5 F', 6 D, 7 D', 8 L, 9 L', 10 B, 11 B'`, with `inverse(m) = m ^ 1` and `face(m) = m // 2`.
- The quarter-turn metric is used everywhere, so `parse_moves("U2")` expands to two moves.
  Tier 2 also reports half-turn lengths, because Kociemba optimises those.
- Facelet strings use Kociemba's URFDLB order, so `to_facelets(state)` can go straight into the `kociemba` package.
- The evaluation seed is `20261129` (in `scripts/make_testsets.py`). Training (1,000,003), training eval
  (2,000,003), validation (3,000,017) and the checkpoint checks use other seeds.
- Every `SolveResult` is replayed, and only `verified` solutions count as solved.
- Every reported run uses a 300 s limit per state and a 5M-state memory cap for the A\*-family searches.
- `track_memory=True` uses tracemalloc. It is accurate but slows search by 2× or more, so use it on a subset only.

## What's verified
- **Simulator:** move ∘ inverse = identity, X⁴ = identity, order of (R U R′ U′) = 6 and of (R U) = 105, and QTM distance
  counts of 1/12/114/1068/10011 for depths 0–4. The tests also check the sticker layout after U and R, the
  facelet round-trip, uniform-state validity, and PDB index consistency.
- **Solvers:** IDA\* lengths equal BFS lengths, and Weighted A\* stays within w × optimal (w = 1 is exactly optimal).
  Limits are reported correctly. `run_all.sh test` also checks that the Numba IDA\* matches the Python IDA\*
  in both length and node count, for both Manhattan and PDB.
- **Learned code:** the vectorised NumPy and GPU puzzles match the tuple simulator move for move, the encoding
  matches `cube/encoding.py`, and batch WA\* with batch size 1 matches classical WA\*.
- **Results:** `analysis.check_results` reports 0 for every check on Tier 1, Tier 1b, Tier 2 and both neural
  folders (see `results/tables/make_tables.log`): no unverified solves, no w-bound violations, no
  Manhattan-vs-PDB length mismatches, no parity violations, and no heuristic above optimal on any of the
  2,581 labeled states.
