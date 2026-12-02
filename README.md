# Optimal, Bounded-Suboptimal, and Learned Approaches to the 3×3 Rubik's Cube

Jae Young Seo & Bhavika Jain. Shared simulator, solver interface, and benchmark harness.

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -t .          # 22 tests, ~15 s
python -m scripts.make_testsets                    # writes data/tier1_k*.json, data/tier2.json
python -m scripts.run_benchmark --solver ida --heuristic misplaced --testset data/tier1_k6.json --limit 20
python -m scripts.run_benchmark --solver wastar --weight 2 --testset data/tier1_k8.json --limit 20
```

## Layout
```
cube/cube.py         cubie state (40-int tuple), 12 QTM moves, facelets <-> state, validity
cube/scramble.py     Tier-1 random walks (no immediate reversal), Tier-2 uniform random states
cube/encoding.py     324-dim one-hot (54 stickers x 6 colors) for the network
cube/coords.py       perfect-hash indices for PDBs: all corners (88,179,840), 6-edge subset (42,577,920)
solvers/base.py      Solver ABC + SolveResult (status, moves, nodes, time, peak mem, verified)
solvers/pruning.py   optimality-preserving move pruning (used by IDA*)
solvers/heuristics.py  zero, misplaced-cubies (admissible placeholder) — add PDB + neural here
solvers/bfs.py       ground-truth distances for shallow states
solvers/ida_star.py  IDA*            (Jae)
solvers/weighted_astar.py  Weighted A*  (Bhavika)
scripts/             test-set generation, benchmark runner -> results/*.csv
tests/               simulator + solver correctness
```

## Conventions (keep these fixed for every method)
- Moves: `0 U, 1 U', 2 R, 3 R', 4 F, 5 F', 6 D, 7 D', 8 L, 9 L', 10 B, 11 B'`. `inverse(m) = m ^ 1`.
- Quarter-turn metric everywhere; `parse_moves("U2")` expands to two moves.
- Facelet strings use Kociemba's URFDLB order, so `to_facelets(state)` feeds the `kociemba` package directly.
  Convert its half-turn output to QTM by counting each `X2` as 2.
- Evaluation seed: `20261129` (in `scripts/make_testsets.py`). Neural training data must use a different seed,
  and should be checked for overlap with the eval sets.
- Every `SolveResult` is replayed; only `verified` solutions count as solved.
- `track_memory=True` uses tracemalloc (accurate, slows search ~2×+); use it on a subset or report process RSS instead.

## What's verified
Move ∘ inverse = identity, X⁴ = identity, order of (R U R′ U′) = 6 and (R U) = 105, QTM distance counts
1/12/114/1068/10011 for depths 0–4, sticker layout after U and R, facelet round-trip, uniform-state validity,
PDB index consistency, IDA* lengths = BFS lengths, Weighted A* within w × optimal.
