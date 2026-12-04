# Learned heuristic (DeepCubeA-style)

Requires: `pip install torch` (uses Apple's MPS GPU automatically on a Mac).
Optional: `pip install tqdm` for a progress bar during training (already on Colab;
turn it off with `--no-progress`, e.g. when running in the background with output to a file).

| File | What it does |
|---|---|
| `puzzle.py` | Vectorized NumPy moves, random walks, one-hot encoding (3x3 and 2x2) |
| `cube2_bfs.py` | Exact distances for all 3,674,160 2x2 states (for validating training) |
| `tables.py`, `torch_puzzle.py` | The same puzzle operations on the GPU, used by training |
| `model.py` | Residual MLP cost-to-go network |
| `train.py` | Approximate value iteration with a target network (updated once the loss is low, or every `--update-every` iterations); logs + checkpoints |
| `heuristic.py` | `NeuralHeuristic`: batched inference, clamps at 0, goal = 0 |
| `search.py` | `BatchWeightedAStar` and `BeamSearch` (Solver subclasses) |
| `make_val.py` | Separately seeded, IDA*-labeled validation states for 3x3 training |
| `evaluate.py` | Heuristic error vs true distance on a labeled tier (final analysis) |

## Order
```bash
python3 -m unittest tests.test_learned          # no torch needed
python3 -m learned.cube2_bfs                    # ~10 s, 88 MB table
python3 -m learned.train --puzzle cube2 --iters 20000
python3 -m learned.make_val                     # labels 300 states with numba IDA*
python3 -m learned.train --puzzle cube3 --iters 100000 --val learned/data/val_cube3.json
python3 -m learned.walk_check checkpoints/cube3   # every 10k iterations
python3 -m learned.evaluate --checkpoint checkpoints/cube3/iter_70000.pt --also pdb manhattan
```
Seeds: training 1,000,003; training eval 2,000,003; validation 3,000,017.
None overlap the evaluation seed in scripts/make_testsets.py.

## Changes in this version
- Target network is also updated as soon as the recent loss is below `--sync-loss`
  (default 0.05, at most once per `--min-sync-gap` = 100 iterations). Targets grow by
  about one move per update, so this makes early training several times faster.
- Logs `syncs` (number of target updates) and `eval_over1` (fraction overestimated by
  at least one move, the error that matters for search). `evaluate.py` adds `over1_frac`.
- Start the real run in a new `--out` folder: the log columns changed, so do not
  `--resume` into a folder made by the previous version.

## 3x3 defaults (v2)
hidden 2000, width 1000, 4 residual blocks, batch 10,000, walks 1..30.
Target sync when the mean loss of the last 100 iterations is < 0.06, at least
500 and at most 5,000 iterations apart (`--no-sync-loss` for fixed intervals).
`--resume` always keeps the network size stored in the checkpoint.
