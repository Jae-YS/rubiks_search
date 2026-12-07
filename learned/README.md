# Learned heuristic (DeepCubeA-style)

Requires: `pip install torch` (uses Apple's MPS GPU automatically on a Mac).
Optional: `pip install tqdm` for a progress bar during training (already on Colab;
turn it off with `--no-progress`, e.g. when running in the background with output to a file).
How each piece works is in [docs/CODE_GUIDE.md, section 7](../docs/CODE_GUIDE.md#7-the-learned-heuristic-learned).

| File | What it does |
|---|---|
| `puzzle.py` | Vectorized NumPy moves, random walks, one-hot encoding (3x3 and 2x2) |
| `cube2_bfs.py` | Exact distances for all 3,674,160 2x2 states (for validating training) |
| `tables.py`, `torch_puzzle.py` | The same puzzle operations on the GPU, used by training |
| `model.py` | Residual MLP cost-to-go network; device choice; checkpoint loading |
| `train.py` | Approximate value iteration with a target network (updated once the loss is low, or every `--update-every` iterations); logs + checkpoints |
| `make_val.py` | Separately seeded, IDA*-labeled validation states for 3x3 training (`data/val_cube3.json`) |
| `walk_check.py` | Compares checkpoints by mean prediction per walk length |
| `check_deep.py` | Compares the network with the PDB on deep walks (where it is below the PDB, it is surely underestimating) |
| `heuristic.py` | `NeuralHeuristic`: batched inference, clamps at 0, goal = 0 |
| `search.py` | `BatchWeightedAStar` and `BeamSearch` (Solver subclasses) |
| `quick_search_test.py` | Quick standalone search check on a few states; used on `data/dev_random.json` to choose search settings |
| `evaluate.py` | Heuristic error vs true distance on a labeled tier (final analysis) |
| `data/val_cube3.json` | The 300 validation states (committed). `cube2_bfs.py` also writes `data/cube2_dist.npy` here (not committed) |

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

## 3x3 defaults
hidden 2000, width 1000, 4 residual blocks, batch 10,000, walks 1..30.
Target sync when the mean loss of the last 100 iterations is < 0.06 (`--sync-loss`), at least
500 (`--sync-min`) and at most `--update-every` iterations apart (default 5,000).
`--no-sync-loss` switches to a fixed interval of `--update-every`.
`--resume` always keeps the network size stored in the checkpoint. Start a new run in a new `--out` folder.

`log.csv` columns include `syncs` (number of target updates) and `eval_over1_frac` (share of
validation states overestimated by at least one move, the error that matters for search).

## Trained 3x3 networks
All three were trained on a Colab GPU and are compared at iteration 70,000. `checkpoints/` is not in git.

| run | checkpoint | settings | records |
|-----|------------|----------|---------|
| 1 (used for every reported result) | `checkpoints/cube3/iter_70000.pt` | defaults, `--update-every 2500` | `results/training/config.json`, `log.csv` |
| 2 | `checkpoints/cube3_walk50/iter_70000.pt` | `--max-walk 50 --no-sync-loss --update-every 1000` | `results/training/run2/` |
| 3 | `checkpoints/cube3_sync500/iter_70000.pt` | `--no-sync-loss --update-every 500` | `checkpoints/cube3_sync500/` (the copy in `results/training/run3/` is run 2's by mistake) |

Runs 2 and 3 were compared with run 1 on the dev set using rules written down beforehand
(`results/neural_dev/compare/DECISION_RULE*.txt`). Neither met its rule, so run 1 was kept.
See the README section "Choosing the network".
