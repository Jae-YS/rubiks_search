# Code Guide: How the Rubik's Cube Search Code Works

This guide explains every part of the repo: what it does, how the pieces fit together, and why it was built this way.
The [README](../README.md) covers the commands. This guide covers how the code works.

Contents:
1. [Big picture](#1-big-picture)
2. [The cube simulator (`cube/`)](#2-the-cube-simulator-cube)
3. [The solver interface (`solvers/base.py`)](#3-the-solver-interface-solversbasepy)
4. [Move pruning (`solvers/pruning.py`)](#4-move-pruning-solverspruningpy)
5. [Heuristics](#5-heuristics)
6. [The search algorithms](#6-the-search-algorithms)
7. [The learned heuristic (`learned/`)](#7-the-learned-heuristic-learned)
8. [Test sets and labels](#8-test-sets-and-labels)
9. [Running benchmarks](#9-running-benchmarks)
10. [Analysis (`analysis/`)](#10-analysis-analysis)
11. [Tests](#11-tests)
12. [Extending the code](#12-extending-the-code)
13. [Gotchas](#13-gotchas)

---

## 1. Big picture

We compare three kinds of solver on the 3×3 cube:

- **Optimal** solvers return the shortest possible solution. These are IDA\* with an admissible heuristic, and BFS for shallow states.
- **Bounded-suboptimal** solvers return a solution that is at most *w* × optimal and usually find it much faster. This is Weighted A\*.
- **Learned** solvers use a neural-net cost-to-go estimate, trained DeepCubeA-style by approximate value
  iteration. It is not admissible, so it is paired with batch Weighted A\* and beam search, and its solutions are
  compared against the optimal lengths (Tier 1 / 1b) or Kociemba's reference lengths (Tier 2).

Every solver gets the same states, the same time limit (300 s in every reported run), and the same metric
(quarter turns). They all return the same `SolveResult` record, so the results are directly comparable.

The data flow:

```
make_testsets.py ──> data/*.json (facelet strings)
                              │
run_benchmark.py ── from_facelets() ──> State ──> Solver.solve() ──> SolveResult ──> results/<run>/*.csv
                                                     │                                      │
                                         uses a heuristic h(State)               analysis/*.py (pandas)
                                   (misplaced / manhattan / pdb / network)      ──> tables, figures, sanity checks,
                                                                                    labels back into data/
learned/train.py ──> checkpoints/cube3/iter_70000.pt ──> NeuralHeuristic (batched) ──┘
```

`run_all.sh` calls `run_benchmark.py` many times in parallel, once per (solver, heuristic, weight, depth)
combination. `make_tables.sh` and `analysis.make_figures` rebuild every table and figure from the saved CSVs.

### Life of one solve

Here is what happens when you run
`python3 -m scripts.run_benchmark --solver ida_numba --heuristic pdb --testset data/tier1_k10.json --limit 1`:

1. `run_benchmark.build()` creates a `NumbaIDAStarSolver("pdb", time_limit=60)`. Creating it loads
   `pdb/corners.npy`, `edges_a.npy` and `edges_b.npy` fully into RAM (section 6.3).
2. `warm_up()` solves a fixed 4-move state once, so Numba compilation isn't counted in the first measured solve.
3. The first JSON item's 54-character `facelets` string goes through `from_facelets()`, which turns it into the
   40-int cubie tuple and checks that the state is reachable (section 2.5).
4. `solver.solve(state)` (in `base.py`) starts the clock and calls `_search`. IDA\* starts with
   `bound = h(start)` and runs depth-first searches. Each one prunes any node whose `g + h` exceeds the bound,
   and the bound is raised after each failed pass, until a solution is found (section 6.2).
5. `solve()` replays the returned moves on the start state. If they reach `SOLVED`, it marks the result
   `verified`, then returns a `SolveResult`.
6. `run_benchmark` writes one CSV row (status, length, nodes, time, solution string) and flushes it.

Every other solver follows the same path. Only step 4 changes.

---

## 2. The cube simulator (`cube/`)

### 2.1 State representation (`cube/cube.py`)

A cube state is a **tuple of 40 ints**. Tuples are immutable and hashable, so states can go directly into `dict`s
and `set`s. Weighted A\* and BFS depend on that.

| slice          | name | meaning                                                                    |
|----------------|------|----------------------------------------------------------------------------|
| `state[0:8]`   | cp   | corner permutation: `cp[pos]` = which corner cubie is sitting at `pos`     |
| `state[8:16]`  | co   | corner orientation of the cubie at each position: 0, 1 or 2               |
| `state[16:28]` | ep   | edge permutation: `ep[pos]` = which edge cubie is at `pos`                 |
| `state[28:40]` | eo   | edge orientation: 0 or 1                                                   |

This is the **cubie** representation. It tracks the 8 corner pieces and 12 edge pieces rather than the 54 stickers.
The centres never move, so they aren't stored. Position and cubie names follow Kociemba's convention:

```
CORNERS = URF UFL ULB UBR DFR DLF DBL DRB      (indices 0..7)
EDGES   = UR UF UL UB DR DF DL DB FR FL BL BR  (indices 0..11)
```

The solved state is `SOLVED = (0..7) + (0,)*8 + (0..11) + (0,)*12`, meaning every cubie is home with orientation 0.

### 2.2 Moves

There are 12 moves, the clockwise and counter-clockwise quarter turn of each face:

```
0 U   1 U'   2 R   3 R'   4 F   5 F'   6 D   7 D'   8 L   9 L'   10 B   11 B'
```

Two bit tricks are used everywhere: `face(m) = m // 2` (or `m >> 1`) and `inverse(m) = m ^ 1`.

Each move is itself stored as a 40-int "move cube" (`MOVE_CUBES[m]`). Applying a move is a group multiplication:

```python
def multiply(a, b):                 # apply a, then b
    cp = a[b[i]]                    # position i now holds what was at position b[i]
    co = (a's twist at b[i]) + (b's twist at i)   mod 3
    ... same for edges, mod 2
```

The `_CLOCKWISE` table gives the six clockwise turns in Kociemba's "replaced-by" form. Each counter-clockwise move is
built as `X X X`. `apply_move(state, m)` is just `multiply(state, MOVE_CUBES[m])`.

**Half turns.** We use the quarter-turn metric (QTM), so `U2` counts as two moves. `parse_moves("R U2")` returns
`[2, 0, 0]`. Solution lengths are always QTM lengths.

### 2.3 Notation helpers

- `parse_moves("R U R' U2")` turns a string into a list of move indices. It accepts both `'` and `’`.
- `format_moves([2, 0, 3])` turns a list into the string `"R U R'"`.
- `inverse_sequence(moves)` reverses the list and inverts each move.

### 2.4 Validity

`is_valid(state)` checks that a state can actually be reached by turning faces. The conditions are:
- cp is a permutation of 0..7 and ep is a permutation of 0..11
- corner twists sum to 0 mod 3, and edge flips sum to 0 mod 2
- the parity of the corner permutation equals the parity of the edge permutation

A random sticker layout passes these checks only 1 time in 12. Tier-2 test states are built to pass them.

**Parity of the distance.** Every quarter turn is a 4-cycle on the corners, which is an odd permutation. So each
move flips the corner-permutation parity (`_parity(state[0:8])`). As a result, a state's distance from solved
always has the same parity (even or odd) as its corner permutation, and so as any scramble length that produces
it. A k-move scramble can therefore have true distance k, k−2, k−4, … but never k−1. The analysis uses this twice:
`true_distance_table.py` counts parity violations as a sanity check, and `diagnose_true_distance.py` uses it to
round up a proven lower bound (section 10.12).

### 2.5 Facelets (stickers)

The test sets store states as **54-character facelet strings** in Kociemba's URFDLB order: 9 stickers of U, then
R, F, D, L, B, with each face read row by row. Solved is `"UUUUUUUUURRRRRRRRRFFF..."`.

- `to_facelets(state)` converts a state to a string. This string can go directly into the `kociemba` pip package.
- `to_facelet_colors(state)` returns the same thing as a list of ints 0..5. The neural encoding uses it.
- `from_facelets(s)` goes the other way. It raises `ValueError` if the stickers don't form a real, reachable cube.

The `_CORNER_FACELETS` / `_EDGE_FACELETS` tables record which sticker indices belong to each cubie position.

### 2.6 Scrambles (`cube/scramble.py`)

- **`random_walk(k, rng)` (Tier 1)** makes `k` random quarter turns, never undoing the previous move. It returns
  `(moves, state)`. The true optimal distance is **≤ k**, and can be less because of cancellations like `R L R'`.
  That is why the test files list `scramble_depth`, not true depth.
- **`random_state(rng)` (Tier 2)** returns a uniformly random reachable state. It shuffles corners and edges,
  swaps two edges if the parities differ, and picks random twists and flips with the last one fixed so the sums
  come out right. Random states are typically around 20 QTM moves deep (God's number in QTM is 26). That is far
  beyond what our optimal solvers can finish, so Tier 2 is meant for `kociemba` and the learned method.

Always pass an explicit `random.Random(seed)` so results are reproducible.

### 2.7 PDB coordinates (`cube/coords.py`)

A pattern database (section 5.3) needs a **perfect hash**: every abstract state maps to a unique integer in
`[0, N)`, so the database can be a flat array.

- **`corner_index(state)`** = Lehmer rank of the corner permutation (0..8!−1) × 3⁷ + the orientation of the first 7
  corners in base 3. The 8th orientation is determined by the other seven. That gives
  **8! × 3⁷ = 88,179,840** values.
- **`edge_index(state, subset)`** looks only at the 6 edge cubies in `subset`. It ranks *where* those 6 cubies are
  (12 × 11 × 10 × 9 × 8 × 7 = 665,280 options) and appends their 6 flip bits. That gives
  **665,280 × 2⁶ = 42,577,920** values.
  - `DEFAULT_EDGE_SUBSET = (0..5)` = UR UF UL UB DR DF ("edges A")
  - `SECOND_EDGE_SUBSET = (6..11)` = DL DB FR FL BL BR ("edges B")

Both coordinates map `SOLVED` to 0.

### 2.8 Neural encoding (`cube/encoding.py`)

`one_hot(state)` returns a 324-dim float32 vector: 54 stickers × 6 colours, one-hot. `one_hot_batch(states)`
returns an `(N, 324)` array. These are the reference definition of the network input. The training and search
code uses its own vectorised version (`learned/puzzle.py` and `learned/torch_puzzle.py`, section 7), and
`tests/test_learned.py` checks that it produces exactly the same vectors.

---

## 3. The solver interface (`solvers/base.py`)

Every solver subclasses `Solver` and implements a single method:

```python
def _search(self, start: State) -> Optional[List[int]]:
    """Return a move list that reaches SOLVED, or None if the search space is exhausted."""
```

The public `solve(start)` method wraps `_search` and does all the bookkeeping:

1. It resets `nodes_expanded` and starts a timer. If `time_limit` is set, it sets a deadline.
2. If `track_memory=True`, it starts `tracemalloc`.
3. It runs `_search`, and catches `SearchLimit` (timeout, node_limit, memory_limit) and `MemoryError`.
4. It **replays the returned moves on the start state** and checks that they reach `SOLVED`. This sets `verified`.
5. It returns a `SolveResult`.

```python
@dataclass
class SolveResult:
    status: str             # solved | timeout | node_limit | memory_limit | failed
    moves: List[int]
    nodes_expanded: int
    time_s: float
    peak_mem_bytes: Optional[int]   # only if track_memory
    verified: bool
    # .solved  -> status == "solved" and verified
    # .length  -> len(moves) if solved else None
```

**Budgets.** A subclass must call `self._tick()` **once per node expansion**. `_tick` increments
`nodes_expanded`, raises `SearchLimit("node_limit")` when the node cap is exceeded, and checks the clock every 1024
expansions, raising `SearchLimit("timeout")` when time is up. Because every solver counts expansions the same
way, node counts are comparable across solvers.

`status = "failed"` means `_search` returned `None`: the search ran to completion without finding a solution,
for example because BFS hit its depth cap or IDA\* went past `max_bound`.

---

## 4. Move pruning (`solvers/pruning.py`)

The cube's branching factor is 12, but many move sequences are redundant. `successors(path)` returns the moves
worth trying after `path` and **never removes an optimal solution**:

| rule | example pruned | why it's safe |
|------|----------------|---------------|
| no immediate inverse | `R R'` | it does nothing |
| opposite faces in one fixed order only | `L R` (but `R L` is kept) | opposite faces commute, so both orders reach the same state |
| a double turn is only written as `X X` | `R' R'` | `R' R'` = `R R` |
| no triple turns | `R R R` | it equals `R'`, which is shorter |

Opposite faces are those whose face index is equal mod 3: U/D (0, 3), R/L (1, 4) and F/B (2, 5). Only the
lower-numbered face may come first.

This cuts the effective branching factor from 12 to about 9.4. Both IDA\* implementations use it. Weighted A\* and
BFS don't need it, because they detect duplicate states with a hash table instead.

---

## 5. Heuristics

A heuristic is any callable `h(state) -> int`. For IDA\* to be optimal, and for Weighted A\* to keep its w-bound,
`h` must be **admissible**, meaning it never overestimates the true distance. All of ours are admissible.

### 5.1 `zero` and `misplaced_cubies` (`solvers/heuristics.py`)

- `zero` always returns 0, which turns IDA\* into iterative deepening and WA\* into uniform-cost search.
- `misplaced_cubies` counts corners that are in the wrong spot or twisted (`wc`) and edges that are wrong (`we`),
  and returns `max(ceil(wc/4), ceil(we/4))`. One quarter turn moves exactly 4 corners and 4 edges, so it can fix at
  most 4 of each. This heuristic is weak and is mainly used in unit tests.

### 5.2 `manhattan`, 3-D Manhattan distance (`solvers/heuristics.py`)

This is Korf's 1997 heuristic adapted to QTM. At import time, `_build_table` runs a tiny BFS for each cubie over
its own (position, orientation) pairs, which gives `CORNER_DIST` and `EDGE_DIST`: the number of moves one cubie
needs to get home if it were alone on the cube.

For a state, let `cd`/`ed` be those per-cubie distances and `sc`/`se` their sums. Then

```
h = max( ceil(sc/4), ceil(se/4), ceil((sc+se)/8), max(cd), max(ed) )
```

Each term is a lower bound. A move shifts 4 corners and 4 edges, and each shifted cubie gets at most 1 closer, so
the corner sum drops by at most 4 per move, the edge sum by at most 4, and the combined sum by at most 8. And no
cubie can get home faster than its own distance.

### 5.3 Pattern databases (`solvers/pdb.py`)

A PDB stores the **exact** distance to solve *part* of the cube while ignoring everything else. Solving the
whole cube also solves that part, so the exact distance for the part is a valid lower bound for the whole.

We build three databases, each a flat `uint8` array indexed by a coordinate from `cube/coords.py`:

| file | pattern | entries | size |
|------|---------|---------|------|
| `pdb/corners.npy` | all 8 corners (position + twist) | 88,179,840 | ~88 MB |
| `pdb/edges_a.npy` | edges UR UF UL UB DR DF | 42,577,920 | ~43 MB |
| `pdb/edges_b.npy` | edges DL DB FR FL BL BR | 42,577,920 | ~43 MB |

**Heuristic:** `h(s) = max(corners[ci], edges_a[ea], edges_b[eb])`. We take the max rather than the sum: the three
patterns aren't disjoint in terms of *moves* (one move affects corners and edges at the same time), so adding them
would overestimate.

**Building (`python3 -m solvers.pdb`).** Each database is filled by **breadth-first search outward from the solved
pattern**. Every move has an inverse that is also a move, so distance *from* solved equals distance *to* solved.
The naive approach (decode, apply a move, re-encode, one state at a time in Python) would take days, so the BFS is
vectorised with NumPy:

- **Corners:** the permutation and twist coordinates change independently under a move. `corner_move_tables()`
  precomputes `perm_t[40320, 12]` and `twist_t[2187, 12]`. For a whole frontier array `f`, the neighbour is
  `perm_t[f // 2187, m] * 2187 + twist_t[f % 2187, m]`, computed for all of `f` at once.
- **Edges:** `_edge_decode` turns a batch of indices into the positions and flips of the 6 tracked edges, as
  `(N, 6)` arrays. A precomputed `step[m, pos*2+ori]` table moves each one, and `_edge_encode` turns the result
  back into indices.
- At each depth: for every frontier chunk (`CHUNK = 4M` states, to cap memory) and every move, compute the
  neighbours, keep the ones still `UNSEEN` (255), and write `depth+1`. The next frontier is `flatnonzero(dist == depth)`.
- At the end, it asserts that every entry was reached, and prints the max and mean distance.

`PatternDatabaseHeuristic(directory="pdb")` loads the arrays with `mmap_mode="r"`, so the OS pages them in lazily,
and computes the max lookup in Python. The Numba IDA\* loads them fully into RAM and does the lookups in compiled code.

---

## 6. The search algorithms

### 6.1 BFS (`solvers/bfs.py`)

Plain breadth-first search with a `parent` dict, capped at `max_depth` (default 6). It is guaranteed optimal and
gives **ground truth for tests**. It runs out of memory beyond about depth 7.

`distance_counts(d)` counts how many states lie at each distance 0..d from solved. The test compares those counts
to the published QTM numbers (1, 12, 114, 1068, 10011), which checks the simulator.

### 6.2 IDA\*, Python (`solvers/ida_star.py`)

IDA\* (Korf 1985) runs a series of depth-first searches with an increasing cost bound:

```
bound = h(start)
loop:
    t = DFS(start, g=0, bound)   # prune any node with g + h > bound
    if found: return path
    bound = t                    # the smallest f that exceeded the old bound
```

- Memory use is O(depth) because nothing is stored except the current path. That is why it scales to depth 14+ where A\* can't.
- It is optimal with an admissible heuristic. Each unit-cost bound is tried in order, so the first solution found is the shortest.
- It uses `successors(path)` for pruning.
- `self.iterations` records `(bound, nodes_so_far)` after each iteration, which is useful for plots.
- `max_bound = 30` is a safety cap. Any cube can be solved in 26 QTM.

This version is easy to read and is the **reference implementation**, but it is slow (pure Python, recursive).

### 6.3 IDA\*, Numba (`solvers/ida_star_numba.py`)

This is the same algorithm, compiled to machine code with Numba. It is the version used in all the real IDA\* runs.
What's different:

- **State as a NumPy array.** The state is an `int64[40]` array instead of a tuple. `_apply`, `_solved`,
  `_corner_index`, `_edge_index` and `_heuristic` are `@njit` copies of the Python logic. `_allowed` is the same
  pruning rule as `pruning.py`.
- **Iterative, resumable DFS.** `_dfs_resume` keeps its own explicit stack: `stack[d]` is the state at depth d,
  `next_m[d]` is the next move to try there, and `path[d]` is the move taken. Numba can't read the clock from
  inside compiled code, so the DFS returns `PAUSED` every `CHUNK = 1,000,000` expansions. Python then checks the
  time and node limits and calls it again, and it resumes exactly where it stopped. It returns `FOUND`, `EXHAUSTED`
  or `PAUSED`.
- **Heuristic choice by string:** `"pdb"`, `"manhattan"`, `"pdb+manhattan"` (the max of both) or `"zero"`.
  Internally this is a `flags` array, so a single compiled function handles all of them. If `edges_b.npy` is
  missing, it falls back to corners + edges A.
- **Same node counts.** The root counts as one expansion each iteration, and each child within the bound that isn't
  the goal counts as one. This exactly matches the Python version. `run_all.sh test` checks that **length and
  `nodes_expanded` are identical** between the two implementations on 12 states, for both heuristics.
- If Numba isn't installed, `njit` becomes a no-op and the code runs as slow plain Python. That is still useful for
  checking correctness.
- `@njit(cache=True)` caches the compiled code on disk, and `run_benchmark.py` does a warm-up solve. Together they
  keep compile time out of the measurements.
- **Progress output.** `progress=SECONDS` (`run_benchmark --progress`) prints a line to stderr about every SECONDS,
  in the Python loop between `PAUSED` chunks: elapsed time, nodes, speed, the nodes done in the current bound, and
  how far that is through an estimate (the previous bound's nodes × the last growth factor). At the end of each
  bound it prints the growth factor and an estimate of the next bound's size and time. It only prints; node counts
  and results are unchanged. `results/ida_long/ida_pdb_k20_3h.log` is an example.

### 6.4 Weighted A\* (`solvers/weighted_astar.py`)

Weighted A\* (Pohl 1970) is best-first search on `f = g + w·h`.

- `w = 1` is plain A\*, which is optimal but stores every generated state.
- `w > 1` trusts the heuristic more, so it heads for the goal greedily and expands far fewer nodes. With an
  admissible `h`, the solution is guaranteed to be **≤ w × optimal**.

Implementation details:
- `open_heap` holds tuples `(f, -g, tiebreak, state)`. On equal `f` it prefers the **larger g**, i.e. deeper nodes
  that are closer to finishing. The `itertools.count()` tiebreak keeps the heap from ever comparing states.
- `g` (dict) holds the best known cost to each state. `parent` (dict) records how we got there, for rebuilding the path.
- **Lazy deletion.** When a state is pushed again with a better `g`, the old heap entry stays. When an entry is
  popped and its `g` is worse than `g[s]`, it is skipped.
- It checks for the goal **when a node is popped** (not when it's generated). That is required for the w-bound guarantee.
- It calls `_tick()` per expansion, and generates all 12 children (no move pruning, since duplicates are caught by `g`).
- **Memory cap.** If more than `max_stored = 5,000,000` states (`run_benchmark --max-stored`) have been seen, it raises `memory_limit`. This
  stands in for "A\* ran out of memory" without actually crashing the machine. You'll see this status for low `w`
  on deep states.

---

## 7. The learned heuristic (`learned/`)

This package trains a network `h_θ(s)` that estimates the distance to solved, then uses it in batched search.
It follows DeepCubeA (Agostinelli et al. 2019), scaled down. [learned/README.md](../learned/README.md) has the
command order and training settings. This section explains how the pieces work.

Only `model.py`, `train.py`, `heuristic.py` and `torch_puzzle.py` import torch. Everything else (the puzzle,
the search, the tests in `tests/test_learned.py`) runs without it.

### 7.1 Vectorised puzzle (`puzzle.py`, `tables.py`, `torch_puzzle.py`)

Training needs millions of states per minute, so the tuple simulator is too slow. `puzzle.py` holds states as
`int8` arrays of shape `(N, D)` and applies a move to all of them at once:

```
child = (state[:, P[m]] + A[m]) mod (3 for corner twists, 2 for edge flips)
```

`P` and `A` are built from `cube.cube.MOVE_CUBES`, so the result is exactly `multiply(state, MOVE_CUBES[m])`.
`children(states)` returns all 12 children as `(N, 12, D)`. `random_walks(n, max_len, rng)` makes scrambles with
lengths uniform in `[1, max_len]`, and `encode(states)` gives the 324-dim one-hot input.

Two puzzles share this interface:
- `Cube3`: the 3×3, D = 40, the same layout as `cube/cube.py`.
- `Cube2`: the 2×2 (corners only), D = 16, with only U, R, F moves so the DBL corner stays fixed. It has
  3,674,160 states, and `cube2_bfs.py` computes the exact distance of every one (~10 s, an 88 MB table in
  `learned/data/cube2_dist.npy`). It is the check that training works before spending GPU time on the 3×3.

`tables.py` turns the moves and the sticker encoding into plain index arrays, and `torch_puzzle.py` runs the same
gathers and modulos on the GPU. Walks, children and encodings are all generated on the device, so nothing moves
from CPU to GPU during training. (There is no automated test of the GPU version any more; `tests/test_learned.py`
checks the NumPy puzzle against the tuple simulator.)

### 7.2 Network (`model.py`)

`CostToGo` is a residual MLP: 324 → `hidden` → `width`, then `blocks` residual blocks (two linear layers with batch
norm each), then one linear output. The final 3×3 network uses hidden 2000, width 1000 and 4 blocks.
`pick_device("auto")` picks CUDA, then Apple MPS, then CPU. `load_checkpoint` rebuilds the network from the
`cfg` stored in the checkpoint, so the architecture never has to be given again.

### 7.3 Training (`train.py`)

Approximate value iteration with a frozen target network `h'`. Each iteration:

1. Sample a fresh batch of 10,000 states by random walks of length 1..30 from solved.
2. Compute the target `y(s) = min over moves a of [1 + h'(T(s, a))]`, with `h'(solved) = 0` and `y = 0` when `s`
   is itself solved. This is the Bellman equation for unit-cost moves.
3. Take one Adam step on `MSE(h_θ(s), y)`. The learning rate decays by 0.9999993 each iteration.
4. Copy `θ` into the target network (a "sync") when the mean loss of the last 100 iterations is below
   `--sync-loss` (0.06), but no sooner than 500 and no later than `--update-every` iterations after the last sync.

Targets can only grow by about one move per sync, because `h'` starts at 0 everywhere. Syncing as soon as the
loss is low (instead of on a fixed schedule) makes early training several times faster.

Every `--eval-every` iterations it logs, to `log.csv`, the error against the IDA\*-labelled validation states
(`--val`, made by `make_val.py`): MAE, bias, the share overestimated at all, and the share overestimated by at
least one move (`eval_over1_frac`, the error that matters most for search). It also logs the mean prediction on
fixed walks of length 10..30. If the deep lengths stop rising, the network has stopped telling deep states apart,
whatever the MAE says.

Checkpoints go to `--out` (default `checkpoints/<puzzle>/`): `latest.pt` every 1,000 iterations and
`iter_<n>.pt` every 10,000. `--resume` continues from `latest.pt`, including the RNG, the optimiser and the
architecture. The final network was trained on a Colab GPU and frozen at **iteration 70,000**
(`checkpoints/cube3/iter_70000.pt`). Its config and full log are in `results/training/`. Two variants were
trained later and compared with it (section 7.8).

### 7.4 Checkpoint checks (`make_val.py`, `walk_check.py`, `check_deep.py`)

These are for choosing and sanity-checking a checkpoint, and they never touch the evaluation test sets:
- `make_val.py` writes `learned/data/val_cube3.json`: 300 walks of length 1..14 from seed 3,000,017, labelled with
  Numba IDA\*+PDB.
- `walk_check.py` compares checkpoints by their mean prediction per walk length (seed 5,000,011).
- `check_deep.py` compares the network with the PDB on deep walks (seed 4,000,037). The PDB never overestimates,
  so wherever the network is *below* the PDB it is certainly underestimating.

### 7.5 Using the network (`heuristic.py`)

`NeuralHeuristic(checkpoint)` loads the network and exposes:
- `batch(states)`: an `(N, D)` int8 array in, an `(N,)` float array out. This is the fast path. Outputs are
  clamped at 0, and solved states always get 0.
- `h(state_tuple)`: one state at a time, so the classical solvers could use it too. This is slow.

It counts `calls` (states scored) and `seconds` (time inside `batch`). `run_benchmark` records both per state as
`nn_states` and `nn_seconds`, which is how the report separates network time from search overhead.

### 7.6 Batched search (`search.py`)

Calling the network once per node would be far too slow, so both searches score many states per call. They are
`Solver` subclasses, so they get the same time and node limits, `SolveResult` and solution replay as every other
method (section 3). The heuristic can be any object with a `batch` method, so the tests use lookup tables.

**`BatchWeightedAStar`** (DeepCubeA's batch-weighted A\*), `f = g + w·h`:
- Each step pops up to `batch_size` (1000) best open nodes, generates all their children, and scores every new
  child in **one** `batch` call.
- With the default `goal_test="generate"` it stops as soon as a solved child appears. That is cheaper, but it gives
  up the "check on pop" rule that Weighted A\*'s bound depends on. The bound does not hold anyway, since `h` is not
  admissible.
- With `batch_size=1` and `goal_test="pop"` it is ordinary Weighted A\*, the same rule as
  `solvers/weighted_astar.py`. A test checks that this matches it. The Tier 1 "neural w = 1 batch 1" run uses
  batch 1 to compare node counts with PDB A\* and IDA\*.
- It has the same lazy deletion, larger-g tie-break and `max_stored` memory cap (5M states, `memory_limit`) as the
  classical Weighted A\*.

**`BeamSearch`** keeps the `width` (1000) children with the lowest `h` at each depth and drops states it has seen
before. It is fast and uses bounded memory, but it is incomplete: `failed` means the beam ran out of new states or
reached `max_depth = 60`. There is no bound on solution length.

### 7.7 Final evaluation (`evaluate.py`)

`learned.evaluate --checkpoint CK --tier T --also pdb manhattan` compares each heuristic with the true distance
on every labelled state of a tier: mean h, MAE, the share overestimated, and the share overestimated by at least
one move, per true distance. It writes `results/tables/heuristic_error_<tier>.csv`. Because it reads the test
sets, it is final evaluation only, not for picking checkpoints.

### 7.8 Variant networks and the comparison (`analysis/compare_models.py`, `analysis/target_bias.py`)

After run 1 was frozen, two variants were trained on Colab, each changing one thing:

| run | checkpoint | change from run 1 |
|-----|------------|-------------------|
| 1 | `checkpoints/cube3/` | (walks 1..30, sync when loss < 0.06, at most 2,500 iterations apart) |
| 2 | `checkpoints/cube3_walk50/` | walks 1..50 and a fixed sync every 1,000 (`--max-walk 50 --no-sync-loss --update-every 1000`) |
| 3 | `checkpoints/cube3_sync500/` | fixed sync every 500 (`--no-sync-loss --update-every 500`) |

To keep the choice honest, the switching rule was committed **before** each comparison
(`results/neural_dev/compare/DECISION_RULE.txt`, `DECISION_RULE_run3.txt`): switch only if, on the 30 dev states,
the new run at w = 2 solves at least as many states with a shorter median length, and at w = 1.5 solves at least
as many. The runs are in `results/neural_dev/compare/run{1,2,3}/` (BWA\* w = 1.5, 2 and beam 1000, same file names
in each folder).

`python3 -m analysis.compare_models A B --names a b --testset data/dev_random.json` matches the CSVs by file name
and, per setting, reports solved counts, failures by cause, median length (QTM and HTM) and time, and on states
both solved how often B was shorter, equal or longer. It writes `B/compare_vs_<a>.csv`. Both variants tied run 1 on
median length at w = 2 (23), so by the rule run 1 was kept.

`python3 -m analysis.target_bias [--checkpoint CK] [--out DIR]` looks at why the network underestimates deep
states. On labelled Tier 1 states it compares the true distance with (a) the network's prediction and (b) the
training target `1 + min over the 12 neighbours`. A negative `target_minus_pred` means the minimum is turning noise
in the estimates into downward bias. It writes `DIR/target_bias.csv` (default `results/tables/`; the variants'
tables are in `results/training/run{2,3}/`). It reads the test sets, so like `evaluate.py` it is analysis, not a
way to choose checkpoints.

---

## 8. Test sets and labels

These are committed in `data/`. All evaluation sets (Tier 1, Tier 1b, Tier 2 and the dev set) are generated by
`scripts/make_testsets.py` from fixed seeds and are reproduced exactly; regenerating all 11 files into another
folder gives identical ids and facelets. The labels (optimal lengths, Kociemba references) are added afterwards by
separate scripts (`analysis/label_tier1.py`, `analysis/label_tier2.py`), and regenerating a file in place wipes them.

The evaluation seed is `EVAL_SEED = 20261129`, and each file gets its own RNG seeded with a string like
`"20261129-tier1-10"`. Adding a depth therefore never changes the other files.

- **Tier 1:** `data/tier1_k{6,8,10,12,14}.json`, 500 random-walk states per depth.
  ```json
  {"id": "tier1_k6_000", "scramble_depth": 6, "scramble": "F B B B L U",
   "facelets": "BBBLULLUL...", "optimal_length": 4}
  ```
  `optimal_length` is filled in by `analysis/label_tier1.py` from the IDA\*+PDB results (section 10.6). All 2,500
  Tier-1 states are labelled. The scramble depth is only an upper bound: the example above has optimal length 4,
  because `B B B` is really just `B'`.
- **Tier 1b:** `data/tier1b_k{18,20,22,24}.json`, 200 random-walk states per depth, created with
  `python3 -m scripts.make_testsets --depths 18 20 22 24 --n 200 --tag tier1b`. These sit between Tier 1 and
  fully random states, to see where each method stops coping. Only the states IDA\*+PDB solved within 300 s are
  labelled: 53, 20, 15 and 4 of 200. The rest stay `null`. A tag other than `tier1` skips writing Tier 2, so this
  command never overwrites `tier2.json`. The reported Tier 1b runs use the first 100 states per depth.
- **Tier 2:** `data/tier2.json`, 100 uniformly random states. `analysis/label_tier2.py` adds Kociemba two-phase
  references: `kociemba_solution`, `kociemba_htm`, `kociemba_qtm` and `kociemba_s` (solve time). Each Kociemba
  solution is replayed on our simulator before it is stored. These are **reference lengths, not optimal**. Kociemba
  minimises half turns (HTM), so it is compared with our solutions in both metrics (section 10.9). `--tighten N`
  keeps re-solving with a lower `max_depth` to find shorter solutions, down to N HTM.
- **Dev set:** `data/dev_random.json`, 30 uniformly random states from `python3 -m scripts.make_testsets --dev`
  (`DEV_SEED = 5_000_011`), labelled with `label_tier2 --path data/dev_random.json`. It was used to choose the neural search
  settings (weight, batch size, beam width) with `learned/quick_search_test.py`. Doing that on Tier 2 would tune
  on the test set.

The learned code uses its own seeds: training 1,000,003, training evaluation 2,000,003, validation 3,000,017, and
the checkpoint checks 4,000,037 and 5,000,011. None of them overlap the evaluation seed.

---

## 9. Running benchmarks

### 9.1 `scripts/run_benchmark.py` (one configuration)

1. It loads the test-set JSON and keeps the first `--limit` items.
2. `build(args)` constructs the solver and heuristic from `--solver`/`--heuristic`/`--weight`. It rejects
   combinations that don't exist, such as `pdb+manhattan` outside Numba. For `neural_wastar` and `neural_beam` it
   loads `NeuralHeuristic(--checkpoint)` and builds `BatchWeightedAStar` or `BeamSearch`. `--heuristic` is ignored
   for those, and torch is only imported then.
3. `warm_up()` solves one easy 4-move state, so Numba compilation, PDB loading and moving the network to the GPU
   don't count toward instance #1.
4. For each instance, it calls `from_facelets` and then `solver.solve()`, and **appends** a row to the `--out` CSV,
   flushing after every row so a killed run keeps the rows it finished.

CSV columns:

```
run_id, solver, heuristic, weight, instance, scramble_depth, status, verified, length,
optimal_length, nodes_expanded, time_s, peak_mem_bytes, solution
```

Neural runs add `checkpoint, batch_size, beam_width, nn_states, nn_seconds`. Their `solver` is `batch_wastar` or
`beam` and their `heuristic` is `neural`. Because the columns differ, classical and neural runs need separate
files. `run_benchmark` reads the header of an existing `--out` file and stops if it doesn't match, rather than
appending shifted values.

`run_id` is a timestamp, which lets you tell runs apart in an appended file. `length` and `solution` are blank
unless the instance was solved and verified.

### 9.2 `scripts/run_all.sh` (the classical grid)

```bash
bash scripts/run_all.sh test     # -> results/selftest/   (must pass before "full")
bash scripts/run_all.sh pilot    # -> results/pilot/      (20 states/job, to estimate time)
bash scripts/run_all.sh full     # -> results/full/       (500 / 100 states/job)
```

- **Checks:** it refuses to run unless all three `pdb/*.npy` files exist, and unless each requested
  `data/${TIER}_k$k.json` exists.
- **test mode** runs (1) the unit tests, (2) the Numba-vs-Python IDA\* equality check, and (3) a 3-state run of
  IDA\*+PDB at k = 6/10/14 and WA\*+PDB w=2 at k = 8. It then writes `results/selftest/PASSED`.
- **pilot/full mode** writes one line per CSV into two job lists, `$OUT/jobs.txt` (IDA\*) and
  `$OUT/jobs_wastar.txt` (Weighted A\*):

  | jobs | depths | states (full) |
  |------|--------|---------------|
  | IDA\* (Numba) + PDB | 6, 8, 10, 12, 14 | 500 |
  | WA\* + PDB, w ∈ {1, 1.5, 2, 3, 5} | 6, 8, 10, 12, 14 | 500 |
  | IDA\* (Numba) + Manhattan | 6, 8, 10, 12 | 100 |
  | WA\* + Manhattan, w ∈ {1, 2, 5} | 6, 8, 10, 12 | 100 |

  That is 46 jobs, all with a **300 s limit per state**.
- **Two pools.** A Weighted A\* job can hold 5M states (~4 GB), and an IDA\* job needs almost nothing. The two
  lists run at the same time with `xargs -P`, and the Weighted A\* pool is capped at `WJOBS` (default: as many
  4 GB jobs as fit in 70% of RAM). The remaining `JOBS` (default: the Mac's performance-core count) go to IDA\*.
  BLAS/Numba threads are pinned to 1 so processes don't fight over cores. Numba is warmed up once before the pools
  start.
- Each finished job leaves `$OUT/logs/<name>.done`. **Re-running skips finished jobs**, so after a crash you can
  just run it again. An unfinished job restarts with a fresh CSV. Per-job output is in `$OUT/logs/<name>.log`.

Output is one CSV per job: `results/full/ida_pdb_k14.csv`, `results/full/wastar_pdb_w2_k8.csv`, and so on.

**Overriding the grid.** Environment variables change what pilot/full mode runs:

| variable  | default          | effect |
|-----------|------------------|--------|
| `TIER`    | `tier1`          | which test-set prefix to read (`data/${TIER}_k$k.json`). Any value other than `tier1` writes to `results/${TIER}_$MODE/` so it never mixes with the Tier-1 results |
| `DEPTHS`  | `14 12 10 8 6`   | which depths to run, in this order (deepest first) |
| `WEIGHTS` | `1 1.5 2 3 5`    | WA\*+PDB weights. The Manhattan weights stay fixed at 1, 2, 5 |
| `N`       | mode default     | states per job, always capped at the test-set size |
| `WJOBS`   | from RAM         | Weighted A\* jobs at once |

The Manhattan jobs only run when k ≤ 12, so a tier1b run contains only PDB jobs. The Tier 1b runs were made in
several passes (pilot, full, and a stopped k = 22/24 run, all now in `results/archive/`). `results/tier1b/` holds
the first 100 states per depth from those passes, and `results/tier1b/SOURCES.txt` says which pass each file came
from. That consolidated folder is what every Tier 1b analysis reads.

### 9.3 Neural and Tier 2 runs

These were run one at a time with `run_benchmark` directly, not with `run_all.sh`: the network uses the GPU, and
they were kept serial so their times aren't affected by other jobs (an earlier Tier 2 run made while other jobs
were running is in `results/archive/tier2_neural_contended/`; its median times were 4–7% higher).
All used `checkpoints/cube3/iter_70000.pt`, the first 100 states per depth, and `--time-limit 300`:

| folder | runs |
|--------|------|
| `results/tier1_neural/` | BWA\* w = 1.5 and 2 (batch 1000), beam 1000, and BWA\* w = 1 batch 1 (for node counts) |
| `results/tier1b_neural/` | BWA\* w = 1.5 and 2, beam 1000 |
| `results/tier2/` | IDA\*+PDB, WA\*+PDB w = 5 and 10, BWA\* w = 1.5 and 2, beam 1000 |

`results/neural_dev/` holds the exploratory `quick_search_test.py` runs used to choose these settings. They are
not final results. `results/neural_dev/compare/` holds the network comparison (section 7.8).

**Extended IDA\* run.** `results/ida_long/` has a one-off `run_benchmark --solver ida_numba --heuristic pdb
--time-limit 10800 --progress 60` run on four k = 20 states (`ida_long_k20.json`). `bounds_k20.csv` combines the
proven IDA\* lower bounds with the shortest solution any method found: two states become exactly 20, one is 18
(IDA\* solved it), and one is between 20 and 22. These labels are not written back into `data/tier1b_k20.json`.

### 9.4 Timing, memory and environment

`scripts/timing_reps.sh`: in the parallel run, jobs compete for memory bandwidth and caches, so the wall times are
a bit noisy. This script re-runs a subset **one job at a time**, 5 times: IDA\*+PDB, and WA\*+PDB with w = 1, 2, 5,
at k = 6, 10, 14, on the first 20 states. Output goes to `results/timing/rep{1..5}/`. Each rep deletes its CSVs
before writing, so re-running a rep replaces it instead of appending. Use these runs for timing claims and the
full run for node counts and solve rates.

`scripts/memory_subset.sh` runs the same subset once with `--track-memory` and writes `results/memory/` plus a
`summary.csv` of peak MB per configuration. Use it only for memory: tracemalloc slows search 2× or more. For
Weighted A\*, tracemalloc sees the open and closed lists, so it measures the real growth. The Numba IDA\* allocates
outside Python, so its number is close to 0. That is fine, since IDA\* only needs O(depth) memory; the PDBs are a
one-time cost, logged in `results/pdb_build.log`.

`scripts/record_env.sh` writes `results/ENVIRONMENT.txt`, which records the date, Mac model, CPU, performance/total
cores, RAM, macOS and Python versions, numpy/pandas/numba versions, the git commit, and how many files were
uncommitted. It also records the experiment constants (`time_limit_s: 300`, `max_stored: 5000000`). It also runs
`pip freeze > results/requirements-frozen.txt`. It uses `sysctl` and `sw_vers`, so it only works on macOS. The
`parallel_jobs` line is a placeholder, so fill in the `JOBS`/`WJOBS` values you actually used.

### 9.5 `scripts/make_tables.sh` (rebuild every table)

This runs no searches. It reads the saved CSVs and writes every table the report uses, in five steps:

1. `check_results` on Tier 1, Tier 1b, Tier 2 and both neural folders (every count should be 0).
2. Classical: true distances, `wastar_summary`, `coverage_vs_astar` on Tier 1 and Tier 1b, `wastar_vs_ida`.
3. `timing_summary`.
4. `neural_summary` for Tier 1 and Tier 1b, and `tier2_summary`.
5. `learned.evaluate` on Tier 1 and Tier 1b and `path_diagnostic` on `tier1_k14_013`. This step needs torch and the
   checkpoint (`CK=...` overrides the path) and is skipped without them.

Save its output with `| tee results/tables/make_tables.log`. Then `python3 -m analysis.make_figures` makes the figures.

---

## 10. Analysis (`analysis/`)

All of these use pandas. Run them as modules from the repo root (`python3 -m analysis.<name>`) so that
`from analysis.results_lib import ...` resolves. Where a script takes `--tier`, the default result folders come
from `results_lib.DEFAULT_FOLDERS` (`tier1` → `results/full`, `tier1b` → `results/tier1b`), and `--folders`
overrides them.

| script | input | output |
|--------|-------|--------|
| `check_results [--tier T] [--folders ...]` | result folders + `data/<T>_k*.json` + `pdb/` | printed counts (all should be 0) |
| `true_distance_table [--tier T]` | `data/<T>_k*.json` labels | `results/tables/true_distance_<T>.csv` + `_summary.csv` |
| `wastar_summary` | `results/full` | `results/tables/wastar_summary.csv` |
| `coverage_vs_astar [FOLDER] [--detail]` | any results folder | `results/tables/coverage_<folder>.csv` |
| `wastar_vs_ida FOLDER [--weights ...]` | any results folder | printed crosstabs |
| `timing_summary` | `results/timing/rep*` + `results/full` | `results/timing/summary.csv`, `same_states.csv` |
| `neural_summary --tier T` | classical folder + `results/<T>_neural` | `results/tables/<T>_neural_{solved,optimal,failures,time,nodes}.csv` |
| `tier2_summary` | `results/tier2` + `data/tier2.json` | `results/tables/tier2_{summary,vs_optimal,vs_w10}.csv` |
| `path_diagnostic --instance ID` | IDA\* solution + network + `pdb/` | `results/tables/path_<id>.csv` |
| `compare_models A B [--names a b] [--testset F]` | two folders of neural CSVs | `B/compare_vs_<a>.csv` |
| `target_bias [--checkpoint CK] [--out DIR]` | network + `data/tier1_k*.json` labels | `DIR/target_bias.csv` |
| `make_figures [--only ...]` | results + `results/tables/` | `results/figures/*.png`, `*.pdf` |
| `label_tier1 [--tier T] [--folders ...]` | result folders | rewrites `data/<T>_k*.json` |
| `label_tier2 [--tighten N] [--path FILE]` | `kociemba` | rewrites `data/tier2.json` (or `FILE`) |
| `diagnosis.diagnose_wastar [FOLDER]` | results folder + `pdb/` | printed curves + `results/diagnose_<id>.png` |
| `diagnosis.diagnose_true_distance` | one instance + `pdb/` | `results/diagnostics/diag_<id>_w<w>.csv` |

### 10.1 `results_lib.py` (shared helpers)

- `KEY = ["solver", "heuristic", "weight", "instance"]` identifies one (configuration, state) pair.
  `key_cols(df)` adds `checkpoint`, `batch_size` and `beam_width` when the frame has them, so neural runs with
  different settings stay apart.
- `load(folders="results/full", dedupe=True)` takes one folder or a list, concatenates every CSV, and skips empty
  CSVs with a warning. It blanks `weight` for everything except classical and neural Weighted A\*. With
  `dedupe=True` it sorts by `run_id` and drops duplicates on `key_cols`, keeping the last, so a re-run instance
  replaces the old row. It exits with a message if no CSV has data.
- `optimal(df)` returns a Series named `opt`, mapping `instance -> true optimal length`, from verified,
  solved IDA\*+PDB rows (Python or Numba). This is the ground truth that every other script compares against.
- `method_label(df)` gives one readable name per configuration, such as `weighted_astar pdb w=2` or
  `batch_wastar neural w=2 batch=1000`. Every summary table and figure uses these names.
- `metric_lengths(solution)` returns the (QTM, HTM) length of a move string. It first merges consecutive moves on
  the same axis (they commute, so `R L R` = `R2 L`), so a solution isn't charged for moves that cancel.

### 10.2 `check_results.py` (sanity report)

It prints these counts for the chosen tier and folders:
1. **duplicate rows within a folder**, measured *before* deduping. This only shows how many instances were
   re-run, not a bug.
2. **solved but not verified**: a solver claimed success, but the replay didn't reach `SOLVED`.
3. **w=1 not optimal**: plain A\* must match the IDA\* length exactly.
4. **bound violations**: a WA\* solution longer than `w × optimal`.
5. **IDA\* Manhattan vs PDB length mismatches**: two optimal solvers that disagree.
6. **heuristic above optimal**: it recomputes `manhattan(s)` and the PDB value for every state with a known
   optimum and counts the cases where either is greater (an admissibility violation).
7. **parity violations**: optimal length and scramble depth differ in parity (section 2.4).
8. **JSON labels that disagree with results**: `optimal_length` in `data/` doesn't match `optimal()`.

**Counts 2–8 must be 0.** A non-zero value means there's a bug. All are 0 on Tier 1 (2,500 states with known
optimum), Tier 1b (81), Tier 2 and both neural folders; see `results/tables/make_tables.log`. Checks 3–6 only
apply where the folder has IDA\*+PDB and classical WA\* rows, so on the neural folders they check nothing.

### 10.3 `wastar_summary.py`

This script joins every WA\* row to `optimal()` and groups by (heuristic, scramble depth, weight). For each group it reports:
- `n_solved`
- `median_ratio` and `p90_ratio`: nodes expanded divided by nodes expanded at w = 1 **on the same instance**.
  Only instances that w = 1 also solved are included, so the ratio is always well-defined.
- `mean_gap`: mean of `length / optimal`. 1.0 means every solution was optimal.
- one column per status (`solved`, `timeout`, `memory_limit`, …): the fraction of all runs in the group.

It writes the table to `results/tables/wastar_summary.csv`. It runs on import and always reads `results/full`.

### 10.4 `coverage_vs_astar.py` and `wastar_vs_ida.py`

`coverage_vs_astar` asks: *does a higher weight ever solve a state that A\* (w = 1) couldn't?* For each
(heuristic, depth), it pivots the statuses into an instance × weight table, then compares each w > 1 against
w = 1 on the states run at both weights:

| cell | meaning |
|------|---------|
| `gained` | w = 1 failed, this weight solved. This is the cell that matters |
| `lost` | w = 1 solved, this weight failed |
| `both` / `neither` | the same result at both weights |

It prints the table and the total `gained`. With `--detail` it also prints the full status crosstabs
(for example how many `memory_limit` at w = 1 became `solved` at w = 5). The table is saved to
`results/tables/coverage_<folder name>.csv`.

`wastar_vs_ida FOLDER` crosses each weight's statuses with IDA\*'s per state, lists the states Weighted A\*
solved but IDA\* didn't (with `length / k`), and summarises solution length by depth and weight. This is the
Tier 1b question: past where IDA\* times out, does a high weight still find *some* solution, and how long is it?

### 10.5 `true_distance_table.py`

This script reads the `optimal_length` labels straight from `data/<tier>_k*.json`, with no results CSVs needed,
and prints:
- a crosstab of scramble depth k (rows) × true optimal distance (columns), with totals
- per depth: the mean true distance, the fraction of states that are shorter than k, and how many are unlabeled
- **parity violations**: states whose distance and k differ in parity. By section 2.4 this must be 0.

For Tier 1b, only the states IDA\* solved are labelled, so its distribution is biased toward the easier states.

### 10.6 `label_tier1.py` and `label_tier2.py`

`label_tier1 [--tier T] [--folders ...]` writes `optimal()` into `optimal_length` in each `data/<T>_k*.json`.
Unsolved states stay `null`. It writes no backup (git has the originals), and it stops if an existing label
disagrees with the results. Both Tier 1 and Tier 1b are labelled already, so re-run it only if the IDA\* results
change.

`label_tier2` runs Kociemba on each state, replays the solution on our simulator, and stores its HTM and QTM
lengths (section 8). `--path data/dev_random.json` labels the dev set the same way.

### 10.7 `timing_summary.py`

This reads the five serial repeats. For each configuration it uses only the states solved in every repeat and
reports `median_s` (median over states of each state's median time), `rep_spread` (how far the per-repeat medians
moved), `state_cv` (how reproducible a single solve is) and `vs_full` (how much slower the same states were in
the parallel `results/full` run). It saves `results/timing/summary.csv`.

`same_states()` then compares the Weighted A\* weights **on exactly the same states**: per depth, the states every
weight solved in every repeat. That matters because a higher weight solves different states, so comparing each
weight's median over its own solved states would mix easy and hard states. It also lists how many runs failed and
why, and `vs_w1`, the time relative to w = 1. It saves `results/timing/same_states.csv`.

### 10.8 `neural_summary.py`

`--tier tier1|tier1b` puts the neural runs next to the classical ones, restricted to the states the neural runs
used (the first 100 per depth). The optimal length comes from `optimal()`, falling back to the JSON label. It
saves `results/tables/<tier>_neural_*.csv`:
- `solved`: states solved per method and depth
- `optimal`: neural only, the share of solved states with an optimal length, and the mean and max gap. For
  Tier 1b this covers only the states with a known optimum, i.e. the easier ones.
- `failures`: neural failures by cause (`memory_limit`, `timeout`, or `failed` = the beam found nothing)
- `time`: neural median seconds per solved state
- `nodes` (Tier 1 only): median nodes expanded by neural A\* (w = 1, batch 1), PDB A\* and IDA\* on the states all
  three solved, which shows how much the network's guidance saves over the PDB

### 10.9 `tier2_summary.py`

Tier 2 has no optimal lengths, so every method is compared with Kociemba. Lengths are recomputed with
`metric_lengths` in both QTM and HTM, since Kociemba keeps its solutions short in half turns. Each method's
comparison only uses the states *it* solved, against Kociemba on those same states, so medians of different
methods cover different states and aren't compared with each other. It saves:
- `tier2_summary.csv`: per method, solved, failures by cause, median lengths and ratio to Kociemba in both
  metrics, how many solutions were shorter / equal / longer than Kociemba's, median time, and `nn_share` (the
  share of time spent in the network)
- `tier2_vs_optimal.csv`: neural lengths on the few states IDA\* solved optimally
- `tier2_vs_w10.csv`: neural vs WA\* w = 10 on the states both solved

### 10.10 `path_diagnostic.py`

`--instance ID` takes the verified IDA\*+PDB solution for that state (from `results/full`, `results/tier1b` or
`results/tier2`), walks it move by move, and at each state prints the true remaining distance, the network's
prediction and the PDB's. A network value more than half a move above the truth is marked `OVER`. An overestimate
on the optimal path makes A\* prefer other paths, which is how an inadmissible heuristic loses optimality.
It saves `results/tables/path_<id>.csv`. The report uses `tier1_k14_013`.

### 10.11 `make_figures.py`

Every figure in the report, from saved results and the tables above, as PNG and PDF in `results/figures/`.
`--only NAME ...` makes a subset. A figure whose inputs are missing is skipped with a message. Each method has one
fixed colour, marker and label (`STYLE`), keyed by `method_label`, so it looks the same in every figure.

| name | shows |
|------|-------|
| `solve_rate` | share solved vs depth across Tier 1 → Tier 1b → Tier 2, every method (the main figure) |
| `nodes` | median nodes expanded vs depth on Tier 1: neural A\*, PDB A\*, IDA\* |
| `heuristic` | predicted vs true distance for the network, PDB and Manhattan; network overestimates |
| `tier2_tradeoff` | Tier 2 solution length vs time per method, QTM and HTM, with Kociemba's line |
| `weights` | Weighted A\* on Tier 1: solve rate, length / optimal, and same-state time vs w |
| `optimality` | neural: share of solved states with an optimal solution, by depth |
| `learning_curve` | training loss, evaluation error and target values vs iteration (70,000 marked) |
| `path` | heuristic values along the optimal solution of `tier1_k14_013` |

### 10.12 Diagnosis: why does Weighted A\* hit the memory limit? (`analysis/diagnosis/`)

At higher weights, WA\* sometimes reports `memory_limit` on states that plain A\* solves. These two scripts
look at what goes wrong. Unlike everything above, they run new searches.

**`diagnose_wastar.py [FOLDER]`** picks the first PDB instance that was `solved` at w = 1 but hit
`memory_limit` at w = 5. It reruns WA\* at both weights with `max_stored = 2,000,000`. It wraps the PDB heuristic
so that it logs the h value of every generated state, and then prints:
- the status, length, number expanded and number generated
- the **lowest h seen so far** at 0 %, 10 %, …, 100 % of generation. A curve that stops falling means the search
  is stuck on a plateau.
- a histogram of the generated h values

It also saves the two "lowest h so far" curves, on a log x-axis, to `results/diagnose_<instance>.png` (this
needs matplotlib). It needs w = 1 and w = 5 runs in the folder, and it reads the state from `data/tier1_k<k>.json`.

**`diagnose_true_distance.py [--instance ID] [--weight W] [--max-stored N] [--timeout S]`** checks whether
the states WA\* considers promising are actually close to solved:
1. **Phase 1** runs WA\* on the instance (defaults: `tier1_k12_000`, w = 5, `max_stored = 2,000,000`). It
   records the *first* state generated at each new lowest PDB value (h = 9, 8, 7, …), along with how many states
   had been generated by then. The results are cached in `results/diagnostics/diag_<id>_w<w>_states.json`, so a
   re-run skips this phase.
2. **Phase 2** solves each recorded state optimally with Numba IDA\*+PDB. Each solve runs in its own process
   (`multiprocessing`) with a hard `--timeout` (default 300 s), so one deep state can never hang the script.
   The solver gets a soft limit 20 s shorter, so it can usually stop cleanly and report how far it got.
   - If the state is solved, the result is its exact true distance.
   - If it isn't, the last fully searched IDA\* bound *b* proves the distance is greater than *b*. Using the
     parity rule (section 2.4), that becomes the next value above *b* with the right parity, which is reported
     as `proven_at_least`.
   - `killed` means the hard timeout fired, and `crashed` means the child process returned nothing.

The CSV columns are `h, generated, true_distance, proven_at_least, status, nodes_expanded, seconds`. The
run on `tier1_k12_000` at w = 5 (`results/diagnostics/diag_tier1_k12_000_w5.csv`, from an older version of the
script without the `proven_at_least` column) shows the pattern this tool was
built to catch. The states WA\* found at h = 9, 8, 7 have true distances 12, 14, 16, and the ones at h ≤ 6 didn't
finish within 300 s. The PDB value keeps falling while the true distance *rises*. A low PDB value is not the same
as being close to solved, so a high weight pulls WA\* toward states that are further from the goal.

---

## 11. Tests

```bash
python3 -m unittest discover -s tests -t .     # 33 tests, ~10 s
```

**`tests/test_cube.py`** checks the simulator:
- move followed by its inverse is the identity, X⁴ is the identity, and every move changes the solved state
- known group facts: order of `R U R' U'` is 6, order of `R U` is 105
- QTM distance counts at depths 0–4 equal 1/12/114/1068/10011. If any move were defined wrong, this would almost certainly fail.
- random walks stay valid and never contain an immediate reversal
- sticker checks: after `U`, F's top row shows R's colour, and after `R`, U's right column shows F's colour
- facelet round-trip on 200 random states, 9 stickers of each colour, one-hot shape and sum
- coordinates: solved maps to 0, indices stay in range, and two states get the same index exactly when they have the same projected pattern

**`tests/test_solvers.py`** checks the solvers on 20 shallow states (depths 1–5):
- an already-solved input returns `[]` for every solver
- IDA\* lengths equal BFS lengths (optimality)
- WA\* length ≤ w × optimal for w ∈ {1, 1.5, 2, 3, 5}, with w = 1 exactly optimal
- the heuristic never exceeds the BFS distance (admissibility)
- a node limit produces `status == "node_limit"`

**`tests/test_learned.py`** checks the learned code without torch:
- the vectorised `Cube3` children match the tuple simulator, and `apply` matches `children`
- the encoding matches `cube/encoding.py`, random walks are valid, and `Cube2` is the corner part of `Cube3`
- batch WA\* with batch size 1 and pop-time goal test is optimal, like classical WA\*; batched solves replay
  correctly; beam search solves shallow states; the memory cap raises `memory_limit`
- with the exact 2×2 table as a perfect heuristic, the search finds optimal solutions. This and the 2×2 table
  check are the 2 tests that skip until you run `python3 -m learned.cube2_bfs`.

`run_all.sh test` adds the Numba-vs-Python IDA\* equivalence check, which needs the PDB files.

---

## 12. Extending the code

**A new solver:** subclass `Solver`, set `name`, implement `_search(start)`, and call `self._tick()` once per
expansion. Return a move list or `None`. Don't verify the solution yourself, since `solve()` does that. Then add a
`--solver` choice in `run_benchmark.build()`.

**A new heuristic:** write a function `State -> int` and add it to `HEURISTICS` in `solvers/heuristics.py`. It
automatically becomes a `--heuristic` option for `ida` and `wastar`. To make it available to `ida_numba` too, it
needs an `@njit` version and a flag in `_heuristic`.

**A new batched heuristic:** any object with `batch(states: (N, 40) int8) -> (N,)` works with
`BatchWeightedAStar` and `BeamSearch` (section 7.6). To run it from `run_benchmark`, load it in the
`NEURAL_SOLVERS` branch of `build()`, and keep `nn_states`/`nn_seconds` meaningful by giving it `calls` and
`seconds` counters like `NeuralHeuristic`.

**A different network:** change `--hidden`/`--width`/`--blocks` in `learned.train`. The size is stored in the
checkpoint, so `NeuralHeuristic` and `--resume` pick it up automatically. Train into a new `--out` folder. Choose
checkpoints with `val_cube3.json`, `walk_check` and `check_deep`, never with the evaluation test sets.

**New analysis:** put it in `analysis/`, start from `analysis.results_lib.load()`, `optimal()` and
`method_label()`, and join on `instance`, the way `wastar_summary.py` does. Rows from runs that happened before
labelling have an empty `optimal_length` column in their CSV, so use `optimal()` (or the JSON labels) rather than
that column. Write tables to `results/tables/`, add the script to `scripts/make_tables.sh`, and run it with
`python3 -m analysis.<name>`.

---

## 13. Gotchas

- **QTM, not HTM.** `R2` is 2 moves everywhere: in parsing, in solution lengths, and in Kociemba conversion. Only
  the Tier 2 tables also report HTM, via `metric_lengths`.
- **Scramble depth ≠ optimal depth.** Use `optimal_length` in the test sets, or `results_lib.optimal()`.
- **Tier 1b labels are partial.** Only states IDA\* finished in 300 s have `optimal_length`, so anything
  restricted to labelled Tier 1b states is about the easier states at that depth.
- **Tier 2 Kociemba lengths are references, not optimal.** Shorter than Kociemba in QTM is possible and common.
- **Classical and neural runs need separate CSVs.** Neural rows have five extra columns, and `run_benchmark`
  refuses to mix them.
- **Run neural jobs on an otherwise idle machine.** The reported neural times come from serial runs; the earlier
  contended Tier 2 run (`results/archive/tier2_neural_contended/`) had 4–7% higher median times.
- **Parallel-run wall times are noisy.** Use `results/timing/` for timing and `results/full/` for node counts.
- **Only `verified` solutions count.** `SolveResult.solved` already checks this.
- **Neural BWA\* has no w-bound.** The network is not admissible, and the default goal test is at generation time.
  Report its lengths against the optimum, not against `w ×` optimal.
- **`--heuristic pdb` with `--solver ida`** works but is much slower than `ida_numba`. Use `ida` only for checking.
- **WA\* uses the Python PDB lookup** (memory-mapped), so its time per node is higher than IDA\*-Numba's. Compare
  node counts as well as wall time.
- **`--track-memory`** slows search by 2× or more. Use it on a subset only (`scripts/memory_subset.sh`).
- **The time limit is checked every 1024 nodes** in Python solvers and every 1M nodes in Numba IDA\*, so runs can
  overshoot the limit slightly. A neural batch step counts as `batch_size` nodes.
- **`pdb/` and `checkpoints/` aren't in git.** Rebuild the PDBs with `python3 -m solvers.pdb`. The checkpoint has
  to be copied from whoever trained it. The result folders, `archive/`, `neural_dev/`, `diagnostics/` and the top-level
  `results/*.txt` / `*.log` *are* committed (see the README). Per-job logs, `.done` markers, `jobs.txt`,
  `figures/`, `selftest/`, `pilot/` and ad-hoc `results/results.csv` files are not.
- **Analysis lives in `analysis/`, not `scripts/`.** Use `python3 -m analysis.check_results`, not `scripts.check_results`.
- **`wastar_summary` runs on import** and always reads `results/full`. The other analysis scripts have a `main()`
  and take `--tier`/`--folders` or a folder argument.
- **`results/tier1b/` is a consolidated copy.** `python3 -m scripts.consolidate_tier1b` rebuilds it (and
  `SOURCES.txt`) from the runs in `results/archive/`; `--check` only verifies it. Don't write new runs into
  `results/tier1b/`.
- **`results/training/run3/` config and log are copies of run 2's.** Run 3's real records are in
  `checkpoints/cube3_sync500/`.
