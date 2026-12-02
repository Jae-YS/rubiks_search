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
7. [Test sets (`scripts/make_testsets.py`)](#7-test-sets-scriptsmake_testsetspy)
8. [Running benchmarks](#8-running-benchmarks)
9. [Analysis (`analysis/`)](#9-analysis-analysis)
10. [Tests](#10-tests)
11. [Extending the code](#11-extending-the-code)
12. [Gotchas](#12-gotchas)

---

## 1. Big picture

We compare three kinds of solver on the 3×3 cube:

- **Optimal** solvers return the shortest possible solution. These are IDA\* with an admissible heuristic, and BFS for shallow states.
- **Bounded-suboptimal** solvers return a solution that is at most *w* × optimal and usually find it much faster. This is Weighted A\*.
- **Learned** solvers use a neural-net heuristic. They are not built yet, but the input encoding is ready.

Every solver gets the same states, the same time limit, and the same metric (quarter turns). They all return the
same `SolveResult` record, so the results are directly comparable.

The data flow:

```
make_testsets.py ──> data/*.json (facelet strings)
                              │
run_benchmark.py ── from_facelets() ──> State ──> Solver.solve() ──> SolveResult ──> results/<run>/*.csv
                                                     │                                      │
                                         uses a heuristic h(State)               analysis/*.py (pandas)
                                         (misplaced / manhattan / pdb)          ──> tables, sanity checks,
                                                                                    optimal labels back into data/
```

`run_all.sh` calls `run_benchmark.py` many times in parallel, once per (solver, heuristic, weight, depth) combination.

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
round up a proven lower bound (section 9).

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
returns an `(N, 324)` array. Nothing uses these yet. They are ready for the learned heuristic.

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
- **Memory cap.** If more than `max_stored = 5,000,000` states have been seen, it raises `memory_limit`. This
  stands in for "A\* ran out of memory" without actually crashing the machine. You'll see this status for low `w`
  on deep states.

---

## 7. Test sets (`scripts/make_testsets.py`)

These are committed in `data/` and fully deterministic. The evaluation seed is `EVAL_SEED = 20261129`, and each file
gets its own RNG seeded with a string like `"20261129-tier1-10"`. Adding a depth therefore never changes the other files.

- **Tier 1:** `data/tier1_k{6,8,10,12,14}.json`, 500 random-walk states per depth.
  ```json
  {"id": "tier1_k6_000", "scramble_depth": 6, "scramble": "F B B B L U",
   "facelets": "BBBLULLUL...", "optimal_length": null}
  ```
  `optimal_length` starts as `null` and is filled in afterwards by `analysis/label_tier1.py` from the IDA\*+PDB
  results (section 9.6). All 2,500 Tier-1 states are labeled now. The scramble depth is only an upper bound: the
  example above has optimal length 4, because `B B B` is really just `B'`.
- **Tier 1b:** `data/tier1b_k{18,20,22,24}.json`, 200 random-walk states per depth, created with
  `python3 -m scripts.make_testsets --depths 18 20 22 24 --n 200 --tag tier1b`. These sit between Tier 1 and
  fully random states, to see where each method stops coping. They are **not labeled yet**: `optimal_length` is
  `null`. Run them with `TIER=tier1b` (section 8.2). A tag other than `tier1` skips writing Tier 2, so this
  command never overwrites `tier2.json`.
- **Tier 2:** `data/tier2.json`, 100 uniformly random states, with `kociemba_qtm: null` as a placeholder for reference lengths.

**Any training data for the neural net must use a different seed, and should be checked for overlap with these files.**

---

## 8. Running benchmarks

### 8.1 `scripts/run_benchmark.py` (one configuration)

1. It loads the test-set JSON and keeps the first `--limit` items.
2. `build(args)` constructs the solver and heuristic from `--solver`/`--heuristic`/`--weight`. It rejects
   combinations that don't exist, such as `pdb+manhattan` outside Numba.
3. `warm_up()` solves one easy 4-move state, so Numba compilation and PDB loading don't count toward instance #1.
4. For each instance, it calls `from_facelets` and then `solver.solve()`, and **appends** a row to the `--out` CSV,
   flushing after every row so a killed run keeps the rows it finished.

CSV columns:

```
run_id, solver, heuristic, weight, instance, scramble_depth, status, verified, length,
optimal_length, nodes_expanded, time_s, peak_mem_bytes, solution
```

`run_id` is a timestamp, which lets you tell runs apart in an appended file. `length` and `solution` are blank
unless the instance was solved and verified.

### 8.2 `scripts/run_all.sh` (the whole experiment)

```bash
bash scripts/run_all.sh test     # -> results/selftest/   (must pass before "full")
bash scripts/run_all.sh pilot    # -> results/pilot/      (20 states/job, to estimate time)
bash scripts/run_all.sh full     # -> results/full/       (500 / 100 states/job)
```

- **Checks:** it refuses to run unless all three `pdb/*.npy` files exist.
- **test mode** runs (1) the unit tests, (2) the Numba-vs-Python IDA\* equality check, and (3) a 3-state run of
  IDA\*+PDB at k = 6/10/14 and WA\*+PDB w=2 at k = 8. It then writes `results/selftest/PASSED`.
- **pilot/full mode** writes a job list (`$OUT/jobs.txt`) with one line per CSV:

  | jobs | depths | states (full) |
  |------|--------|---------------|
  | IDA\* (Numba) + PDB | 6, 8, 10, 12, 14 | 500 |
  | WA\* + PDB, w ∈ {1, 1.5, 2, 3, 5} | 6, 8, 10, 12, 14 | 500 |
  | IDA\* (Numba) + Manhattan | 6, 8, 10, 12 | 100 |
  | WA\* + Manhattan, w ∈ {1, 2, 5} | 6, 8, 10, 12 | 100 |

  That is 46 jobs, all with a **300 s limit per state**. The deepest jobs are queued first so the longest ones start early.
- It warms up the Numba cache once, then runs the jobs with `xargs -P $JOBS`. `$JOBS` defaults to the Mac's
  performance-core count. BLAS/Numba threads are pinned to 1 so processes don't fight over cores.
- Each finished job leaves `$OUT/logs/<name>.done`. **Re-running skips finished jobs**, so after a crash you can
  just run it again. Per-job output is in `$OUT/logs/<name>.log`.

Output is one CSV per job: `results/full/ida_pdb_k14.csv`, `results/full/wastar_pdb_w2_k8.csv`, and so on.

**Overriding the grid.** Three environment variables change what pilot/full mode runs:

| variable  | default          | effect |
|-----------|------------------|--------|
| `TIER`    | `tier1`          | which test-set prefix to read (`data/${TIER}_k$k.json`). Any value other than `tier1` writes to `results/${TIER}_$MODE/` so it never mixes with the Tier-1 results |
| `DEPTHS`  | `14 12 10 8 6`   | which depths to run, in this order (deepest first) |
| `WEIGHTS` | `1 1.5 2 3 5`    | WA\*+PDB weights. The Manhattan weights stay fixed at 1, 2, 5 |

For example, `TIER=tier1b DEPTHS="24" WEIGHTS="1 1.25 1.5" bash scripts/run_all.sh pilot` produced
`results/tier1b_pilot/`. The Manhattan jobs only run when k ≤ 12, so a tier1b run contains only PDB jobs. Full
mode asks for 500 states, and `--limit` just takes every state when the file has fewer (tier1b has 200).

`scripts/timing_reps.sh` is a companion script. In the parallel run, jobs compete for memory bandwidth and
caches, so the wall times are a bit noisy. This script re-runs a subset **one job at a time**, 5 times:
IDA\*+PDB, and WA\*+PDB with w = 1, 2, 5, at k = 6, 10, 14, on the first 20 states. Output goes to
`results/timing/rep{1..5}/`. Each rep deletes its CSVs before writing, so re-running a rep replaces it instead of
appending. Use these runs for timing claims and the full run for node counts and solve rates.

### 8.3 `scripts/record_env.sh` (for the report)

This script writes `results/ENVIRONMENT.txt`, which records the date, Mac model, CPU, performance/total cores,
RAM, macOS and Python versions, numpy/pandas/numba versions, the git commit, and how many files were uncommitted.
It also records the experiment constants (`time_limit_s: 300`, `max_stored: 5000000`). It also runs
`pip freeze > results/requirements-frozen.txt`. It uses `sysctl` and `sw_vers`, so it only works on macOS. The
`parallel_jobs` line is a placeholder, so fill in the `JOBS` value you actually used.

---

## 9. Analysis (`analysis/`)

All of these use pandas. Run them as modules from the repo root (`python3 -m analysis.<name>`) so that
`from analysis.results_lib import ...` resolves. The folder argument defaults to `results/full`.

| script | input | output |
|--------|-------|--------|
| `check_results` | `results/full` + `data/tier1_k*.json` + `pdb/` | printed counts (all should be 0) |
| `wastar_summary` | `results/full` | `results/wastar_summary.csv` |
| `coverage_vs_astar [FOLDER] [--detail]` | any results folder | `results/tables/coverage_<folder>.csv` |
| `true_distance_table [--tier T]` | `data/<T>_k*.json` labels | `results/tables/true_distance_<T>.csv` + `_summary.csv` |
| `label_tier1` | `results/full` | rewrites `data/tier1_k*.json` (backups in `*.json.bak`) |
| `diagnosis.diagnose_wastar [FOLDER]` | results folder + `pdb/` | printed curves + `results/diagnose_<id>.png` |
| `diagnosis.diagnose_true_distance` | one instance + `pdb/` | `results/diagnostics/diag_<id>_w<w>.csv` |

### 9.1 `results_lib.py` (shared helpers)

- `KEY = ["solver", "heuristic", "weight", "instance"]` identifies one (configuration, state) pair.
- `load(folder="results/full", dedupe=True)` concatenates every CSV in the folder and blanks `weight` for non-WA\*
  rows (older IDA\* rows stored a weight). With `dedupe=True` it sorts by `run_id` and drops duplicates on `KEY`,
  keeping the last, so a re-run instance replaces the old row. An empty folder raises a pandas error
  (`No objects to concatenate`).
- `optimal(df)` returns a Series named `opt`, mapping `instance -> true optimal length`, from verified,
  solved IDA\*+PDB rows (Python or Numba). This is the ground truth that every other script compares against.

### 9.2 `check_results.py` (sanity report)

It prints six counts:
1. **duplicate rows**, measured *before* deduping. This only shows how many instances were re-run, not a bug.
2. **solved but not verified**: a solver claimed success, but the replay didn't reach `SOLVED`.
3. **w=1 not optimal**: plain A\* must match the IDA\* length exactly.
4. **bound violations**: a WA\* solution longer than `w × optimal`.
5. **IDA\* Manhattan vs PDB length mismatches**: two optimal solvers that disagree.
6. **heuristic above optimal**: it recomputes `manhattan(s)` and the PDB value for every labeled Tier-1 state
   and counts the cases where either is greater than the optimal length (an admissibility violation).

**Counts 2–6 must be 0.** A non-zero value means there's a bug. On the current `results/full` all six are 0,
over 2,500 labeled states.

### 9.3 `wastar_summary.py`

This script joins every WA\* row to `optimal()` and groups by (heuristic, scramble depth, weight). For each group it reports:
- `n_solved`
- `median_ratio` and `p90_ratio`: nodes expanded divided by nodes expanded at w = 1 **on the same instance**.
  Only instances that w = 1 also solved are included, so the ratio is always well-defined.
- `mean_gap`: mean of `length / optimal`. 1.0 means every solution was optimal.
- one column per status (`solved`, `timeout`, `memory_limit`, …): the fraction of all runs in the group.

It writes the table to `results/wastar_summary.csv`.

### 9.4 `coverage_vs_astar.py`

This script asks: *does a higher weight ever solve a state that A\* (w = 1) couldn't?* For each (heuristic,
depth), it pivots the statuses into an instance × weight table, then compares each w > 1 against w = 1 on the
states run at both weights:

| cell | meaning |
|------|---------|
| `gained` | w = 1 failed, this weight solved. This is the cell that matters |
| `lost` | w = 1 solved, this weight failed |
| `both` / `neither` | the same result at both weights |

It prints the table and the total `gained`. With `--detail` it also prints the full status crosstabs
(for example how many `memory_limit` at w = 1 became `solved` at w = 5). The table is saved to
`results/tables/coverage_<folder name>.csv`.

### 9.5 `true_distance_table.py`

This script reads the `optimal_length` labels straight from `data/<tier>_k*.json`, with no results CSVs needed,
and prints:
- a crosstab of scramble depth k (rows) × true optimal distance (columns), with totals
- per depth: the mean true distance, the fraction of states that are shorter than k, and how many are unlabeled
- **parity violations**: states whose distance and k differ in parity. By section 2.4 this must be 0.

Run `label_tier1` first. For `--tier tier1b` the states are unlabeled for now, so the script will report them as unlabeled.

### 9.6 `label_tier1.py`

This script writes `optimal()` back into `optimal_length` in each `data/tier1_k*.json`, after copying each
original to `*.json.bak`. It has already been run: all 2,500 Tier-1 states are labeled, and that is the current
uncommitted change to `data/`. Re-run it only if the IDA\* results change. It runs as soon as it is imported
(no `main()`) and always reads `results/full`. It only touches `tier1_k*` files, not `tier1b`.

### 9.7 Diagnosis: why does Weighted A\* hit the memory limit? (`analysis/diagnosis/`)

At higher weights, WA\* sometimes reports `memory_limit` on states that plain A\* solves. These two scripts
look at what goes wrong.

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
existing run on `tier1_k12_000` at w = 5 (`results/diag_tier1_k12_000_w5.csv`, from an older version of the
script that wrote to `results/` and had no `proven_at_least` column) shows the pattern this tool was built to
catch. The states WA\* found at h = 9, 8, 7 have true distances 12, 14, 16, and the ones at h ≤ 6 didn't finish
within 300 s. The PDB value keeps falling while the true distance *rises*. A low PDB value is not the same as
being close to solved, so a high weight pulls WA\* toward states that are further from the goal.

---

## 10. Tests

```bash
python3 -m unittest discover -s tests -t .     # 22 tests, ~15 s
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

`run_all.sh test` adds the Numba-vs-Python IDA\* equivalence check, which needs the PDB files.

---

## 11. Extending the code

**A new solver:** subclass `Solver`, set `name`, implement `_search(start)`, and call `self._tick()` once per
expansion. Return a move list or `None`. Don't verify the solution yourself, since `solve()` does that. Then add a
`--solver` choice in `run_benchmark.build()`.

**A new heuristic:** write a function `State -> int` and add it to `HEURISTICS` in `solvers/heuristics.py`. It
automatically becomes a `--heuristic` option for `ida` and `wastar`. To make it available to `ida_numba` too, it
needs an `@njit` version and a flag in `_heuristic`.

**The learned heuristic (planned):**
- Inputs: `cube.encoding.one_hot` / `one_hot_batch` (324-dim).
- Training data: random walks generated with a **seed other than 20261129**, labelled by scramble depth or, better,
  by IDA\*+PDB distances.
- It won't be admissible, so pair it with Weighted A\* or a batched best-first search and report solution length
  against optimal. Calling a network once per node is slow, so batching the children's evaluations matters.

**Tier-2 reference lengths:** `kociemba.solve(to_facelets(state))` returns half-turn notation. Convert to QTM by
counting each `X2` as 2, and store the result in `kociemba_qtm`.

**New analysis:** put it in `analysis/`, start from `analysis.results_lib.load()` and `optimal()`, and join on
`instance`, the way `wastar_summary.py` does. Rows from runs that happened before `label_tier1.py` was run have
an empty `optimal_length` column in their CSV, so use `optimal()` rather than that column. Write tables to
`results/tables/`, and run the script with `python3 -m analysis.<name>`.

**Labeling tier1b:** `label_tier1.py` hard-codes both `results/full` and the `data/tier1_k*.json` glob. To label
tier1b, first run IDA\*+PDB on it (`TIER=tier1b bash scripts/run_all.sh full` writes to `results/tier1b_full/`).
Then change those two strings in `label_tier1.py`, or give it arguments for them. Expect some deep states to time
out at 300 s and stay unlabeled.

---

## 12. Gotchas

- **QTM, not HTM.** `R2` is 2 moves everywhere: in parsing, in solution lengths, and in Kociemba conversion.
- **Scramble depth ≠ optimal depth.** Use `optimal_length` in the test sets, or `results_lib.optimal()`.
- **Parallel-run wall times are noisy.** Use `results/timing/` for timing and `results/full/` for node counts.
- **Only `verified` solutions count.** `SolveResult.solved` already checks this.
- **`--heuristic pdb` with `--solver ida`** works but is much slower than `ida_numba`. Use `ida` only for checking.
- **WA\* uses the Python PDB lookup** (memory-mapped), so its time per node is higher than IDA\*-Numba's. Compare
  node counts as well as wall time.
- **`--track-memory`** slows search by 2× or more. Use it on a subset only.
- **The time limit is checked every 1024 nodes** in Python solvers and every 1M nodes in Numba IDA\*, so runs can
  overshoot the limit slightly.
- **`pdb/` and `results/` aren't in git.** Rebuild the PDBs with `python3 -m solvers.pdb`. The CSVs live only on
  the machine that ran them, so share them separately.
- **Analysis lives in `analysis/`, not `scripts/`.** Old commands like `python3 -m scripts.check_results` no
  longer work. Use `python3 -m analysis.check_results`.
- **`check_results`, `wastar_summary` and `label_tier1` run on import** and always read `results/full`. Only
  `coverage_vs_astar` and `diagnose_wastar` take a folder argument.
- **`data/*.json.bak`** are backups made by `label_tier1.py`, holding the unlabeled originals. They are git-ignored
  and aren't needed once the labeled files are committed.
