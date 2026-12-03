#!/usr/bin/env bash
# Parallel benchmark runner.
# Usage:  bash scripts/run_all.sh test           (correctness checks + tiny run, ~minutes)
#         bash scripts/run_all.sh pilot [JOBS]   (20 states per depth, timing estimate)
#         bash scripts/run_all.sh full  [JOBS]   (the real runs; requires test to pass)
#
# Settings (environment variables, all optional):
#   TIER=tier1b DEPTHS="24 22" WEIGHTS="1 2 3 5 10"   which test sets / weights to run
#   N=100                states per job (overrides the mode default; always capped
#                        at the size of the test set)
#   JOBS (2nd argument)  total jobs at once; default = performance cores
#   WJOBS                Weighted A* jobs at once; default = what fits in 70% of RAM
#                        at ~4 GB per job (each can hold up to 5M states)
#
# Example:
#   TIER=tier1b DEPTHS="18 20" WEIGHTS="1 1.5 2 3 5" N=100 caffeinate -i bash scripts/run_all.sh full
#
# IDA* and Weighted A* jobs run in two pools at the same time, so memory-heavy
# Weighted A* jobs never exceed WJOBS. Re-running skips jobs that already finished
# (marker files in $OUT/logs); an unfinished job restarts with a fresh CSV.
set -euo pipefail

MODE=${1:-test}
DEFAULT_JOBS=$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || nproc)
JOBS=${2:-$DEFAULT_JOBS}
TL=300                      # seconds per state, same for every method
TIER=${TIER:-tier1}
DEPTHS=${DEPTHS:-"14 12 10 8 6"}
WEIGHTS=${WEIGHTS:-"1 1.5 2 3 5"}
IDA="--solver ida_numba"    # IDA* implementation used for every IDA* job
SELFTEST=results/selftest   # test mode's own folder; never touches benchmark results
GB_PER_WASTAR=4             # rough peak memory of one Weighted A* job at the 5M-state cap

if [ -z "${WJOBS:-}" ]; then
  RAM_BYTES=$(sysctl -n hw.memsize 2>/dev/null || echo $(( $(getconf _PHYS_PAGES) * $(getconf PAGE_SIZE) )))
  WJOBS=$(( RAM_BYTES / 1073741824 * 7 / 10 / GB_PER_WASTAR ))
fi
[ "$WJOBS" -ge 1 ] || WJOBS=1

# One process per core: stop numpy/BLAS/numba from spawning extra threads.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       VECLIB_MAXIMUM_THREADS=1 NUMBA_NUM_THREADS=1

# -- checks --
for f in pdb/corners.npy pdb/edges_a.npy pdb/edges_b.npy; do
  [ -e "$f" ] || { echo "missing $f - build it first: python3 -m solvers.pdb"; exit 1; }
done

# -- test --
if [ "$MODE" = "test" ]; then
  OUT=$SELFTEST
  rm -rf "$OUT"; mkdir -p "$OUT"

  echo "== 1/3 unit tests"
  python3 -m unittest discover -s tests -t .

  echo "== 2/3 numba IDA* matches Python IDA* (lengths and node counts)"
  python3 - <<'EOF'
import random, sys
from cube.scramble import random_walk
from solvers.ida_star import IDAStarSolver
from solvers.ida_star_numba import NumbaIDAStarSolver, HAVE_NUMBA
from solvers.heuristics import manhattan
from solvers.pdb import PatternDatabaseHeuristic

if not HAVE_NUMBA:
    sys.exit("numba is not installed: pip install numba")
rng = random.Random(1)
cases = [random_walk(k, rng)[1] for k in (4, 6, 8) for _ in range(4)]
for name, py_h in [("manhattan", manhattan), ("pdb", PatternDatabaseHeuristic("pdb"))]:
    fast, slow = NumbaIDAStarSolver(name), IDAStarSolver(py_h)
    for s in cases:
        a, b = slow.solve(s), fast.solve(s)
        if not (b.verified and a.length == b.length and a.nodes_expanded == b.nodes_expanded):
            sys.exit(f"MISMATCH ({name}): python {a.length}/{a.nodes_expanded} "
                     f"numba {b.length}/{b.nodes_expanded}")
    print(f"  {name}: OK on {len(cases)} states")
EOF

  echo "== 3/3 tiny benchmark run (3 states each)"
  for k in 6 10 14; do
    python3 -m scripts.run_benchmark $IDA --heuristic pdb \
        --testset data/tier1_k$k.json --limit 3 --time-limit 60 --out $OUT/ida_pdb_k$k.csv
  done
  python3 -m scripts.run_benchmark --solver wastar --heuristic pdb --weight 2 \
      --testset data/tier1_k8.json --limit 3 --time-limit 60 --out $OUT/wastar_pdb_w2_k8.csv

  touch "$OUT/PASSED"
  echo "TEST PASSED. Next: bash scripts/run_all.sh pilot"
  exit 0
fi

# -- pilot / full --
if [ "$MODE" = "full" ]; then
  MAIN=500; SIDE=100
  [ -e "$SELFTEST/PASSED" ] || { echo "run 'test' mode first and make sure it passes"; exit 1; }
elif [ "$MODE" = "pilot" ]; then
  MAIN=20; SIDE=20
else
  echo "unknown mode '$MODE' (use test, pilot or full)"; exit 1
fi
if [ -n "${N:-}" ]; then MAIN=$N; SIDE=$N; fi

for k in $DEPTHS; do
  [ -e "data/${TIER}_k$k.json" ] || { echo "missing data/${TIER}_k$k.json - generate it with scripts.make_testsets"; exit 1; }
done

if [ "$TIER" = "tier1" ]; then export OUT=results/$MODE; else export OUT=results/${TIER}_$MODE; fi
mkdir -p "$OUT/logs"
JOBFILE=$OUT/jobs.txt            # IDA* jobs (low memory)
WJOBFILE=$OUT/jobs_wastar.txt    # Weighted A* jobs (memory-heavy)
: > "$JOBFILE"
: > "$WJOBFILE"

add () {   # add <csv-name> <testset> <limit> <solver args...>
  local name=$1 set_=$2 lim=$3; shift 3
  if [ -e "$OUT/logs/$name.done" ]; then echo "skip $name (already done)"; return; fi
  local file=$JOBFILE
  case "$name" in wastar_*) file=$WJOBFILE ;; esac
  echo "$name $* --testset $set_ --limit $lim --time-limit $TL --out $OUT/$name.csv" >> "$file"
}

for k in $DEPTHS; do
  T=data/${TIER}_k$k.json
  SIZE=$(python3 -c "import json, sys; print(len(json.load(open(sys.argv[1]))))" "$T")
  M=$(( MAIN < SIZE ? MAIN : SIZE ))    # never ask for more states than the set has
  S=$(( SIDE < SIZE ? SIDE : SIZE ))

  add ida_pdb_k$k $T $M $IDA --heuristic pdb
  for w in $WEIGHTS; do
    add wastar_pdb_w${w}_k$k $T $M --solver wastar --heuristic pdb --weight $w
  done

  # Heuristic comparison: subset, only depths where they can finish
  if [ $k -le 12 ]; then
    add ida_manhattan_k$k $T $S $IDA --heuristic manhattan
    for w in 1 2 5; do
      add wastar_manhattan_w${w}_k$k $T $S --solver wastar --heuristic manhattan --weight $w
    done
  fi
done

if [ ! -s "$JOBFILE" ] && [ ! -s "$WJOBFILE" ]; then echo "Nothing to run, all jobs done -> $OUT/"; exit 0; fi

# Split the cores between the two pools.
if [ -s "$JOBFILE" ] && [ -s "$WJOBFILE" ]; then
  [ "$WJOBS" -le $(( JOBS - 1 )) ] || WJOBS=$(( JOBS - 1 ))
  [ "$WJOBS" -ge 1 ] || WJOBS=1
  IJOBS=$(( JOBS - WJOBS )); [ "$IJOBS" -ge 1 ] || IJOBS=1
elif [ -s "$WJOBFILE" ]; then
  [ "$WJOBS" -le "$JOBS" ] || WJOBS=$JOBS
  IJOBS=0
else
  IJOBS=$JOBS; WJOBS=0
fi

# Compile numba once before going parallel, so jobs don't all compile at the same time.
echo "warming up numba cache..."
python3 -c "
import random
from cube.scramble import random_walk
from solvers.ida_star_numba import NumbaIDAStarSolver
NumbaIDAStarSolver('pdb').solve(random_walk(6, random.Random(0))[1])
NumbaIDAStarSolver('manhattan').solve(random_walk(6, random.Random(0))[1])
"

run_pool () {   # run_pool <jobfile> <how many at once>
  [ -s "$1" ] && [ "$2" -ge 1 ] || return 0
  xargs -P "$2" -L 1 sh -c '
    name=$0
    rm -f "$OUT/$name.csv"
    echo "$(date +%H:%M:%S) start  $name"
    if python3 -m scripts.run_benchmark "$@" > "$OUT/logs/$name.log" 2>&1; then
      touch "$OUT/logs/$name.done"
      echo "$(date +%H:%M:%S) done   $name"
    else
      echo "$(date +%H:%M:%S) FAILED $name (see $OUT/logs/$name.log)"
    fi
  ' < "$1"
}

n_ida=$(wc -l < "$JOBFILE" | tr -d ' ')
n_wa=$(wc -l < "$WJOBFILE" | tr -d ' ')
echo "$n_ida IDA* jobs ($IJOBS at a time) + $n_wa Weighted A* jobs ($WJOBS at a time). Logs in $OUT/logs/"
run_pool "$JOBFILE" "$IJOBS" &
run_pool "$WJOBFILE" "$WJOBS" &
wait

missing=0
while read -r name _; do
  if [ ! -e "$OUT/logs/$name.done" ]; then echo "not finished: $name"; missing=$((missing + 1)); fi
done < <(cat "$JOBFILE" "$WJOBFILE")

if [ $missing -eq 0 ]; then
  echo "done -> $OUT/"
else
  echo "$missing job(s) failed. Fix and re-run; finished jobs will be skipped."
  exit 1
fi