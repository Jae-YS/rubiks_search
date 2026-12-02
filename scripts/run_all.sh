#!/usr/bin/env bash
# Parallel version of run_all.sh.
# Usage:  bash scripts/run_all_parallel.sh pilot [JOBS]   (20 states per depth)
#         bash scripts/run_all_parallel.sh full  [JOBS]   (the real runs)
# JOBS defaults to the number of performance cores on this Mac.
# Re-running skips jobs that already finished (marker files in $OUT/logs).
set -euo pipefail

MODE=${1:-pilot}
DEFAULT_JOBS=$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || sysctl -n hw.ncpu)
JOBS=${2:-$DEFAULT_JOBS}
if [ "$MODE" = "full" ]; then MAIN=500; SIDE=100; else MAIN=20; SIDE=20; fi
TL=300                      # seconds per state, same for every method
export OUT=results/$MODE
mkdir -p "$OUT/logs"
JOBFILE=$OUT/jobs.txt
: > "$JOBFILE"

add () {   # add <csv-name> <testset> <limit> <solver args...>
  local name=$1 set_=$2 lim=$3; shift 3
  if [ -e "$OUT/logs/$name.done" ]; then echo "skip $name (already done)"; return; fi
  echo "$name $* --testset $set_ --limit $lim --time-limit $TL --out $OUT/$name.csv" >> "$JOBFILE"
}

for k in 14 12 10 8 6; do   # deepest first, so the longest jobs start early
  T=data/tier1_k$k.json

  # Main methods: all states
  add ida_pdb_k$k $T $MAIN --solver ida --heuristic pdb
  for w in 1 1.5 2 3 5; do
    add wastar_pdb_w${w}_k$k $T $MAIN --solver wastar --heuristic pdb --weight $w
  done

  # Heuristic comparison: subset, only depths where they can finish
  if [ $k -le 12 ]; then
    add ida_manhattan_k$k $T $SIDE --solver ida --heuristic manhattan
    for w in 1 2 5; do
      add wastar_manhattan_w${w}_k$k $T $SIDE --solver wastar --heuristic manhattan --weight $w
    done
  fi
  if [ $k -le 8 ]; then
    add ida_misplaced_k$k $T $SIDE --solver ida --heuristic misplaced
  fi
done

if [ ! -s "$JOBFILE" ]; then echo "Nothing to run, all jobs done -> $OUT/"; exit 0; fi

# One process per core: stop numpy/BLAS from spawning extra threads.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

echo "$(wc -l < "$JOBFILE" | tr -d ' ') jobs, $JOBS at a time. Logs in $OUT/logs/"
xargs -P "$JOBS" -L 1 sh -c '
  name=$0
  echo "$(date +%H:%M:%S) start  $name"
  if python -m scripts.run_benchmark "$@" > "$OUT/logs/$name.log" 2>&1; then
    touch "$OUT/logs/$name.done"
    echo "$(date +%H:%M:%S) done   $name"
  else
    echo "$(date +%H:%M:%S) FAILED $name (see $OUT/logs/$name.log)"
  fi
' < "$JOBFILE"

missing=0
while read -r name _; do
  if [ ! -e "$OUT/logs/$name.done" ]; then echo "not finished: $name"; missing=$((missing + 1)); fi
done < "$JOBFILE"

if [ $missing -eq 0 ]; then
  echo "done -> $OUT/"
else
  echo "$missing job(s) failed. Fix and re-run; finished jobs will be skipped."
  exit 1
fi