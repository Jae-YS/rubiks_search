#!/usr/bin/env bash
# Peak memory per solve, on a small Tier 1 subset, with tracemalloc (--track-memory).
#
#   bash scripts/memory_subset.sh            # 20 states per depth -> results/memory/
#   N=10 bash scripts/memory_subset.sh       # fewer states
#
# Use these runs ONLY for peak memory. tracemalloc slows search 2x or more, so their
# times (and some statuses near the limits) differ from results/full; take times from there.
# Jobs run one at a time so they don't compete for RAM with each other or with training.
# Re-running skips jobs whose CSV is complete.
#
# What tracemalloc sees: Python allocations made during the solve. For Weighted A* that is
# the open/closed lists, so it measures the real growth. The numba IDA* allocates outside
# Python, so its number is close to 0; IDA* needs only O(depth) memory anyway, and the PDBs
# (loaded once, before the solve) are reported separately as a one-time cost.
set -euo pipefail

N=${N:-20}
TL=300
OUT=results/memory
mkdir -p "$OUT"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       VECLIB_MAXIMUM_THREADS=1 NUMBA_NUM_THREADS=1

run () {   # run <name> <solver args...>
  local name=$1; shift
  local csv=$OUT/$name.csv
  if [ -e "$csv" ] && [ "$(($(wc -l < "$csv") - 1))" -ge "$N" ]; then
    echo "skip $name (done)"; return
  fi
  rm -f "$csv"
  echo "$(date +%H:%M:%S) start $name"
  python3 -m scripts.run_benchmark "$@" --limit "$N" --time-limit $TL \
      --track-memory --out "$csv" > "$OUT/$name.log" 2>&1
}

for k in 6 10 14; do
  T=data/tier1_k$k.json
  run ida_pdb_k$k --solver ida_numba --heuristic pdb --testset $T
  for w in 1 2 5; do
    run wastar_pdb_w${w}_k$k --solver wastar --heuristic pdb --weight $w --testset $T
  done
done

echo "== summary (solved states only, MB)"
python3 - <<'EOF'
import glob
import pandas as pd

df = pd.concat((pd.read_csv(f) for f in glob.glob("results/memory/*.csv")), ignore_index=True)
s = df[df.status == "solved"].copy()
s["peak_MB"] = s.peak_mem_bytes / 2**20
s["weight"] = s.weight.fillna("-")
t = (s.groupby(["solver", "weight", "scramble_depth"]).peak_MB
       .agg(n="count", median="median", max="max").round(2))
print(t.to_string())
t.to_csv("results/memory/summary.csv")
print("\nstatus counts:\n", df.groupby(["solver", "weight", "scramble_depth"], dropna=False)
      .status.value_counts().unstack(fill_value=0).to_string())
print("\nsaved results/memory/summary.csv")
EOF