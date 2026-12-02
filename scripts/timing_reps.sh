#!/usr/bin/env bash
# Repeat a subset of runs one at a time, so timings aren't affected by other jobs.
set -euo pipefail
REPS=5; N=20; TL=300
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       VECLIB_MAXIMUM_THREADS=1 NUMBA_NUM_THREADS=1

for rep in $(seq 1 $REPS); do
  OUT=results/timing/rep$rep
  mkdir -p "$OUT"
  for k in 6 10 14; do
    T=data/tier1_k$k.json
    rm -f "$OUT/ida_pdb_k$k.csv"
    python3 -m scripts.run_benchmark --solver ida_numba --heuristic pdb \
        --testset $T --limit $N --time-limit $TL --out "$OUT/ida_pdb_k$k.csv"
    for w in 1 2 5; do
      rm -f "$OUT/wastar_pdb_w${w}_k$k.csv"
      python3 -m scripts.run_benchmark --solver wastar --heuristic pdb --weight $w \
          --testset $T --limit $N --time-limit $TL --out "$OUT/wastar_pdb_w${w}_k$k.csv"
    done
  done
done
echo "done -> results/timing/"