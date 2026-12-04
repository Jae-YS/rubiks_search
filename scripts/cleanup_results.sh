#!/usr/bin/env bash
# One-time cleanup. Run from the repo root AFTER scripts.consolidate_tier1b and AFTER the
# Tier 2 IDA* job has finished. Moves superseded results into results/archive/ (nothing in
# there is read by any analysis script) and deletes only exact duplicates.
set -euo pipefail
A=results/archive
mkdir -p "$A" results/diagnostics results/neural_dev

mv_if () { [ -e "$1" ] && mv "$1" "$2" && echo "moved   $1 -> $2" || true; }
rm_if () { [ -e "$1" ] && rm -rf "$1" && echo "deleted $1" || true; }

# Superseded runs: everything in them is either in results/full or results/tier1b now.
mv_if results/pilot                 "$A/tier1_pilot"
mv_if results/tier1b_pilot          "$A/tier1b_pilot"
mv_if results/tier1b_full           "$A/tier1b_full"
mv_if results/tier1b_k22k24_stopped "$A/tier1b_k22k24_stopped"
mv_if results/tables/coverage_tier1b_pilot.csv "$A/coverage_tier1b_pilot.csv"
mv_if results/tables/coverage_tier1b_full.csv  "$A/coverage_tier1b_full.csv"

# Diagnosis outputs go where the current diagnosis script looks for them.
mv_if results/diag_tier1_k12_000_w5.csv         results/diagnostics/
mv_if results/diag_tier1_k12_000_w5_states.json results/diagnostics/
mv_if results/diagnose_tier1_k12_000.png        results/diagnostics/

# Exploratory neural runs (no checkpoint name or verified column in these files).
# dev_probe.csv used 5 Tier 2 TEST states, so it must not be used to choose settings.
for f in neural_quicktest neural_quicktest_b1 neural_quicktest_b10 neural_quicktest_b100 \
         dev_probe dev_settings dev_iter70000; do
  mv_if "results/$f.csv" results/neural_dev/
done
cat > results/neural_dev/README.txt <<'TXT'
Exploratory runs of learned/quick_search_test.py (not final results).
neural_quicktest*.csv  Tier 1 k=10,14, 20 states each, bwas w=1; suffix _b1/_b10/_b100 = --batch-size
                       (no suffix = default 1000). Checkpoint: iter_60000.pt (fill in if different).
dev_settings.csv       dev_random.json, 30 states: bwas w=1.5/2/3 and beam 1000. Checkpoint: FILL IN.
dev_iter70000.csv      dev_random.json, 30 states, bwas w=2, iter_70000.pt.
dev_probe.csv          5 Tier 2 TEST states. Do not use for choosing settings.
TXT
echo "wrote   results/neural_dev/README.txt"

# Exact duplicates / stale scratch.
rm_if results/full_backup_20261202     # identical to results/full except 4 re-run k=14 CSVs
rm_if results/results.csv              # early ad-hoc runs, every row duplicated, superseded
rm_if results/selftest                 # recreated by: bash scripts/run_all.sh test
rm -f data/*.json.bak && echo "deleted data/*.json.bak (originals are in git history)"
find . -name .DS_Store -not -path "./venv/*" -delete
echo; echo "done. results/ now:"; ls results
