#!/usr/bin/env bash
# Regenerate every results table from the saved runs. Runs no experiments.
#
#   bash scripts/make_tables.sh 2>&1 | tee results/tables/make_tables.log
#
# Order: correctness checks first (every count should be 0), then the tables the report uses.
# The neural steps need torch and checkpoints/cube3/iter_70000.pt; without them they're skipped.
# Not included (they run new searches): analysis.diagnosis.* and scripts/memory_subset.sh.
set -euo pipefail
CK=${CK:-checkpoints/cube3/iter_70000.pt}
step () { echo; echo "################ $*"; }

step "1/5 correctness checks (all counts should be 0)"
python3 -m analysis.check_results --tier tier1
python3 -m analysis.check_results --tier tier1b
python3 -m analysis.check_results --tier tier2  --folders results/tier2
python3 -m analysis.check_results --tier tier1  --folders results/tier1_neural
python3 -m analysis.check_results --tier tier1b --folders results/tier1b_neural

step "2/5 classical: true distances, Weighted A* vs A*, Weighted A* vs IDA*"
python3 -m analysis.true_distance_table --tier tier1
python3 -m analysis.true_distance_table --tier tier1b
python3 -m analysis.wastar_summary
python3 -m analysis.coverage_vs_astar results/full
python3 -m analysis.coverage_vs_astar results/tier1b
python3 -m analysis.wastar_vs_ida results/tier1b --weights 1 2 5 10

step "3/5 costs: serial timing repeats (incl. same-state Weighted A* comparison)"
python3 -m analysis.timing_summary

step "4/5 neural vs classical, and Tier 2 vs Kociemba"
python3 -m analysis.neural_summary --tier tier1
python3 -m analysis.neural_summary --tier tier1b
python3 -m analysis.tier2_summary

step "5/5 heuristic error and the optimal-path diagnostic (need the network)"
if python3 -c "import torch" 2>/dev/null && [ -e "$CK" ]; then
  python3 -m learned.evaluate --checkpoint "$CK" --tier tier1  --also pdb manhattan
  python3 -m learned.evaluate --checkpoint "$CK" --tier tier1b --also pdb manhattan
  python3 -m analysis.path_diagnostic --instance tier1_k14_013 --checkpoint "$CK"
else
  echo "skipped: needs torch and $CK"
fi

echo; echo "done. tables in results/tables/ and results/timing/"
