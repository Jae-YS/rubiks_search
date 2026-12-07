Exploratory runs of learned/quick_search_test.py (not final results).
neural_quicktest*.csv  Tier 1 k=10,14, 20 states each, bwas w=1; suffix _b1/_b10/_b100 = --batch-size
                       (no suffix = default 1000). Checkpoint: iter_60000.pt (fill in if different).
dev_settings.csv       dev_random.json, 30 states: bwas w=1.5/2/3 and beam 1000. Checkpoint: FILL IN.
dev_iter70000.csv      dev_random.json, 30 states, bwas w=2, iter_70000.pt.
dev_probe.csv          5 Tier 2 TEST states. Do not use for choosing settings.
compare/               Network comparison on dev_random.json (30 states): run1/, run2/, run3/ each hold
                       neural_w1.5, neural_w2 and neural_beam1000 CSVs for one checkpoint (run 1 = cube3,
                       run 2 = cube3_walk50, run 3 = cube3_sync500, all iter_70000.pt). DECISION_RULE*.txt were
                       committed before each comparison; run{2,3}/compare_vs_run1.csv come from
                       analysis/compare_models.py.
