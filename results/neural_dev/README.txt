Exploratory runs of learned/quick_search_test.py (not final results).
neural_quicktest*.csv  Tier 1 k=10,14, 20 states each, bwas w=1; suffix _b1/_b10/_b100 = --batch-size
                       (no suffix = default 1000). Checkpoint: iter_60000.pt (fill in if different).
dev_settings.csv       dev_random.json, 30 states: bwas w=1.5/2/3 and beam 1000. Checkpoint: FILL IN.
dev_iter70000.csv      dev_random.json, 30 states, bwas w=2, iter_70000.pt.
dev_probe.csv          5 Tier 2 TEST states. Do not use for choosing settings.
