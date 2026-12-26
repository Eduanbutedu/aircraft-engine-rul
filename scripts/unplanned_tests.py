"""Unplanned engine-level tests reported in Section S9.15 of the supplement.
Usage: python unplanned_tests.py 34_transfer_engine_mae_with_age_reference.csv 36_age_input_engine_mae.csv out.csv
Unit: test engine (39). Error: per-engine MAE averaged over five seeds. No correction for multiple comparisons.
"""
import sys
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

transfer, age, out = sys.argv[1:4]
t, a = pd.read_csv(transfer), pd.read_csv(age)
PAIRS = [(t, "zero_shot:RF", "zero_shot:LightGBM"), (t, "zero_shot:RF", "zero_shot:XGBoost"),
         (t, "zero_shot:LSTM", "zero_shot:LightGBM"), (t, "zero_shot:LSTM", "zero_shot:XGBoost"),
         (a, "residual", "flight_count"), (a, "raw_cycle", "flight_count")]
rows = []
for d, x, y in PAIRS:
    diff = d[x] - d[y]
    sub = diff.groupby(d["dataset"]).mean()
    rng = np.random.default_rng(0)
    boot = np.median(rng.choice(diff.values, (10000, len(diff))), axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    rows.append(dict(model_a=x, model_b=y, median_mae_a=d[x].median(), median_mae_b=d[y].median(),
                     engines_a_better=int((diff < 0).sum()), n_engines=len(diff), p_engine=wilcoxon(diff).pvalue,
                     median_diff=diff.median(), ci_low=lo, ci_high=hi,
                     subsets_a_better=int((sub < 0).sum()), n_subsets=len(sub), p_subset=wilcoxon(sub).pvalue))
pd.DataFrame(rows).to_csv(out, index=False)
