"""Analyses of stored predictions added in the second review round, after all results were known (nothing is retrained).

1. Flight-number experiment: median of the per-engine MAE differences with a 95% bootstrap interval over engines.
2. Mondrian intervals: coverage with a bootstrap that resamples engines together with all their seeds,
   and engines, coverage and lower-bound violations per range of the true RUL.
3. Zero-shot transfer without DS02 and DS05 (32 engines): paired differences to the constant model with intervals,
   for all flights and without the first 15 flights.
4. Late-life errors of the two flight-count references of the transfer study.

Usage: python reviewer_checks_2.py <predictions folder> <36_age_input_engine_mae.csv> <output folder>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

P_DIR, AGE_FILE, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)
N_BOOT, WARMUP = 10000, 15
SOURCE_MEAN_LIFE = 115008 / 509                    # cycles per training engine of FD002 + FD004
BINS = ['0-25', '25-50', '50-75', '75-100', '100+']


def paired(a, b):
    """Median of a - b over engines, percentile bootstrap interval, wins of a and two-sided Wilcoxon p-value."""
    d = (a - b).to_numpy()
    boot = np.median(np.random.default_rng(0).choice(d, (N_BOOT, len(d))), axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(n=len(d), median_a=a.median(), median_b=b.median(), a_better=int((d < 0).sum()),
                median_diff=np.median(d), ci_low=lo, ci_high=hi, p=wilcoxon(d).pvalue)


# 1. flight-number experiment -------------------------------------------------------------------------------
age = pd.read_csv(AGE_FILE)
pairs = [('residual_cycle', 'flight_count'), ('residual_cycle', 'residual'), ('residual_cycle', 'cycle'),
         ('residual_cycle', 'raw_cycle'), ('residual', 'flight_count'), ('raw_cycle', 'flight_count')]
t1 = pd.DataFrame([dict(a=a, b=b, **paired(age[a], age[b])) for a, b in pairs])
t1.to_csv(OUT / '39_flight_number_differences.csv', index=False)

# 2. coverage -----------------------------------------------------------------------------------------------
iv = pd.read_parquet(P_DIR / '30_conformal_intervals.parquet')
iv = iv[(iv['method'] == 'mondrian') & np.isclose(iv['alpha'], 0.1)]
cov, bins = [], []
for (subset, model), g in iv.groupby(['subset', 'model']):
    eng = g.groupby('unit')[['covered', 'below', 'above']].mean()          # mean over the five seeds
    assert (g.groupby('unit').size() == 5).all()
    idx = np.random.default_rng(0).integers(0, len(eng), (N_BOOT, len(eng)))
    row = dict(subset=subset, model=model, n=len(eng))
    for c in ('covered', 'below'):
        lo, hi = np.percentile(eng[c].to_numpy()[idx].mean(axis=1), [2.5, 97.5])
        row.update({c: eng[c].mean(), f'{c}_low': lo, f'{c}_high': hi})
    cov.append(row)
    tb = g.drop_duplicates('unit').set_index('unit')['true_bin']
    for b in BINS:
        e = eng[tb.reindex(eng.index) == b]
        i = np.random.default_rng(0).integers(0, len(e), (N_BOOT, len(e)))
        lo, hi = np.percentile(e['covered'].to_numpy()[i].mean(axis=1), [2.5, 97.5])
        bins.append(dict(subset=subset, model=model, true_rul=b, n=len(e), coverage=e['covered'].mean(), ci_low=lo,
                         ci_high=hi, missed=(1 - e['covered']).sum(), below=e['below'].sum(), above=e['above'].sum(),
                         below_all_seeds=int((e['below'] == 1).sum())))
cov, bins = pd.DataFrame(cov), pd.DataFrame(bins)
cov.to_csv(OUT / '39_coverage_engine_bootstrap.csv', index=False)
bins.to_csv(OUT / '39_coverage_by_true_rul.csv', index=False)

# 3. transfer without DS02 and DS05 -------------------------------------------------------------------------
A = pd.concat([pd.read_parquet(P_DIR / f) for f in ('23_transfer_classical.parquet', '26_transfer_dl.parquet')],
              ignore_index=True)
allu = A[A['setting'] == 'constant']
A = A[(A['split'] == 'test') & (~A['slope']) & A['representation'].isin(['residual', 'none'])].copy()
A = A[A['setting'].isin(['constant', 'zero_shot'])]
A['ae'] = (A['pred'] - A['frac']).abs()
rows = []
for scope, d in (('all flights', A), ('after warm-up', A[A['cycle'] > WARMUP])):
    mae = (d.groupby(['model', 'seed', 'dataset', 'unit'])['ae'].mean()
           .groupby(['model', 'dataset', 'unit']).mean().unstack('model'))
    ds = mae.index.get_level_values('dataset')
    for engines, m in (('39', mae), ('32, without DS02 and DS05', mae[~ds.isin(['DS02', 'DS05'])])):
        for name in ('RF', 'LSTM', 'LightGBM', 'XGBoost', 'Ridge', 'CNN1D'):
            rows.append(dict(scope=scope, engines=engines, model=name, **paired(m[name], m['Constant'])))
t3 = pd.DataFrame(rows)
t3.to_csv(OUT / '39_transfer_32_engines.csv', index=False)

# 4. late-life errors of the flight-count references --------------------------------------------------------
life = allu.groupby(['dataset', 'split', 'unit'])['cycle'].max()
dev_life = life.xs('dev', level='split').groupby('dataset').mean()
t = A[A['model'] == 'Constant'].copy()
t['source life'] = (1 - (t['cycle'] - 1) / (SOURCE_MEAN_LIFE - 1)).clip(0, 1)
t['target life'] = (1 - (t['cycle'] - 1) / (t['dataset'].map(dev_life) - 1)).clip(0, 1)
t['constant'] = t['pred']
rows = []
for name in ('constant', 'source life', 'target life'):
    e = t[name] - t['frac']
    late = e[t['frac'] <= 0.2]
    eng = e.abs().groupby([t['dataset'], t['unit']]).mean()
    rows.append(dict(reference=name, median_mae=eng.median(), late_steps=len(late), late_error=late.mean(),
                     late_share=(late > 0.1).mean(), late_mae=late.abs().mean(), late_early_share=(late < -0.1).mean()))
t4 = pd.DataFrame(rows)
t4.to_csv(OUT / '39_flight_count_late_life.csv', index=False)

if __name__ == '__main__':
    pd.set_option('display.width', 250, 'display.max_columns', 30)
    for x in (t1, cov, bins, t3, t4):
        print(x.round(4).to_string(index=False), '\n')
