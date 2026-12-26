"""Two analyses of stored predictions added after all results were known (nothing is retrained).

1. Transfer after warm-up: the per-engine MAE, tests and late-life errors of the zero-shot study are
   recomputed without the first 15 flights of every test engine, the flights that enter the target baseline.
2. One-sided lower prediction bounds on C-MAPSS from the stored out-of-fold errors: signed errors
   (predicted minus true), Mondrian bins of the predicted RUL, finite-sample conformal quantile.

Usage: python reviewer_checks.py <predictions folder> <output folder>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta, wilcoxon

P_DIR, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
WARMUP = 15
FAMILIES = {'classical': ['Ridge', 'RF', 'XGBoost', 'LightGBM'], 'deep': ['LSTM', 'CNN1D']}
EDGES, LABELS = [0, 25, 50, 75, 100, np.inf], ['0-25', '25-50', '50-75', '75-100', '100+']


def holm(p):
    p = np.asarray(p, float)
    order, m, out, run = np.argsort(p), len(p), np.empty(len(p)), 0.0
    for i, j in enumerate(order):
        run = max(run, (m - i) * p[j])
        out[j] = min(run, 1.0)
    return out


def transfer(d, scope):
    d = d.assign(err=d['pred'] - d['frac'])
    d['ae'] = d['err'].abs()
    eng = (d.groupby(['label', 'seed', 'dataset', 'unit'])['ae'].mean()
           .groupby(['label', 'dataset', 'unit']).mean().unstack('label'))
    assert len(eng) == 39 and eng.notna().all().all()
    late = d[d['frac'] <= 0.2].groupby('label')['err'].agg(late_error='mean', late_share=lambda e: (e > 0.1).mean())
    sub = eng.groupby('dataset').mean()
    c, rows = eng['Constant'], []
    for lab in eng.columns:
        rows.append(dict(scope=scope, label=lab, median_mae=eng[lab].median(), better=int((eng[lab] < c).sum()),
                         better_subsets=int((sub[lab] < sub['Constant']).sum()),
                         p=np.nan if lab == 'Constant' else wilcoxon(eng[lab], c).pvalue,
                         p_vs_rf=np.nan if lab == 'ZS RF' else wilcoxon(eng[lab], eng['ZS RF']).pvalue,
                         better_than_rf=int((eng[lab] < eng['ZS RF']).sum()),
                         late_error=late.loc[lab, 'late_error'], late_share=late.loc[lab, 'late_share']))
    t = pd.DataFrame(rows).set_index('label')
    for models in FAMILIES.values():
        k = [f'ZS {m}' for m in models]
        t.loc[k, 'p_holm'] = holm(t.loc[k, 'p'])
    k = ['ZS LSTM', 'ZS CNN1D']
    t.loc[k, 'p_vs_rf_holm'] = holm(t.loc[k, 'p_vs_rf'])
    return t.reset_index()


A = pd.concat([pd.read_parquet(P_DIR / f) for f in ('23_transfer_classical.parquet', '26_transfer_dl.parquet')],
              ignore_index=True)
A = A[(A['split'] == 'test') & (~A['slope']) & A['representation'].isin(['residual', 'none'])].copy()
A['label'] = A['setting'].map(dict(constant='', zero_shot='ZS ', in_domain='ID ')) + A['model']
first = A.groupby(['dataset', 'unit'])['cycle'].transform('min')
rest = A[A['cycle'] >= first + WARMUP]
one = A[A['label'] == 'Constant'].drop_duplicates(['dataset', 'unit', 'cycle'])
n = one.groupby(['dataset', 'unit']).size()
print('test flights', len(one), 'left after warm-up', int((n - WARMUP).sum()), 'shortest', n.min(), 'first cycle', first.min(), first.max())
tr = pd.concat([transfer(A, 'all flights'), transfer(rest, 'after warm-up')])
tr.to_csv(OUT / '38_transfer_after_warmup.csv', index=False)


def upper_q(res, alpha):
    k = int(np.ceil((len(res) + 1) * (1 - alpha)))
    return np.inf if k > len(res) else float(np.sort(res)[k - 1])


iv = pd.read_parquet(P_DIR / '30_conformal_intervals.parquet')
te_all = iv[(iv['method'] == 'mondrian') & (iv['alpha'] == 0.1)]
oof = pd.concat([pd.read_parquet(P_DIR / f'29_conformal_oof_{m}.parquet') for m in ('XGBoost', 'LSTM')])
parts = []
for (subset, model, seed), cal in oof.groupby(['subset', 'model', 'seed']):
    te = te_all[(te_all['subset'] == subset) & (te_all['model'] == model) & (te_all['seed'] == seed)]
    r = (cal['y_pred'] - cal['y_true']).to_numpy()
    cb, tb = np.digitize(cal['y_pred'], EDGES[1:-1]), np.digitize(te['y_pred'], EDGES[1:-1])
    for alpha in (0.10, 0.05):
        q = {b: upper_q(r[cb == b], alpha) for b in range(5)}
        margin = np.array([q[b] for b in tb])
        lo = np.maximum(te['y_pred'].to_numpy() - margin, 0)
        parts.append(te[['subset', 'model', 'seed', 'unit', 'y_true', 'y_pred', 'true_bin']].assign(
            alpha=alpha, margin=margin, lower=lo, ok=te['y_true'].to_numpy() >= lo))
lb = pd.concat(parts, ignore_index=True)
s = (lb.groupby(['alpha', 'subset', 'model', 'seed']).agg(coverage=('ok', 'mean'), margin=('margin', 'mean'), n=('ok', 'size'))
     .groupby(['alpha', 'subset', 'model']).agg(coverage=('coverage', 'mean'), cov_min=('coverage', 'min'),
                                                cov_max=('coverage', 'max'), margin=('margin', 'mean'), n=('n', 'first')).reset_index())
k = s['coverage'] * s['n']                         # mean number of covered engines over seeds (not an integer)
s['ci_low'], s['ci_high'] = beta.ppf(0.025, k, s['n'] - k + 1), beta.ppf(0.975, k + 1, s['n'] - k)
s.to_csv(OUT / '38_lower_bound_summary.csv', index=False)
b = lb.groupby(['alpha', 'model', 'subset', 'true_bin']).agg(coverage=('ok', 'mean'), n=('unit', 'nunique')).reset_index()
b.to_csv(OUT / '38_lower_bound_by_true_rul.csv', index=False)
if __name__ == '__main__':
    pd.set_option('display.width', 220)
    print(tr.round(4).to_string(index=False)); print(s.round(3).to_string(index=False))
    print(b.pivot_table(index=['alpha', 'model', 'subset'], columns='true_bin', values='coverage')[LABELS].round(2).to_string())
    print(b[(b.alpha == .1) & (b.model == 'LSTM')].pivot_table(index='subset', columns='true_bin', values='n')[LABELS].to_string())
