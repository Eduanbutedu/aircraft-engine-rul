"""Zero-shot transfer C-MAPSS (FD002 + FD004) -> N-CMAPSS on a shared representation.

Only the six sensors measured in both simulations are used. Each domain gets its own healthy
baseline from the first K cycles / flights of its own engines (no RUL labels), and the target
is the remaining life fraction RUL / RUL at the first step, which is defined in both domains.

Units: every representation column is divided by the std of its per-step (cycle / flight) mean
over the healthy steps of that domain, so one unit means healthy step-to-step noise in both
domains. (A C-MAPSS cycle is a single row; an N-CMAPSS flight is the mean of many rows, so a
row-level scale is not comparable across domains.)
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import cmapss
import ncmapss
import residuals

COMMON = ['T24', 'T30', 'T50', 'Nf', 'Nc', 'Ps30']
RES = [f'{s}_res' for s in COMMON]
CM_ID = {name: sid for sid, name in ncmapss.CMAPSS_NAMES.items()}
SOURCE_SUBSETS = ['FD002', 'FD004']
UNIT_OFFSET = {'FD002': 2000, 'FD004': 4000}      # keeps unit ids unique after concatenation
K_HEALTHY, WINDOW, EVERY = 15, 10, 10


def load_source():
    """C-MAPSS FD002 + FD004 training engines with uncapped RUL, settings and the six common sensors."""
    frames = []
    for fd in SOURCE_SUBSETS:
        tr, _, _ = cmapss.load_subset(fd)
        tr = tr.rename(columns={CM_ID[s]: s for s in COMMON})
        tr['unit'] = tr['unit'] + UNIT_OFFSET[fd]
        tr['subset'] = fd
        tr['RUL'] = tr.groupby('unit')['cycle'].transform('max') - tr['cycle']
        frames.append(tr[['subset', 'unit', 'cycle', 'RUL'] + cmapss.SETTINGS + COMMON])
    return pd.concat(frames, ignore_index=True)


def load_target(ds, every=EVERY):
    """N-CMAPSS dev and test engines (0.1 Hz) with W, the six common sensors and RUL in flights."""
    frames = [ncmapss.load(ds, split, every=every).assign(split=split) for split in ('dev', 'test')]
    df = pd.concat(frames, ignore_index=True)
    return df[['split', 'unit', 'cycle', 'Fc', 'RUL'] + ncmapss.W_VARS + COMMON]


def _healthy_mask(df, fit_units, k):
    return residuals.first_flights_mask(df, k) & df['unit'].isin(fit_units)


def _step_rescale(out, fit_units, k):
    """Divide every representation column by the std of its per-step mean over the healthy steps."""
    mask = _healthy_mask(out, fit_units, k)
    sd = out.loc[mask].groupby(['unit', 'cycle'])[RES].mean().std()
    for c in RES:
        out[c] = out[c] / (float(sd[c]) if sd[c] > 0 else 1.0)
    return out


def represent(df, conditions, fit_units, representation, k=K_HEALTHY, seed=0):
    """Add `<sensor>_res`. Healthy rows = first k cycles/flights of `fit_units` (no RUL labels used)."""
    mask = _healthy_mask(df, fit_units, k)
    if representation == 'residual':
        models, scales = residuals.fit_healthy_models(df, COMMON, conditions, mask, seed=seed)
        out = residuals.add_residuals(df, models, scales, conditions)
    elif representation == 'zscore':
        out, healthy = df.copy(), df.loc[mask, COMMON]
        for s in COMMON:
            sd = float(healthy[s].std())
            out[f'{s}_res'] = (df[s] - healthy[s].mean()) / (sd if sd > 0 else 1.0)
    else:
        raise ValueError(representation)
    return _step_rescale(out, fit_units, k)


def to_steps(df):
    """One row per cycle (C-MAPSS) or flight (N-CMAPSS) with the life-fraction target."""
    keys = [c for c in ('subset', 'split') if c in df.columns] + ['unit', 'cycle']
    g = df.groupby(keys, sort=True)
    steps = g[RES].mean()
    steps['RUL'] = g['RUL'].first()
    if 'Fc' in df.columns:
        steps['Fc'] = g['Fc'].first()
    steps = steps.reset_index()
    steps['frac'] = steps['RUL'] / steps.groupby('unit')['RUL'].transform('max')
    return steps


def window_features(steps, w=WINDOW):
    """Mean, std and slope of each representation column over the last w steps of the same engine."""
    steps = steps.sort_values(['unit', 'cycle']).reset_index(drop=True)
    units = steps['unit']

    def rsum(v):
        return v.groupby(units).rolling(w, min_periods=1).sum().reset_index(level=0, drop=True)

    t = steps['cycle'].astype(float)
    n, st, stt = rsum(pd.Series(1.0, index=steps.index)), rsum(t), rsum(t * t)
    den = n * stt - st ** 2
    for c in RES:
        y = steps[c].astype(float)
        sy, syy, sty = rsum(y), rsum(y * y), rsum(t * y)
        steps[f'{c}_mean'] = sy / n
        var = (syy - sy ** 2 / n) / (n - 1).where(n > 1, 1.0)
        steps[f'{c}_std'] = np.sqrt(var.clip(lower=0)).where(n > 1, 0.0)
        steps[f'{c}_slope'] = ((n * sty - st * sy) / den.where(den > 0, 1.0)).where(den > 0, 0.0)
    return steps


def feature_names(slope=False):
    names = [f'{c}_{stat}' for c in RES for stat in ('mean', 'std')]
    return names + ([f'{c}_slope' for c in RES] if slope else [])


def evaluate(steps, pred):
    """Life-fraction metrics; predictions are clipped to [0, 1]."""
    y, u = steps['frac'].to_numpy(), steps['unit'].to_numpy()
    p = np.clip(np.asarray(pred, dtype=float), 0.0, 1.0)
    late = y <= 0.2
    rhos = []
    for k in np.unique(u):
        m = u == k
        rhos.append(spearmanr(y[m], p[m])[0] if np.std(p[m]) > 0 else np.nan)
    return dict(rmse=cmapss.rmse(y, p), mae=cmapss.mae(y, p), rmse_last20=cmapss.rmse(y[late], p[late]),
                spearman=float(np.nanmean(rhos)) if not np.all(np.isnan(rhos)) else np.nan,
                n_units=len(np.unique(u)), n_steps=len(y))
