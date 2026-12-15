"""Healthy-baseline residuals: measured sensor value minus what a healthy engine shows in the same condition."""
import numpy as np
from lightgbm import LGBMRegressor


def first_flights_mask(df, k, unit_col='unit', cycle_col='cycle'):
    """True for the first k cycles (flights) of every unit; these are assumed healthy."""
    first = df.groupby(unit_col)[cycle_col].transform('min')
    return df[cycle_col] < first + k


def fit_healthy_models(df, sensors, conditions, healthy_mask, seed=0):
    """One regressor per sensor: operating condition -> sensor value, fitted on healthy rows only."""
    healthy = df[healthy_mask]
    X = healthy[conditions].to_numpy()
    models, scales = {}, {}
    for s in sensors:
        m = LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=63,
                          random_state=seed, verbose=-1, n_jobs=-1)
        m.fit(X, healthy[s].to_numpy())
        resid = healthy[s].to_numpy() - m.predict(X)
        models[s] = m
        scales[s] = float(np.std(resid)) if np.std(resid) > 0 else 1.0
    return models, scales


def add_residuals(df, models, scales, conditions):
    """Add `<sensor>_res` columns: (measured - expected healthy value) / healthy residual std."""
    out = df.copy()
    X = df[conditions].to_numpy()
    for s, m in models.items():
        out[f'{s}_res'] = (df[s].to_numpy() - m.predict(X)) / scales[s]
    return out
