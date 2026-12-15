"""Operating-condition normalisation and rolling-window features."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

SETTINGS = ['set1', 'set2', 'set3']


def fit_condition_model(train, n_conditions, seed=42):
    """Identify operating conditions from the settings (fitted on training data only)."""
    if n_conditions == 1:
        return None
    return KMeans(n_clusters=n_conditions, n_init=10,
                  random_state=seed).fit(train[SETTINGS].to_numpy())


def assign_condition(df, model):
    df = df.copy()
    df['condition'] = 0 if model is None else model.predict(df[SETTINGS].to_numpy())
    return df


def normalize_by_condition(train, test, columns):
    """Per-condition z-score; statistics come from the training data only."""
    stats = train.groupby('condition')[columns].agg(['mean', 'std'])
    out = []
    for df in (train, test):
        df = df.copy()
        for c in columns:
            mean = df['condition'].map(stats[(c, 'mean')])
            std = df['condition'].map(stats[(c, 'std')])
            std = std.where(std > 1e-8, 1.0).fillna(1.0)
            df[c] = (df[c] - mean) / std
        out.append(df)
    return out[0], out[1]


def window_feature_names(columns):
    return [f'{c}_{s}' for c in columns for s in ('mean', 'std', 'slope')]


def add_window_features(df, columns, window=30):
    """Rolling mean, standard deviation and linear slope over the last `window` cycles."""
    df = df.sort_values(['unit', 'cycle']).reset_index(drop=True)
    unit = df['unit']
    t = df['cycle'].astype(float)

    def rolling_sum(s):
        return s.groupby(unit).transform(lambda x: x.rolling(window, min_periods=1).sum())

    n = rolling_sum(pd.Series(1.0, index=df.index))
    st, stt = rolling_sum(t), rolling_sum(t * t)
    denom = n * stt - st ** 2

    new = {}
    for c in columns:
        x = df[c].astype(float)
        sx, sxx, stx = rolling_sum(x), rolling_sum(x * x), rolling_sum(t * x)
        mean = sx / n
        new[f'{c}_mean'] = mean
        new[f'{c}_std'] = np.sqrt((sxx / n - mean ** 2).clip(lower=0))
        new[f'{c}_slope'] = np.where(denom > 0, (n * stx - st * sx) / denom.where(denom > 0, 1.0), 0.0)
    return pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)
