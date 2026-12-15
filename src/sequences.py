"""Sliding-window sequences for deep learning models on C-MAPSS."""
import numpy as np

import cmapss
import features


def _prepare(subset):
    """Load a subset, add RUL labels and apply per-condition normalisation."""
    train, test, rul_true = cmapss.load_subset(subset)
    train = cmapss.add_rul(train)
    sensors = list(cmapss.SENSORS)
    cond_model = features.fit_condition_model(train, cmapss.N_CONDITIONS[subset])
    train = features.assign_condition(train, cond_model)
    test = features.assign_condition(test, cond_model)
    train, test = features.normalize_by_condition(train, test, sensors)
    return train, test, rul_true, sensors


def make_train_windows(df, columns, window):
    """Every window of `window` consecutive cycles; the label is the RUL at the last cycle."""
    X, y, units = [], [], []
    for unit, g in df.groupby('unit'):
        g = g.sort_values('cycle')
        a = g[columns].to_numpy(np.float32)
        r = g['RUL'].to_numpy(np.float32)
        for end in range(window, len(a) + 1):
            X.append(a[end - window:end])
            y.append(r[end - 1])
            units.append(unit)
    return np.stack(X), np.asarray(y, dtype=np.float32), np.asarray(units)


def make_last_windows(df, columns, window):
    """Last `window` cycles of each unit; shorter units are front-padded with their first row."""
    X, units, n_padded = [], [], 0
    for unit, g in df.groupby('unit'):
        a = g.sort_values('cycle')[columns].to_numpy(np.float32)
        if len(a) < window:
            a = np.vstack([np.repeat(a[:1], window - len(a), axis=0), a])
            n_padded += 1
        X.append(a[-window:])
        units.append(unit)
    return np.stack(X), np.asarray(units), n_padded


def build_sequences(subset, window=30):
    train, test, rul_true, sensors = _prepare(subset)
    X_tr, y_tr, u_tr = make_train_windows(train, sensors, window)
    X_te, u_te, n_padded = make_last_windows(test, sensors, window)
    y_te = np.minimum(rul_true, cmapss.RUL_CAP).astype(np.float32)
    return dict(X_train=X_tr, y_train=y_tr, units_train=u_tr,
                X_test=X_te, y_test=y_te, units_test=u_te,
                n_padded=n_padded, features=sensors)
