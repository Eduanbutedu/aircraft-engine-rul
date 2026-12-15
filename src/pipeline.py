"""Builds model-ready C-MAPSS datasets for the classical-model experiments."""
import numpy as np
from sklearn.preprocessing import MinMaxScaler

import cmapss
import features

CONFIGS = ['C0_baseline', 'C1_cond_norm', 'C2_window', 'C3_cond_norm_window']


def build_dataset(subset, config, window=30):
    """Return X_train, y_train, X_test, y_test, train unit ids, test unit ids."""
    train, test, rul_true = cmapss.load_subset(subset)
    train = cmapss.add_rul(train)
    y_test = np.minimum(rul_true, cmapss.RUL_CAP)
    sensors = list(cmapss.SENSORS)

    if config in ('C1_cond_norm', 'C3_cond_norm_window'):
        cond_model = features.fit_condition_model(train, cmapss.N_CONDITIONS[subset])
        train = features.assign_condition(train, cond_model)
        test = features.assign_condition(test, cond_model)
        train, test = features.normalize_by_condition(train, test, sensors)
        cols = list(sensors)
    else:
        cols = cmapss.SETTINGS + sensors

    if config in ('C2_window', 'C3_cond_norm_window'):
        train = features.add_window_features(train, sensors, window)
        test = features.add_window_features(test, sensors, window)
        cols += features.window_feature_names(sensors)

    test_last = cmapss.last_cycles(test)
    scaler = MinMaxScaler().fit(train[cols])
    return (scaler.transform(train[cols]), train['RUL'].to_numpy(),
            scaler.transform(test_last[cols]), y_test,
            train['unit'].to_numpy(), test_last['unit'].to_numpy())
