"""C-MAPSS data loading, RUL labelling and evaluation metrics."""
import os
from pathlib import Path

import numpy as np
import pandas as pd

# Colab default; set RUL_DATA_DIR to run elsewhere (files are found recursively)
DATA_DIR = Path(os.environ.get('RUL_DATA_DIR', '/content/drive/MyDrive/bitirme/veri'))
COLUMNS = ['unit', 'cycle', 'set1', 'set2', 'set3'] + [f's{i}' for i in range(1, 22)]
SETTINGS = ['set1', 'set2', 'set3']
# 14 informative sensors commonly used in the literature (also used in the CETA paper)
SENSORS = ['s2', 's3', 's4', 's7', 's8', 's9', 's11', 's12',
           's13', 's14', 's15', 's17', 's20', 's21']
SUBSETS = ['FD001', 'FD002', 'FD003', 'FD004']
N_CONDITIONS = {'FD001': 1, 'FD002': 6, 'FD003': 1, 'FD004': 6}
RUL_CAP = 125


def _find(name, data_dir=DATA_DIR):
    matches = sorted(Path(data_dir).rglob(name))
    if not matches:
        raise FileNotFoundError(name)
    return matches[0]


def load_subset(subset, data_dir=DATA_DIR):
    """Return train and test DataFrames and the true RUL of each test unit."""
    def read(name):
        return pd.read_csv(_find(name, data_dir), sep=r'\s+', header=None, names=COLUMNS)
    train = read(f'train_{subset}.txt')
    test = read(f'test_{subset}.txt')
    rul_true = pd.read_csv(_find(f'RUL_{subset}.txt', data_dir), sep=r'\s+',
                           header=None).iloc[:, 0].to_numpy()
    return train, test, rul_true


def add_rul(train, cap=RUL_CAP):
    """Add a piecewise-linear RUL target."""
    df = train.copy()
    df['RUL'] = df.groupby('unit')['cycle'].transform('max') - df['cycle']
    if cap is not None:
        df['RUL'] = df['RUL'].clip(upper=cap)
    return df


def last_cycles(test):
    """Last recorded cycle of each test unit, sorted by unit id."""
    return test.groupby('unit').last().reset_index()


def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def mae(y_true, y_pred):
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def nasa_score(y_true, y_pred):
    """Asymmetric scoring function; late predictions (y_pred > y_true) cost more."""
    d = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))
