"""N-CMAPSS loading helpers. Only W (flight conditions) and X_s (measured sensors) are model inputs."""
import os
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

# Colab default; set RUL_DATA_DIR to run elsewhere (files are found recursively)
DATA_DIR = Path(os.environ.get('RUL_DATA_DIR', '/content/drive/MyDrive/bitirme/veri'))
X_S_VARS = ['T24', 'T30', 'T48', 'T50', 'P15', 'P2', 'P21', 'P24', 'Ps30', 'P40', 'P50', 'Nf', 'Nc', 'Wf']
X_V_VARS = ['T40', 'P30', 'P45', 'W21', 'W22', 'W25', 'W31', 'W32', 'W48', 'W50',
            'SmFan', 'SmLPC', 'SmHPC', 'phi']
W_VARS = ['alt', 'Mach', 'TRA', 'T2']
DEV_UNITS_DS02 = [2, 5, 10, 16, 18, 20]
TEST_UNITS_DS02 = [11, 14, 15]

# C-MAPSS sensor ids and their physical names (Saxena et al., 2008)
CMAPSS_NAMES = {'s1': 'T2', 's2': 'T24', 's3': 'T30', 's4': 'T50', 's5': 'P2', 's6': 'P15',
                's7': 'P30', 's8': 'Nf', 's9': 'Nc', 's10': 'epr', 's11': 'Ps30', 's12': 'phi',
                's13': 'NRf', 's14': 'NRc', 's15': 'BPR', 's16': 'farB', 's17': 'htBleed',
                's18': 'Nf_dmd', 's19': 'PCNfR_dmd', 's20': 'W31', 's21': 'W32'}


def find_file(ds, data_dir=DATA_DIR):
    matches = sorted(Path(data_dir).rglob(f'N-CMAPSS_{ds}*.h5'))
    if not matches:
        raise FileNotFoundError(ds)
    return matches[0]


def _names(f, key):
    return [x.decode() if isinstance(x, bytes) else str(x) for x in np.array(f[key]).ravel()]


def load(ds, split='dev', every=1, data_dir=DATA_DIR):
    """A (unit, cycle, Fc, hs), W, X_s and RUL as one DataFrame; `every` keeps every n-th second."""
    with h5py.File(find_file(ds, data_dir), 'r') as f:
        parts = [np.asarray(f[f'A_{split}'][()][::every], dtype=np.float32),
                 np.asarray(f[f'W_{split}'][()][::every], dtype=np.float32),
                 np.asarray(f[f'X_s_{split}'][()][::every], dtype=np.float32),
                 np.asarray(f[f'Y_{split}'][()][::every], dtype=np.float32)]
        cols = _names(f, 'A_var') + _names(f, 'W_var') + _names(f, 'X_s_var') + ['RUL']
    df = pd.DataFrame(np.hstack(parts), columns=cols)
    for c in ('unit', 'cycle', 'Fc', 'hs', 'RUL'):
        df[c] = df[c].round().astype(np.int32)
    return df
