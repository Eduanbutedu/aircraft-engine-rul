"""Export the C3 preprocessing and the XGBoost and LightGBM models of each subset for in-browser inference.

Usage (from the repository root, with the versions in requirements.txt):
    python rul-site/scripts/export_models.py app rul-site/public [reference_dir]

Needs app/models/cmapss_FD00x_classical.joblib and app/data/test_FD00x.txt, RUL_FD00x.txt.
Writes into <public>/models/:
  <subset>.json  preprocessing parameters, column order, section offsets of the binary file
  <subset>.bin   tree arrays (little endian): Float64 sections first, then Float32/Int32, Int16, Int8
and into <public>/samples/ the raw test records of the featured engines with their true RUL.
With a reference_dir it also writes the Python predictions for every cycle of every test engine
(reference_dir/<subset>.csv), which scripts/check_infer.ts compares with the JavaScript port.
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

APP = Path(sys.argv[1])          # folder with models/, data/, src/
PUBLIC = Path(sys.argv[2])
OUT, SAMPLES = PUBLIC / 'models', PUBLIC / 'samples'
REF = Path(sys.argv[3]) if len(sys.argv) > 3 else None
FEATURED = {'FD001': [49, 81], 'FD002': [65, 80], 'FD003': [24, 94, 16], 'FD004': [102, 135]}   # as in src/data/summary.ts
sys.path.insert(0, str(APP / 'src'))
import features  # noqa: E402

COLUMNS = ['unit', 'cycle', 'set1', 'set2', 'set3'] + [f's{i}' for i in range(1, 22)]


def xgb_arrays(model):
    raw = json.loads(model.get_booster().save_raw('json'))
    trees = raw['learner']['gradient_booster']['model']['trees']
    feat, left, right, val, roots = [], [], [], [], []
    for t in trees:
        roots.append(len(feat))
        lc, rc = t['left_children'], t['right_children']
        for k in range(len(lc)):
            leaf = lc[k] == -1
            feat.append(-1 if leaf else t['split_indices'][k])
            left.append(-1 if leaf else lc[k])
            right.append(-1 if leaf else rc[k])
            val.append(t['split_conditions'][k])   # threshold, or leaf value for leaves
    base = float(raw['learner']['learner_model_param']['base_score'].strip('[]'))
    return dict(feat=np.array(feat, np.int8), left=np.array(left, np.int16), right=np.array(right, np.int16),
                val=np.array(val, np.float32), roots=np.array(roots, np.int32)), base


def lgb_arrays(model):
    dump = model.booster_.dump_model()
    feat, left, right, val, roots = [], [], [], [], []
    for t in dump['tree_info']:
        start = len(feat)
        roots.append(start)

        def walk(nd):
            k = len(feat)
            feat.append(-1); left.append(-1); right.append(-1); val.append(0.0)
            if 'split_index' in nd:
                assert nd['decision_type'] == '<=' and nd['missing_type'] == 'None'
                feat[k] = nd['split_feature']
                val[k] = nd['threshold']
                left[k] = walk(nd['left_child']) - start
                right[k] = walk(nd['right_child']) - start
            else:
                val[k] = nd['leaf_value']
            return k
        walk(t['tree_structure'])
    return dict(feat=np.array(feat, np.int8), left=np.array(left, np.int16), right=np.array(right, np.int16),
                val=np.array(val, np.float64), roots=np.array(roots, np.int32))


def pack(sections):
    """Concatenate arrays, widest element type first so every section stays aligned."""
    order = sorted(sections, key=lambda k: -sections[k].itemsize)
    blob, meta, off = [], {}, 0
    for k in order:
        a = np.ascontiguousarray(sections[k]).astype(sections[k].dtype.newbyteorder('<'))
        meta[k] = {'offset': off, 'length': int(a.size), 'type': a.dtype.name}
        blob.append(a.tobytes())
        off += a.nbytes
    return b''.join(blob), meta


def reference(bundle, subset):
    prep = bundle['prep']
    test = pd.read_csv(APP / 'data' / f'test_{subset}.txt', sep=r'\s+', header=None, names=COLUMNS)
    df = test.copy()
    cond = prep['cond_model']
    df['condition'] = 0 if cond is None else cond.predict(df[prep['settings']].to_numpy())
    stats = prep['norm_stats']
    for c in prep['sensors']:
        mean, std = df['condition'].map(stats[(c, 'mean')]), df['condition'].map(stats[(c, 'std')])
        std = std.where(std > 1e-8, 1.0).fillna(1.0)
        df[c] = (df[c] - mean) / std
    feat = features.add_window_features(df, prep['sensors'], prep['window'])
    X = prep['scaler'].transform(feat[prep['columns']])
    return pd.DataFrame({
        'unit': feat['unit'], 'cycle': feat['cycle'], 'condition': feat['condition'],
        'XGBoost': bundle['models']['XGBoost'].predict(X), 'LightGBM': bundle['models']['LightGBM'].predict(X),
        **{f'x{i}': X[:, i] for i in (0, 14, 15, 16, 55)},   # a few scaled features to localise mismatches
    })


OUT.mkdir(parents=True, exist_ok=True)
SAMPLES.mkdir(parents=True, exist_ok=True)
if REF:
    REF.mkdir(parents=True, exist_ok=True)
truth = {}
for subset in ['FD001', 'FD002', 'FD003', 'FD004']:
    bundle = joblib.load(APP / 'models' / f'cmapss_{subset}_classical.joblib')
    prep = bundle['prep']
    xa, base = xgb_arrays(bundle['models']['XGBoost'])
    la = lgb_arrays(bundle['models']['LightGBM'])
    sections = {f'xgb_{k}': v for k, v in xa.items()} | {f'lgb_{k}': v for k, v in la.items()}
    blob, offsets = pack(sections)
    (OUT / f'{subset}.bin').write_bytes(blob)

    cond = prep['cond_model']
    stats = prep['norm_stats']
    meta = {
        'subset': subset, 'seed': bundle['seed'], 'versions': bundle['versions'],
        'window': prep['window'], 'rulCap': prep['rul_cap'], 'sensors': prep['sensors'], 'columns': prep['columns'],
        'centers': None if cond is None else cond.cluster_centers_.tolist(),
        'normMean': [[float(stats.loc[k, (c, 'mean')]) for c in prep['sensors']] for k in stats.index],
        'normStd': [[float(stats.loc[k, (c, 'std')]) for c in prep['sensors']] for k in stats.index],
        'scaleMin': prep['scaler'].min_.tolist(), 'scale': prep['scaler'].scale_.tolist(),
        'xgb': {'base': base, 'trees': int(xa['roots'].size)},
        'lgb': {'trees': int(la['roots'].size)},
        'sections': offsets,
    }
    assert list(stats.index) == list(range(len(stats.index)))
    (OUT / f'{subset}.json').write_text(json.dumps(meta, separators=(',', ':')))

    # sample engines: the original text lines, unchanged
    lines = (APP / 'data' / f'test_{subset}.txt').read_text().splitlines()
    keep = [ln for ln in lines if ln.split() and int(ln.split()[0]) in FEATURED[subset]]
    (SAMPLES / f'{subset}.txt').write_text('\n'.join(ln.strip() for ln in keep) + '\n')
    rul = (APP / 'data' / f'RUL_{subset}.txt').read_text().split()
    truth[subset] = {str(u): int(rul[u - 1]) for u in FEATURED[subset]}

    if REF:
        ref = reference(bundle, subset)
        ref.to_csv(REF / f'{subset}.csv', index=False, float_format='%.17g')
    print(subset, 'bin', len(blob), 'bytes; xgb nodes', xa['feat'].size, 'lgb nodes', la['feat'].size, '; sample lines', len(keep))

(SAMPLES / 'truth.json').write_text(json.dumps(truth, indent=1))
