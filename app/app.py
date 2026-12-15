"""RUL demo: pre-trained C-MAPSS models side by side on one engine. No training happens here."""
import json
import sys
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
import features  # noqa: E402  (same module as in the experiments)

try:
    import torch  # noqa: F401
    import dl  # noqa: E402
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

MODELS, DATA = ROOT / 'models', ROOT / 'data'
COLUMNS = ['unit', 'cycle', 'set1', 'set2', 'set3'] + [f's{i}' for i in range(1, 22)]
SUBSETS = {
    'FD001': 'one operating condition, one fault mode (HPC)',
    'FD002': 'six operating conditions, one fault mode (HPC)',
    'FD003': 'one operating condition, two fault modes (HPC, fan)',
    'FD004': 'six operating conditions, two fault modes (HPC, fan)',
}
CLASSICAL = ['XGBoost', 'LightGBM', 'RF']
DEEP = ['LSTM', 'CNN1D']
COLORS = {'True RUL': '#666666', 'XGBoost': '#257de0', 'LightGBM': '#2ca58d', 'RF': '#8a63d2',
          'LSTM': '#f47230', 'CNN1D': '#d4a017'}


# ---------- Loading (cached: each file is read once per session) ----------
@st.cache_resource
def load_bundle(subset):
    return joblib.load(MODELS / f'cmapss_{subset}_classical.joblib')


@st.cache_resource
def load_deep(subset, name):
    arch = json.loads((MODELS / 'best_params_dl_v2.json').read_text(encoding='utf-8'))[f'{subset}_{name}']['arch']
    prep = load_bundle(subset)['prep']
    model = dl.build_model(name, len(prep['sensors']), prep['window'], **arch)
    model.load_state_dict(torch.load(MODELS / f'dl_v2_{subset}_{name}_seed0.pt', map_location='cpu'))
    return model.eval()


def read_cmapss(source):
    return pd.read_csv(source, sep=r'\s+', header=None, names=COLUMNS)


@st.cache_data
def load_test_set(subset):
    test = read_cmapss(DATA / f'test_{subset}.txt')
    rul_last = pd.read_csv(DATA / f'RUL_{subset}.txt', sep=r'\s+', header=None).iloc[:, 0].to_numpy()
    return test, rul_last


# ---------- Preprocessing: the fitted C3 steps stored with the models ----------
def normalize(df, prep):
    """Assign the operating condition, then z-score each sensor with its condition's training statistics."""
    df = df.copy()
    cond = prep['cond_model']
    df['condition'] = 0 if cond is None else cond.predict(df[prep['settings']].to_numpy())
    stats = prep['norm_stats']
    for c in prep['sensors']:
        mean = df['condition'].map(stats[(c, 'mean')])
        std = df['condition'].map(stats[(c, 'std')])
        std = std.where(std > 1e-8, 1.0).fillna(1.0)
        df[c] = (df[c] - mean) / std
    return df


def predict_engine(engine, subset, use_deep):
    """Predicted RUL at every cycle of one engine for every model."""
    bundle = load_bundle(subset)
    prep = bundle['prep']
    norm = normalize(engine, prep).sort_values('cycle').reset_index(drop=True)
    feat = features.add_window_features(norm, prep['sensors'], prep['window'])
    X = prep['scaler'].transform(feat[prep['columns']])
    out = pd.DataFrame({'cycle': feat['cycle'].to_numpy()})
    for name in CLASSICAL:
        out[name] = bundle['models'][name].predict(X)

    if use_deep:
        a, w = norm[prep['sensors']].to_numpy(np.float32), prep['window']
        if len(a) >= w:                    # one window per cycle from cycle w on (as in training)
            Xw, rows = np.stack([a[e - w:e] for e in range(w, len(a) + 1)]), np.arange(w - 1, len(a))
        else:                              # short record: front-pad with the first cycle (as in the test set)
            Xw, rows = np.vstack([np.repeat(a[:1], w - len(a), axis=0), a])[None], np.array([len(a) - 1])
        for name in DEEP:
            col = np.full(len(a), np.nan)
            col[rows] = dl.predict(load_deep(subset, name), Xw, 'cpu')
            out[name] = col
    return out


# ---------- Page ----------
st.set_page_config(page_title='Aircraft engine RUL prediction', layout='wide')
st.title('Remaining useful life (RUL) prediction for aircraft engines')
st.caption('NASA C-MAPSS. Models were trained in advance with the settings of the paper (seed 0); nothing is trained on this page.')

with st.sidebar:
    subset = st.selectbox('Subset', list(SUBSETS), format_func=lambda s: f'{s}: {SUBSETS[s]}')
    source = st.radio('Engine data', ['Pick an engine from the test set', 'Upload a file'])
    available = CLASSICAL + (DEEP if HAS_TORCH else [])
    chosen = st.multiselect('Models to show', available, default=available)
    if not HAS_TORCH:
        st.warning('PyTorch is not installed: the deep models (LSTM, CNN1D) are hidden.')

true_last = None
if source == 'Pick an engine from the test set':
    test, rul_last = load_test_set(subset)
    units = sorted(test['unit'].unique())
    unit = st.sidebar.selectbox('Test engine', units)
    engine = test[test['unit'] == unit]
    true_last = int(rul_last[unit - 1])
else:
    up = st.sidebar.file_uploader('File in C-MAPSS format (26 whitespace-separated columns)', type=['txt', 'csv'])
    if up is None:
        st.info('Upload a file on the left. Format: engine id, cycle, 3 operating settings, 21 sensors; no header row.')
        st.stop()
    data = read_cmapss(up)
    unit = st.sidebar.selectbox('Engine', sorted(data['unit'].unique()))
    engine = data[data['unit'] == unit]
    known = st.sidebar.number_input('True RUL at the last cycle (leave 0 if unknown)', 0, 1000, 0)
    true_last = int(known) or None

if not chosen:
    st.info('Pick at least one model on the left.')
    st.stop()

pred = predict_engine(engine, subset, use_deep=any(m in DEEP for m in chosen))
cap = load_bundle(subset)['prep']['rul_cap']
last_cycle = int(pred['cycle'].max())

# Final-cycle summary
st.subheader(f'{subset}, engine {unit}: {len(pred)} cycles recorded')
cols = st.columns(len(chosen) + (1 if true_last is not None else 0))
if true_last is not None:
    cols[0].metric('True RUL (capped at 125)', f'{min(true_last, cap)}')
for c, name in zip(cols[-len(chosen):], chosen):
    p = float(pred[name].iloc[-1])
    delta = None if true_last is None else f'{p - min(true_last, cap):+.1f} ({"late" if p > min(true_last, cap) else "early"})'
    c.metric(name, f'{p:.1f}', delta, delta_color='inverse')

# RUL over the engine's life
long = pred.melt('cycle', value_vars=chosen, var_name='Series', value_name='RUL').dropna()
if true_last is not None:
    truth = pd.DataFrame({'cycle': pred['cycle'],
                          'RUL': np.minimum(true_last + last_cycle - pred['cycle'], cap), 'Series': 'True RUL'})
    long = pd.concat([truth, long], ignore_index=True)
series = [s for s in COLORS if s in long['Series'].unique()]
chart = (alt.Chart(long).mark_line(strokeWidth=2)
         .encode(x=alt.X('cycle:Q', title='Cycle'), y=alt.Y('RUL:Q', title='Remaining useful life (cycles)'),
                 color=alt.Color('Series:N', scale=alt.Scale(domain=series, range=[COLORS[s] for s in series]),
                                 title=None),
                 strokeDash=alt.condition(alt.datum.Series == 'True RUL', alt.value([6, 4]), alt.value([1, 0])),
                 tooltip=['Series', 'cycle', alt.Tooltip('RUL:Q', format='.1f')])
         .properties(height=420))
st.altair_chart(chart, width='stretch')
st.caption('A positive difference means the model predicts a longer remaining life than the truth (late, the unsafe direction). '
           'The deep models use a 30-cycle window, so their curves start at cycle 30. '
           'The true RUL is capped at 125, as in the training labels.')

with st.expander('Predictions per cycle'):
    st.dataframe(pred[['cycle'] + chosen].round(1), hide_index=True, width='stretch')
