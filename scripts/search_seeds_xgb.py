"""Step 13, XGBoost part: the FD002 search repeated with sampler seeds 0-3 (protocol 41)."""
import json, sys, time, zlib
from pathlib import Path
import numpy as np, pandas as pd, optuna
from optuna.samplers import TPESampler
from sklearn.model_selection import GroupKFold
from xgboost import XGBRegressor
import cmapss, pipeline
optuna.logging.set_verbosity(optuna.logging.WARNING)
IN, OUT = Path(sys.argv[1]), Path(sys.argv[2])
N_TRIALS, N_FOLDS, FINAL, SAMPLER = 30, 3, [0, 1, 2, 3, 4], [0, 1, 2, 3]
CONFIG, SUBSET = 'C3_cond_norm_window', 'FD002'


def suggest(trial):                                     # as in notebook 02, step 2
    return dict(
        n_estimators=trial.suggest_int('n_estimators', 100, 1000, step=50),
        learning_rate=trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
        max_depth=trial.suggest_int('max_depth', 3, 10),
        min_child_weight=trial.suggest_float('min_child_weight', 1.0, 50.0, log=True),
        subsample=trial.suggest_float('subsample', 0.5, 1.0),
        colsample_bytree=trial.suggest_float('colsample_bytree', 0.3, 1.0),
        reg_lambda=trial.suggest_float('reg_lambda', 1e-3, 10.0, log=True))


def model(params, seed=42):
    return XGBRegressor(**params, random_state=seed, verbosity=0, n_jobs=-1, tree_method='hist')


X, y, X_te, y_te, g, units = pipeline.build_dataset(SUBSET, CONFIG)
FOLDS = list(GroupKFold(N_FOLDS).split(X, y, g))
_f = np.zeros(len(y), int)
for _k, (_, _b) in enumerate(FOLDS):
    _f[_b] = _k
_u = pd.Series(_f).groupby(g).first().to_numpy().astype('u1')
# GroupKFold breaks ties between engines of equal length with a CPU-dependent sort; the main study used the AVX2 order.
# On an AVX-512 machine set NPY_DISABLE_CPU_FEATURES=X86_V4 before starting Python.
assert zlib.crc32(_u.tobytes()) == 2567487123, 'folds differ from the main study'


def cv(params):
    p = np.zeros(len(y))
    for a, b in FOLDS:
        p[b] = model(params).fit(X[a], y[a]).predict(X[b])
    return cmapss.rmse(y, p)


def final(params, sampler):
    return pd.concat([pd.DataFrame(dict(subset=SUBSET, model='XGBoost', sampler_seed=sampler, seed=s, unit=units, y_true=y_te,
                                        y_pred=model(params, s).fit(X, y).predict(X_te))) for s in FINAL])


old = json.loads((IN / 'best_params_classical.json').read_text())[f'{SUBSET}_XGBoost']
st = pd.read_parquet(IN / '03_classical_final.parquet')
st = st[(st.subset == SUBSET) & (st.model == 'XGBoost') & (st.variant == 'tuned')].sort_values(['seed', 'unit'])
re = final(old['params'], 42).sort_values(['seed', 'unit'])
print('reproduction: max |diff| in predictions', float(np.abs(re.y_pred.to_numpy() - st.y_pred.to_numpy()).max()),
      '| CV RMSE stored', old['cv_rmse'], 'recomputed', cv(old['params']), flush=True)
preds, best = [st.assign(sampler_seed=42)[list(re.columns)]], [dict(model='XGBoost', sampler_seed=42, cv_rmse=old['cv_rmse'], params=old['params'])]
for s in SAMPLER:
    t = time.time()
    study = optuna.create_study(study_name=f'{SUBSET}_XGBoost_s{s}', storage=f'sqlite:///{OUT}/41_optuna_xgb.db', load_if_exists=True,
                                direction='minimize', sampler=TPESampler(seed=s))
    assert len(study.trials) in (0, N_TRIALS), 'a half-finished search must be restarted, not resumed'
    if not study.trials:
        study.optimize(lambda tr: cv(suggest(tr)), n_trials=N_TRIALS)
    best.append(dict(model='XGBoost', sampler_seed=s, cv_rmse=study.best_value, params=study.best_params))
    preds.append(final(study.best_params, s))
    print(f'sampler seed {s}: CV RMSE {study.best_value:.4f} ({(time.time() - t) / 60:.1f} min)', flush=True)
(OUT / '41_best_params_xgb.json').write_text(json.dumps(best, indent=2))
pd.concat(preds).to_parquet(OUT / '41_search_seeds_xgb.parquet', index=False)
