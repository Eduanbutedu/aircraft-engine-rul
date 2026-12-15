"""Hybrid feature selection: mutual-information filter, redundancy removal and an
importance-ranked wrapper whose size is chosen by inner GroupKFold CV.

Every step only uses the rows passed in, so calling it inside a CV fold keeps the fold clean."""
import numpy as np
from lightgbm import LGBMRegressor
from sklearn.feature_selection import mutual_info_regression
from sklearn.model_selection import GroupKFold

K_GRID = (5, 10, 15, 20, 25, 30, 40)


def mi_filter(X, y, rel_threshold=0.05, max_rows=20000, seed=0):
    """Keep non-constant features whose mutual information is at least `rel_threshold` x the best."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(y), size=min(max_rows, len(y)), replace=False)
    mi = mutual_info_regression(X[idx], y[idx], random_state=seed)
    keep = [i for i in range(X.shape[1]) if X[:, i].std() > 1e-8 and mi[i] >= rel_threshold * mi.max()]
    return keep, mi


def drop_redundant(X, keep, mi, corr_threshold=0.95):
    """Walk features from most to least informative; skip one if it is highly correlated with a kept one."""
    order = sorted(keep, key=lambda i: -mi[i])
    corr = np.nan_to_num(np.abs(np.corrcoef(X[:, order], rowvar=False)))
    pos = {f: a for a, f in enumerate(order)}
    selected = []
    for i in order:
        if all(corr[pos[i], pos[j]] <= corr_threshold for j in selected):
            selected.append(i)
    return selected


def _lgbm(seed):
    return LGBMRegressor(n_estimators=300, learning_rate=0.05, random_state=seed,
                         verbose=-1, n_jobs=-1, importance_type='gain')


def importance_rank(X, y, cols, seed=0):
    model = _lgbm(seed).fit(X[:, cols], y)
    return [cols[i] for i in np.argsort(-model.feature_importances_)]


def choose_k(X, y, groups, ranked, k_grid=K_GRID, n_folds=3, seed=0, tol=0.01):
    """Inner GroupKFold CV over k; returns the smallest k within `tol` of the best RMSE."""
    ks = sorted({k for k in k_grid if k < len(ranked)} | {len(ranked)})
    scores = {}
    for k in ks:
        cols = ranked[:k]
        sq, n = 0.0, 0
        for tr, va in GroupKFold(n_folds).split(X, y, groups):
            p = _lgbm(seed).fit(X[tr][:, cols], y[tr]).predict(X[va][:, cols])
            sq += float(np.sum((p - y[va]) ** 2))
            n += len(va)
        scores[k] = float(np.sqrt(sq / n))
    best = min(scores.values())
    k_star = min(k for k, s in scores.items() if s <= best * (1 + tol))
    return k_star, scores


def select_features(X, y, groups, names, seed=0):
    keep, mi = mi_filter(X, y, seed=seed)
    kept = drop_redundant(X, keep, mi)
    ranked = importance_rank(X, y, kept, seed=seed)
    k_star, scores = choose_k(X, y, groups, ranked, seed=seed)
    selected = ranked[:k_star]
    info = dict(n_total=X.shape[1], n_after_mi=len(keep), n_after_redundancy=len(kept),
                k=k_star, inner_cv=scores, selected=[names[i] for i in selected])
    return selected, info
