"""Additional regressors that broaden the model family: GRNN, kernel SVR and MLP."""
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR

RUL_SCALE = 125.0


class GRNN(BaseEstimator, RegressorMixin):
    """General Regression Neural Network (Specht, 1991): Gaussian-kernel weighted mean of training targets."""

    def __init__(self, sigma=0.3, batch=1024):
        self.sigma = sigma
        self.batch = batch

    def fit(self, X, y):
        self.X_ = np.asarray(X, dtype=np.float32)
        self.y_ = np.asarray(y, dtype=np.float32)
        self.sq_ = (self.X_ ** 2).sum(axis=1)
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float32)
        out = np.empty(len(X), dtype=np.float32)
        for i in range(0, len(X), self.batch):
            xb = X[i:i + self.batch]
            d2 = np.maximum((xb ** 2).sum(axis=1)[:, None] + self.sq_[None, :] - 2.0 * xb @ self.X_.T, 0.0)
            logw = -d2 / (2.0 * self.sigma ** 2)
            logw -= logw.max(axis=1, keepdims=True)          # numerical stability
            w = np.exp(logw)
            out[i:i + self.batch] = (w @ self.y_) / w.sum(axis=1)
        return out


class SubsampledSVR(BaseEstimator, RegressorMixin):
    """RBF-kernel SVR fitted on a random subsample of rows (kernel SVR scales quadratically with rows)."""

    def __init__(self, C=10.0, gamma=0.1, epsilon=1.0, max_rows=8000, random_state=0):
        self.C = C
        self.gamma = gamma
        self.epsilon = epsilon
        self.max_rows = max_rows
        self.random_state = random_state

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        rng = np.random.default_rng(self.random_state)
        idx = rng.choice(len(y), size=min(self.max_rows, len(y)), replace=False)
        self.model_ = SVR(C=self.C, gamma=self.gamma, epsilon=self.epsilon,
                          cache_size=2000).fit(X[idx], y[idx])
        return self

    def predict(self, X):
        return self.model_.predict(np.asarray(X))


def _scale(y):
    return y / RUL_SCALE


def _unscale(y):
    return y * RUL_SCALE


def make_mlp(hidden=64, layers=2, alpha=1e-4, lr=1e-3, batch_size=256, seed=0, max_iter=200):
    """MLP on the tabular features; target scaled to about [0, 1]; early stopping on 10% of training rows."""
    mlp = MLPRegressor(hidden_layer_sizes=(hidden,) * layers, alpha=alpha, learning_rate_init=lr,
                       batch_size=batch_size, early_stopping=True, validation_fraction=0.1,
                       n_iter_no_change=10, max_iter=max_iter, random_state=seed)
    return TransformedTargetRegressor(regressor=mlp, func=_scale, inverse_func=_unscale,
                                      check_inverse=False)
