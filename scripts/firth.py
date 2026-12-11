from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, ClassifierMixin


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


class FirthLogit(BaseEstimator, ClassifierMixin):
    def __init__(self, max_iter: int = 100, tol: float = 1e-6, class_weight=None):
        self.max_iter = max_iter
        self.tol = tol
        self.class_weight = class_weight

    def _pen_loglik(self, X, y, beta, sw):
        p = _sigmoid(X @ beta)
        w = sw * p * (1 - p)
        info = X.T @ (X * w[:, None])
        sign, logdet = np.linalg.slogdet(info)
        ll = np.sum(sw * (y * np.log(p + 1e-300) + (1 - y) * np.log(1 - p + 1e-300)))
        return ll + 0.5 * logdet

    def fit(self, X, y):
        self.feature_names_in_ = np.asarray(X.columns) if hasattr(X, "columns") else None
        Xm = np.column_stack([np.ones(len(X)), np.asarray(X, dtype=float)])
        y = np.asarray(y, dtype=float)
        if self.class_weight == "balanced":
            n1 = y.sum()
            sw = np.where(y == 1, len(y) / (2 * n1), len(y) / (2 * (len(y) - n1)))
        else:
            sw = np.ones(len(y))
        beta = np.zeros(Xm.shape[1])
        pll = self._pen_loglik(Xm, y, beta, sw)
        self.converged_ = False
        for it in range(self.max_iter):
            p = _sigmoid(Xm @ beta)
            w = sw * p * (1 - p)
            info = Xm.T @ (Xm * w[:, None])
            inv = np.linalg.pinv(info)
            h = w * np.einsum("ij,jk,ik->i", Xm, inv, Xm)
            score = Xm.T @ (sw * (y - p) + h * (0.5 - p))
            step = inv @ score
            for _ in range(25):
                new = beta + step
                new_pll = self._pen_loglik(Xm, y, new, sw)
                if new_pll >= pll - 1e-10:
                    break
                step /= 2
            beta, pll = new, new_pll
            if np.max(np.abs(step)) < self.tol:
                self.converged_ = True
                break
        self.n_iter_ = it + 1
        p = _sigmoid(Xm @ beta)
        info = Xm.T @ (Xm * (sw * p * (1 - p))[:, None])
        self.cov_ = np.linalg.pinv(info)
        self.intercept_ = np.array([beta[0]])
        self.coef_ = beta[1:][None, :]
        self.params_ = beta
        self.bse_ = np.sqrt(np.diag(self.cov_))
        self.classes_ = np.array([0, 1])
        self.penalized_loglik_ = pll
        self.loglik_ = np.sum(y * np.log(p + 1e-300) + (1 - y) * np.log(1 - p + 1e-300))
        return self

    def predict_proba(self, X):
        Xm = np.column_stack([np.ones(len(X)), np.asarray(X, dtype=float)])
        p = _sigmoid(Xm @ self.params_)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    def summary(self, alpha: float = 0.05) -> pd.DataFrame:
        names = ["const"] + (list(self.feature_names_in_) if self.feature_names_in_ is not None
                             else [f"x{i}" for i in range(self.coef_.shape[1])])
        z = self.params_ / self.bse_
        q = stats.norm.ppf(1 - alpha / 2)
        return pd.DataFrame({
            "coef": self.params_, "std_err": self.bse_, "z": z, "p_value": 2 * stats.norm.sf(np.abs(z)),
            "OR": np.exp(self.params_), "OR_CI_low": np.exp(self.params_ - q * self.bse_),
            "OR_CI_high": np.exp(self.params_ + q * self.bse_)}, index=names)
