from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             cohen_kappa_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold

from scripts.firth import FirthLogit
from scripts.preprocess import BINARY, NOMINAL, DesignMatrix, ShopperImputer, model_frame


BOUNDS = {"BounceRates": (0, 0.2), "ExitRates": (0, 0.2), "SpecialDay": (0, 1), "ProductPageShare": (0, 1)}


def _repair(frame: pd.DataFrame) -> pd.DataFrame:
    f = frame.copy()
    for c in f.columns:
        if c.startswith("log_"):
            f[c] = f[c].clip(lower=0)
        elif c in BOUNDS:
            f[c] = f[c].clip(*BOUNDS[c])
    if "log_PageValues" in f and "HasPageValue" in f:
        f["HasPageValue"] = (f["log_PageValues"] > 0).astype(int)
    if "SpecialDay" in f and "SpecialDayPeriod" in f:
        f["SpecialDayPeriod"] = (f["SpecialDay"] > 0).astype(int)
    return f


def smote_nc(frame: pd.DataFrame, y: pd.Series, seed: int):
    cat = [c for c in frame.columns if c in NOMINAL or c in BINARY]
    num = [c for c in frame.columns if c not in cat]
    f = frame.copy()
    mu, sd = f[num].mean(), f[num].std().replace(0, 1)
    f[num] = (f[num] - mu) / sd
    for c in cat:
        f[c] = f[c].astype(str)
    Xr, yr = SMOTENC(categorical_features=cat, random_state=seed).fit_resample(f, y)
    Xr[num] = Xr[num] * sd + mu
    for c in BINARY:
        if c in Xr:
            Xr[c] = Xr[c].astype(int)
    return _repair(Xr), pd.Series(yr, name=y.name)


def rose(frame: pd.DataFrame, y: pd.Series, seed: int, shrink: float = 1.0):
    rng = np.random.default_rng(seed)
    n = len(frame)
    num = [c for c in frame.columns if c not in NOMINAL and c not in BINARY]
    cls = rng.integers(0, 2, size=n)
    rows = []
    for k in (0, 1):
        idx = np.where(y.to_numpy() == k)[0]
        m = (cls == k).sum()
        pick = rng.choice(idx, size=m, replace=True)
        part = frame.iloc[pick].copy()
        X = frame.iloc[idx][num].to_numpy(float)
        d = len(num)
        h = shrink * (4 / ((d + 2) * len(idx))) ** (1 / (d + 4)) * X.std(axis=0, ddof=1)
        base = part[num].to_numpy(float)
        noise = rng.normal(size=(m, d)) * h
        part[num] = np.where(base != 0, base + noise, 0.0)
        part[TARGET_COL] = k
        rows.append(part)
    out = pd.concat(rows).sample(frac=1, random_state=seed).reset_index(drop=True)
    yr = out.pop(TARGET_COL)
    return _repair(out), yr


TARGET_COL = "__y__"


@dataclass
class Fold:
    frame_tr: pd.DataFrame
    y_tr: pd.Series
    design: DesignMatrix
    X_va: pd.DataFrame
    y_va: pd.Series


def prepare(train_raw: pd.DataFrame, apply_raw: pd.DataFrame, seed: int = 411):
    imp = ShopperImputer(num_method="knn_hotdeck", cat_method="knn_draw", k=5, random_state=seed).fit(train_raw)
    f_tr = model_frame(imp.transform(train_raw))
    f_ap = model_frame(imp.transform(apply_raw))
    design = DesignMatrix().fit(f_tr)
    return f_tr, design, design.transform(f_ap)


def build_folds(train_raw: pd.DataFrame, target: str, n_splits: int = 5, seed: int = 411) -> list[Fold]:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    y = train_raw[target]
    folds = []
    for tr_idx, va_idx in skf.split(train_raw, y):
        tr, va = train_raw.iloc[tr_idx], train_raw.iloc[va_idx]
        f_tr, design, X_va = prepare(tr, va, seed)
        folds.append(Fold(f_tr, y.iloc[tr_idx].reset_index(drop=True), design, X_va, y.iloc[va_idx]))
    return folds


def columns_for(design_cols: list[str], variables: list[str] | None) -> list[str]:
    if variables is None:
        return list(design_cols)
    out = []
    for v in variables:
        out += [c for c in design_cols if c.startswith(v + "_")] if v in NOMINAL else [v]
    return out


_CACHE: dict = {}


def training_matrix(frame: pd.DataFrame, y: pd.Series, design: DesignMatrix, balance: str, seed: int):
    key = (id(frame), balance, seed)
    if key in _CACHE:
        return _CACHE[key]
    if balance == "smote":
        frame, y = smote_nc(frame, y, seed)
    elif balance == "rose":
        frame, y = rose(frame, y, seed)
    X = design.transform(frame)
    cw = "balanced" if balance == "cost" else None
    _CACHE[key] = (X, y, cw)
    return X, y, cw


class PCAFeatures:

    def __init__(self, k: int, seed: int = 411):
        self.k, self.seed = k, seed

    def fit(self, X: pd.DataFrame):
        self.num_ = [c for c in X.columns if not any(c.startswith(n + "_") for n in NOMINAL) and c not in BINARY]
        self.other_ = [c for c in X.columns if c not in self.num_]
        self.pca_ = PCA(n_components=self.k, random_state=self.seed).fit(X[self.num_])
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        pcs = pd.DataFrame(self.pca_.transform(X[self.num_]), index=X.index,
                           columns=[f"PC{i + 1}" for i in range(self.k)])
        return pd.concat([pcs, X[self.other_]], axis=1)


class PLSFeatures:

    def __init__(self, k: int):
        self.k = k

    def fit(self, X: pd.DataFrame, y):
        from sklearn.cross_decomposition import PLSRegression
        self.num_ = [c for c in X.columns if not any(c.startswith(n + "_") for n in NOMINAL) and c not in BINARY]
        self.other_ = [c for c in X.columns if c not in self.num_]
        self.pls_ = PLSRegression(n_components=self.k, scale=False).fit(X[self.num_], np.asarray(y, float))
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        comps = pd.DataFrame(self.pls_.transform(X[self.num_]), index=X.index,
                             columns=[f"PLS{i + 1}" for i in range(self.k)])
        return pd.concat([comps, X[self.other_]], axis=1)


SQUARES = ["log_ProductRelated"]
HASPV_X = ["ExitRates", "log_ProductRelated", "log_Administrative"]


def augment(X: pd.DataFrame, squares=None, month_x: bool = True, cont_x=None) -> pd.DataFrame:
    squares = SQUARES if squares is None else squares
    cont_x = HASPV_X if cont_x is None else cont_x
    X = X.copy()
    for v in squares:
        if v in X:
            X[f"{v}^2"] = X[v] ** 2
    if "HasPageValue" in X:
        if month_x:
            for c in [c for c in X.columns if c.startswith("Month_")]:
                X[f"{c}:HasPageValue"] = X[c] * X["HasPageValue"]
        for v in cont_x:
            if v in X:
                X[f"{v}:HasPageValue"] = X[v] * X["HasPageValue"]
    return X


def make_model(kind: str, C: float = 1.0, l1_ratio: float = 0.5, class_weight=None, seed: int = 411):
    if kind == "firth":
        return FirthLogit(class_weight=class_weight)
    if kind == "logistic":
        return LogisticRegression(C=np.inf, max_iter=5000, class_weight=class_weight)
    if kind == "ridge":
        return LogisticRegression(C=C, l1_ratio=0.0, max_iter=5000, class_weight=class_weight)
    if kind == "lasso":
        return LogisticRegression(C=C, l1_ratio=1.0, solver="liblinear", max_iter=5000,
                                  class_weight=class_weight, random_state=seed)
    if kind == "elasticnet":
        return LogisticRegression(C=C, l1_ratio=l1_ratio, solver="saga", max_iter=10000,
                                  class_weight=class_weight, random_state=seed)
    raise ValueError(kind)


def metrics(y_true, prob, threshold: float = 0.5) -> dict:
    pred = (np.asarray(prob) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "Accuracy": accuracy_score(y_true, pred),
        "Sensitivity": recall_score(y_true, pred, zero_division=0),
        "Specificity": tn / (tn + fp),
        "Precision": precision_score(y_true, pred, zero_division=0),
        "F1": f1_score(y_true, pred, zero_division=0),
        "Kappa": cohen_kappa_score(y_true, pred),
        "Balanced_Acc": balanced_accuracy_score(y_true, pred),
        "ROC_AUC": roc_auc_score(y_true, prob),
        "PR_AUC": average_precision_score(y_true, prob),
    }


def cv_evaluate(folds: list[Fold], kind: str, variables=None, balance: str = "none", C: float = 1.0,
                l1_ratio: float = 0.5, pca_k: int | None = None, seed: int = 411, return_oof: bool = False,
                remedy: bool = False, pls_k: int | None = None):
    rows, oof = [], []
    for i, f in enumerate(folds):
        X_tr, y_tr, cw = training_matrix(f.frame_tr, f.y_tr, f.design, balance, seed + i)
        cols = columns_for(list(X_tr.columns), variables)
        X_tr, X_va = X_tr[cols], f.X_va[cols]
        if pca_k:
            p = PCAFeatures(pca_k, seed).fit(f.design.transform(f.frame_tr)[cols])
            X_tr, X_va = p.transform(X_tr), p.transform(X_va)
        if pls_k:
            p = PLSFeatures(pls_k).fit(X_tr, y_tr)
            X_tr, X_va = p.transform(X_tr), p.transform(X_va)
        if remedy:
            X_tr, X_va = augment(X_tr), augment(X_va)
        m = make_model(kind, C, l1_ratio, cw, seed).fit(X_tr, y_tr)
        prob = m.predict_proba(X_va)[:, 1]
        r = metrics(f.y_va, prob)
        r["train_ROC_AUC"] = roc_auc_score(y_tr, m.predict_proba(X_tr)[:, 1])
        rows.append(r)
        oof.append(pd.Series(prob, index=f.y_va.index))
    res = pd.DataFrame(rows)
    out = {"mean": res.mean(), "sd": res.std(), "folds": res}
    if return_oof:
        out["oof"] = pd.concat(oof).sort_index()
    return out
