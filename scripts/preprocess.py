from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.linear_model import BayesianRidge
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from scripts.helpers import CATEGORICAL, NUMERIC

NUM_MISSING = ["Administrative_Duration", "Informational_Duration", "ProductRelated_Duration", "BounceRates", "ExitRates"]
CAT_MISSING = ["Region"]

SKEWED = [
    "Administrative", "Administrative_Duration", "Informational", "Informational_Duration",
    "ProductRelated", "ProductRelated_Duration", "PageValues",
]
PAGE_DURATION = {
    "Administrative": "Administrative_Duration",
    "Informational": "Informational_Duration",
    "ProductRelated": "ProductRelated_Duration",
}
AUX_CAT = ["Month", "VisitorType", "TrafficType"]


class ShopperImputer(BaseEstimator, TransformerMixin):

    def __init__(self, num_method: str = "knn_hotdeck", cat_method: str = "knn_draw",
                 k: int = 5, random_state: int = 411):
        self.num_method = num_method
        self.cat_method = cat_method
        self.k = k
        self.random_state = random_state

    def _matrix(self, df: pd.DataFrame, fit: bool) -> pd.DataFrame:
        M = df[NUMERIC].copy()
        for c in SKEWED:
            M[c] = np.log1p(M[c])
        dummies = pd.get_dummies(df[AUX_CAT].astype("object"), dtype=float)
        if fit:
            self.dummy_cols_ = dummies.columns.tolist()
        dummies = dummies.reindex(columns=self.dummy_cols_, fill_value=0.0)
        M = pd.concat([M, dummies, df[["Weekend"]].astype(float)], axis=1)
        if fit:
            self.center_ = M.mean()
            self.scale_ = M.std().replace(0, 1)
        return (M - self.center_) / self.scale_

    @staticmethod
    def _deductive(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        for pages, dur in PAGE_DURATION.items():
            df.loc[df[dur].isna() & (df[pages] == 0), dur] = 0.0
        return df

    def fit(self, X: pd.DataFrame, y=None):
        df = self._deductive(X)
        self.min_ = df[NUM_MISSING].min()
        self.max_ = df[NUM_MISSING].max()
        M = self._matrix(df, fit=True)

        if self.num_method in ("mean", "median"):
            self.num_imp_ = SimpleImputer(strategy=self.num_method).fit(df[NUM_MISSING])
        elif self.num_method == "knn":
            self.num_imp_ = KNNImputer(n_neighbors=self.k).fit(M)
        elif self.num_method == "knn_hotdeck":
            from sklearn.neighbors import NearestNeighbors
            self.donors_ = {}
            for v in NUM_MISSING:
                obs = df[v].notna().to_numpy()
                feats = [c for c in M.columns if c != v]
                Xd = M.loc[obs, feats].fillna(0.0).to_numpy()
                nn = NearestNeighbors(n_neighbors=self.k).fit(Xd)
                self.donors_[v] = (nn, feats, df.loc[obs, v].to_numpy())
        elif self.num_method == "mice":
            self.num_imp_ = IterativeImputer(
                estimator=BayesianRidge(), sample_posterior=True, max_iter=20,
                random_state=self.random_state).fit(M)
        else:
            raise ValueError(self.num_method)

        reg = df["Region"].astype("object")
        observed = reg.notna()
        self.region_levels_ = sorted(reg[observed].unique())
        self.region_mode_ = reg[observed].mode()[0]
        self.region_probs_ = reg[observed].value_counts(normalize=True)
        if self.cat_method in ("knn_vote", "knn_draw"):
            Mf = M.fillna(M.median())
            self.region_knn_ = KNeighborsClassifier(n_neighbors=self.k * 5).fit(
                Mf[observed], reg[observed])
            self.region_fill_ = M.median()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        rng = np.random.default_rng(self.random_state)
        df = self._deductive(X)
        M = self._matrix(df, fit=False)

        if self.num_method in ("mean", "median"):
            df[NUM_MISSING] = self.num_imp_.transform(df[NUM_MISSING])
        elif self.num_method == "knn_hotdeck":
            for v in NUM_MISSING:
                miss_v = df[v].isna().to_numpy()
                if not miss_v.any():
                    continue
                nn, feats, donor_vals = self.donors_[v]
                _, idx = nn.kneighbors(M.loc[miss_v, feats].fillna(0.0).to_numpy())
                pick = idx[np.arange(len(idx)), rng.integers(0, self.k, size=len(idx))]
                df.loc[miss_v, v] = donor_vals[pick]
        else:
            filled = pd.DataFrame(self.num_imp_.transform(M), columns=M.columns, index=M.index)
            filled = filled * self.scale_ + self.center_
            for c in NUM_MISSING:
                vals = np.expm1(filled[c]) if c in SKEWED else filled[c]
                df[c] = df[c].fillna(vals)
        for c in NUM_MISSING:
            df[c] = df[c].clip(self.min_[c], self.max_[c])

        reg = df["Region"].astype("object")
        miss = reg.isna()
        if miss.any():
            if self.cat_method == "mode":
                new = np.repeat(self.region_mode_, miss.sum())
            elif self.cat_method == "hotdeck":
                p = self.region_probs_
                new = rng.choice(p.index.to_numpy(), size=miss.sum(), p=p.to_numpy())
            else:
                Mf = M.loc[miss].fillna(self.region_fill_)
                if self.cat_method == "knn_vote":
                    new = self.region_knn_.predict(Mf)
                else:
                    proba = self.region_knn_.predict_proba(Mf)
                    cls = self.region_knn_.classes_
                    new = np.array([rng.choice(cls, p=row) for row in proba])
            reg.loc[miss] = new
        df["Region"] = pd.Categorical(reg, categories=self.region_levels_)
        return df


NEW_FEATURES = ["TotalPages", "TotalDuration", "AvgDurationPerPage", "ProductPageShare",
                "HasPageValue", "SpecialDayPeriod"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    pages = list(PAGE_DURATION)
    durs = list(PAGE_DURATION.values())
    df["TotalPages"] = df[pages].sum(axis=1)
    df["TotalDuration"] = df[durs].sum(axis=1)
    df["AvgDurationPerPage"] = df["TotalDuration"] / df["TotalPages"].clip(lower=1)
    df["ProductPageShare"] = df["ProductRelated"] / df["TotalPages"].clip(lower=1)
    df["HasPageValue"] = (df["PageValues"] > 0).astype(int)
    df["SpecialDayPeriod"] = (df["SpecialDay"] > 0).astype(int)
    return df


LOG_FEATURES = SKEWED + ["TotalPages", "TotalDuration", "AvgDurationPerPage"]


def log_transform(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in LOG_FEATURES:
        if c in df:
            df[f"log_{c}"] = np.log1p(df[c])
            df = df.drop(columns=c)
    return df


REFERENCE = {"Month": "May", "Region": "1", "TrafficType": "2", "VisitorType": "Returning_Visitor"}
NOMINAL = ["Month", "Region", "TrafficType", "VisitorType"]
BINARY = ["Weekend", "HasPageValue", "SpecialDayPeriod"]


def model_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = log_transform(add_features(df))
    return out.drop(columns=[c for c in ["SessionID", "Revenue"] if c in out])


class DesignMatrix(BaseEstimator, TransformerMixin):

    def __init__(self, columns: list[str] | None = None):
        self.columns = columns

    def fit(self, X: pd.DataFrame, y=None):
        X = X if self.columns is None else X[self.columns]
        self.nominal_ = [c for c in NOMINAL if c in X]
        self.binary_ = [c for c in BINARY if c in X]
        self.numeric_ = [c for c in X.columns if c not in self.nominal_ and c not in self.binary_]
        cats = [sorted(X[c].astype(str).unique()) for c in self.nominal_]
        drop = [REFERENCE[c] for c in self.nominal_]
        self.ct_ = ColumnTransformer([
            ("num", StandardScaler(), self.numeric_),
            ("bin", "passthrough", self.binary_),
            ("cat", OneHotEncoder(categories=cats, drop=drop, handle_unknown="ignore",
                                  sparse_output=False), self.nominal_),
        ], verbose_feature_names_out=False)
        self.ct_.fit(self._prep(X))
        self.feature_names_ = list(self.ct_.get_feature_names_out())
        return self

    def _prep(self, X):
        X = X.copy()
        for c in self.nominal_:
            X[c] = X[c].astype(str)
        return X

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X if self.columns is None else X[self.columns]
        out = self.ct_.transform(self._prep(X))
        return pd.DataFrame(out, columns=self.feature_names_, index=X.index)


class FullPreprocessor(BaseEstimator, TransformerMixin):

    def __init__(self, num_method="knn_hotdeck", cat_method="knn_draw", k=5, columns=None, random_state=411):
        self.num_method = num_method
        self.cat_method = cat_method
        self.k = k
        self.columns = columns
        self.random_state = random_state

    def fit(self, X, y=None):
        self.imputer_ = ShopperImputer(self.num_method, self.cat_method, self.k, self.random_state).fit(X)
        frame = model_frame(self.imputer_.transform(X))
        self.design_ = DesignMatrix(self.columns).fit(frame)
        return self

    def transform(self, X):
        return self.design_.transform(model_frame(self.imputer_.transform(X)))
