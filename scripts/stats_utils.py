from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def cramers_v(x: pd.Series, y: pd.Series, bias_correction: bool = True) -> float:
    table = pd.crosstab(x, y)
    chi2 = stats.chi2_contingency(table, correction=False)[0]
    n = table.to_numpy().sum()
    r, k = table.shape
    phi2 = chi2 / n
    if bias_correction:
        phi2 = max(0.0, phi2 - (k - 1) * (r - 1) / (n - 1))
        r = r - (r - 1) ** 2 / (n - 1)
        k = k - (k - 1) ** 2 / (n - 1)
    denom = min(k - 1, r - 1)
    return float(np.sqrt(phi2 / denom)) if denom > 0 else np.nan


def chi_square_summary(df: pd.DataFrame, cols: list[str], target: str) -> pd.DataFrame:
    rows = []
    for c in cols:
        sub = df[[c, target]].dropna()
        table = pd.crosstab(sub[c], sub[target])
        chi2, p, dof, expected = stats.chi2_contingency(table, correction=False)
        rows.append({
            "variable": c, "levels": table.shape[0], "chi2": chi2, "df": dof, "p_value": p,
            "cramers_v": cramers_v(sub[c].astype(str), sub[target]), "n": len(sub),
            "min_expected": expected.min(),
            "pct_cells_expected_lt5": (expected < 5).mean() * 100,
        })
    return pd.DataFrame(rows).set_index("variable")


def odds_ratio(table: pd.DataFrame, alpha: float = 0.05) -> dict:
    a, b, c, d = table.to_numpy().astype(float).ravel()
    if min(a, b, c, d) == 0:
        a, b, c, d = a + 0.5, b + 0.5, c + 0.5, d + 0.5
    or_ = (a * d) / (b * c)
    se = np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    z = stats.norm.ppf(1 - alpha / 2)
    return {"OR": or_, "CI_low": np.exp(np.log(or_) - z * se), "CI_high": np.exp(np.log(or_) + z * se)}


def mann_whitney(x: np.ndarray, y: np.ndarray) -> dict:
    x, y = np.asarray(x), np.asarray(y)
    x, y = x[~np.isnan(x)], y[~np.isnan(y)]
    u, p = stats.mannwhitneyu(x, y, alternative="two-sided")
    r = 2 * u / (len(x) * len(y)) - 1
    return {"U": u, "p_value": p, "rank_biserial": r,
            "median_x": np.median(x), "median_y": np.median(y), "n_x": len(x), "n_y": len(y)}


def kruskal(groups: list[np.ndarray]) -> dict:
    groups = [np.asarray(g)[~np.isnan(np.asarray(g))] for g in groups]
    h, p = stats.kruskal(*groups)
    n = sum(len(g) for g in groups)
    return {"H": h, "df": len(groups) - 1, "p_value": p, "epsilon_sq": h / (n - 1)}


def holm(pvals: pd.Series) -> pd.Series:
    order = np.argsort(pvals.to_numpy())
    m = len(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals.iloc[i])
        adj[i] = min(1.0, running)
    return pd.Series(adj, index=pvals.index)


def _em_mvn(X: np.ndarray, max_iter: int = 500, tol: float = 1e-6):
    n, p = X.shape
    miss = np.isnan(X)
    mu = np.nanmean(X, axis=0)
    sigma = np.diag(np.nanvar(X, axis=0))
    keys = np.packbits(miss, axis=1)
    _, pat_id = np.unique(keys, axis=0, return_inverse=True)
    pat_id = pat_id.ravel()
    patterns = [np.where(pat_id == k)[0] for k in np.unique(pat_id)]
    for _ in range(max_iter):
        x_hat = X.copy()
        c_sum = np.zeros((p, p))
        for rows in patterns:
            m = miss[rows[0]]
            if not m.any():
                continue
            o = ~m
            s_oo_inv = np.linalg.pinv(sigma[np.ix_(o, o)])
            s_mo = sigma[np.ix_(m, o)]
            x_hat[np.ix_(rows, m)] = mu[m] + (X[np.ix_(rows, o)] - mu[o]) @ (s_mo @ s_oo_inv).T
            c_sum[np.ix_(m, m)] += len(rows) * (sigma[np.ix_(m, m)] - s_mo @ s_oo_inv @ s_mo.T)
        mu_new = x_hat.mean(axis=0)
        diff = x_hat - mu_new
        sigma_new = (diff.T @ diff + c_sum) / n
        converged = np.max(np.abs(mu_new - mu)) < tol and np.max(np.abs(sigma_new - sigma)) < tol
        mu, sigma = mu_new, sigma_new
        if converged:
            break
    return mu, sigma


def little_mcar_test(df: pd.DataFrame) -> dict:
    X = df.to_numpy(dtype=float)
    X = (X - np.nanmean(X, axis=0)) / np.nanstd(X, axis=0)
    p = X.shape[1]
    mu, sigma = _em_mvn(X)
    pattern = pd.Series(["".join("1" if v else "0" for v in row) for row in np.isnan(X)])
    d2, dof = 0.0, 0
    for _, idx in pattern.groupby(pattern).groups.items():
        rows = X[np.asarray(idx)]
        o = ~np.isnan(rows[0])
        if o.sum() == 0:
            continue
        diff = rows[:, o].mean(axis=0) - mu[o]
        d2 += len(rows) * diff @ np.linalg.pinv(sigma[np.ix_(o, o)]) @ diff
        dof += o.sum()
    dof -= p
    return {"chi2": d2, "df": dof, "p_value": stats.chi2.sf(d2, dof),
            "n_patterns": pattern.nunique()}


def vif_table(X: pd.DataFrame) -> pd.DataFrame:
    import warnings
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    Xc = np.column_stack([np.ones(len(X)), X.to_numpy(dtype=float)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        vifs = [variance_inflation_factor(Xc, i + 1) for i in range(X.shape[1])]
    return pd.DataFrame({"VIF": vifs}, index=X.columns).sort_values("VIF", ascending=False)


def box_tidwell(y: pd.Series, X: pd.DataFrame, continuous: list[str]) -> pd.DataFrame:
    import statsmodels.api as sm
    Xbt = X.copy()
    for c in continuous:
        shifted = X[c] - X[c].min() + 1
        Xbt[f"{c}:ln"] = shifted * np.log(shifted)
    model = sm.Logit(y, sm.add_constant(Xbt)).fit(disp=0, maxiter=500)
    rows = [{"variable": c, "coef_xlnx": model.params[f"{c}:ln"], "p_value": model.pvalues[f"{c}:ln"]}
            for c in continuous]
    return pd.DataFrame(rows).set_index("variable")


def empirical_logit_plot(ax, x: pd.Series, y: pd.Series, bins: int = 10, title: str = ""):
    q = pd.qcut(x, q=bins, duplicates="drop")
    g = pd.DataFrame({"x": x, "y": y, "q": q}).groupby("q", observed=True)
    p = (g["y"].sum() + 0.5) / (g["y"].count() + 1)
    ax.plot(g["x"].mean(), np.log(p / (1 - p)), "o-")
    ax.set_xlabel(x.name)
    ax.set_ylabel("empirical logit")
    ax.set_title(title or x.name)


def hosmer_lemeshow(y: np.ndarray, prob: np.ndarray, g: int = 10) -> dict:
    d = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(prob)})
    d["group"] = pd.qcut(d["p"], g, labels=False, duplicates="drop")
    t = d.groupby("group").agg(obs=("y", "sum"), exp=("p", "sum"), n=("y", "size"))
    stat = (((t.obs - t.exp) ** 2) / (t.exp * (1 - t.exp / t.n))).sum()
    dof = len(t) - 2
    return {"HL_chi2": stat, "df": dof, "p_value": stats.chi2.sf(stat, dof), "table": t}


def binned_residual_plot(ax, x, y, prob, bins: int = 20, title: str = ""):
    d = pd.DataFrame({"x": np.asarray(x), "r": np.asarray(y) - np.asarray(prob), "p": np.asarray(prob)})
    d["bin"] = pd.qcut(d["x"].rank(method="first"), bins, labels=False)
    g = d.groupby("bin").agg(x=("x", "mean"), r=("r", "mean"), p=("p", "mean"), n=("r", "size"))
    band = 2 * np.sqrt(g.p * (1 - g.p) / g.n)
    ax.plot(g.x, g.r, "o", ms=4)
    ax.plot(g.x, band, "-", c="grey", lw=1)
    ax.plot(g.x, -band, "-", c="grey", lw=1)
    ax.axhline(0, c="k", lw=.8)
    ax.set_title(title or str(getattr(x, "name", "")), fontsize=9)
    inside = (g.r.abs() <= band).mean()
    return inside
