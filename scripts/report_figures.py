import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from scripts.helpers import MONTH_ORDER, TARGET, load

OUT = ROOT / "figures" / "report"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 411
COL_W = 3.4

sns.set_theme(style="whitegrid", context="paper")
plt.rcParams.update({
    "font.family": "serif", "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
    "axes.linewidth": 0.6, "savefig.dpi": 300,
})
PAL = {0: "#8da0cb", 1: "#fc8d62"}


def box_jitter():
    train = load("train")
    sample = train.sample(1500, random_state=SEED)
    spec = [("PageValues", True), ("ProductRelated", True), ("ProductRelated_Duration", True),
            ("Administrative", True), ("ExitRates", False), ("BounceRates", False)]
    fig, axes = plt.subplots(2, 3, figsize=(COL_W, 2.6))
    for ax, (v, log) in zip(axes.ravel(), spec):
        tr = np.log1p if log else (lambda s: s)
        sns.boxplot(x=train[TARGET], y=tr(train[v]), ax=ax, showfliers=False, width=.55,
                    hue=train[TARGET], palette=PAL, legend=False, linewidth=.6)
        sns.stripplot(x=sample[TARGET], y=tr(sample[v]), ax=ax, size=.8, alpha=.3, color="k", jitter=.25)
        name = {"ProductRelated_Duration": "PR_Duration", "ProductRelated": "ProductRelated",
                "Administrative": "Administrative"}.get(v, v)
        ax.set_title(name + (" (log)" if log else ""), pad=2)
        ax.set_xlabel(""); ax.set_ylabel("")
        ax.set_xticks([0, 1], ["No", "Yes"])
        ax.tick_params(length=2, pad=1)
    fig.supxlabel("Purchase (Revenue)", fontsize=7, y=.01)
    fig.tight_layout(pad=.3, h_pad=.6, w_pad=.4)
    fig.savefig(OUT / "fig_box_jitter.png")
    plt.close(fig)


def interaction():
    d = load("train")
    d = d[d.VisitorType != "Other"].copy()
    d["VisitorType"] = d["VisitorType"].astype(str).str.replace("_Visitor", "")
    d["Month"] = d["Month"].astype(str)
    d["PV band"] = pd_cut(d["PageValues"])
    fig, axes = plt.subplots(2, 1, figsize=(COL_W, 3.0))
    kw = dict(hue="VisitorType", hue_order=["Returning", "New"], palette=["#4c72b0", "#dd8452"],
              markers=["o", "s"], dodge=.2, markersize=3, linewidth=1)
    sns.pointplot(data=d, x="PV band", y=TARGET, errorbar=("ci", 95), ax=axes[0], err_kws={"linewidth": .8}, **kw)
    axes[0].set_xlabel("PageValues band"); axes[0].set_ylabel("Purchase rate")
    axes[0].set_title("(a) By PageValues band", pad=2)
    sns.pointplot(data=d, x="Month", y=TARGET, order=MONTH_ORDER, errorbar=None, ax=axes[1], **kw)
    axes[1].set_xlabel(""); axes[1].set_ylabel("Purchase rate")
    axes[1].set_title("(b) By month", pad=2)
    axes[0].legend(title=None, frameon=False, loc="upper left", ncol=2)
    axes[1].get_legend().remove()
    for ax in axes:
        ax.tick_params(length=2, pad=1)
    fig.tight_layout(pad=.3, h_pad=.8)
    fig.savefig(OUT / "fig_interaction.png")
    plt.close(fig)


def pd_cut(s):
    import pandas as pd
    return pd.cut(s, [-0.01, 0, 10, 30, 1e6], labels=["0", "(0, 10]", "(10, 30]", "> 30"])


def embeddings():
    import warnings
    warnings.filterwarnings("ignore")
    import umap
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    from sklearn.preprocessing import StandardScaler
    from scripts.preprocess import NOMINAL, model_frame

    train = load("train_imputed")
    mf = model_frame(train)
    cols = [c for c in mf.columns if c not in NOMINAL and c not in ('Weekend', 'HasPageValue', 'SpecialDayPeriod')]
    Z = StandardScaler().fit_transform(mf[cols])
    idx = np.random.default_rng(SEED).choice(len(Z), 3000, replace=False)
    Zs, ys = Z[idx], train[TARGET].to_numpy()[idx]
    panels = [
        ("(a) PCA (PC1, PC2)", PCA(2).fit_transform(Zs)),
        ("(b) t-SNE, perplexity 30", TSNE(2, perplexity=30, init="pca", random_state=SEED).fit_transform(Zs)),
        ("(c) UMAP, 5 neighbours", umap.UMAP(n_neighbors=5, min_dist=0.1, random_state=SEED).fit_transform(Zs)),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(COL_W, 1.45))
    for ax, (title, E) in zip(axes, panels):
        ax.scatter(E[ys == 0, 0], E[ys == 0, 1], s=.6, c=PAL[0], alpha=.45, linewidths=0, label="No purchase")
        ax.scatter(E[ys == 1, 0], E[ys == 1, 1], s=.6, c=PAL[1], alpha=.8, linewidths=0, label="Purchase")
        ax.set_title(title, pad=2, fontsize=6.5)
        ax.set_xticks([]); ax.set_yticks([])
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False,
               markerscale=6, bbox_to_anchor=(.5, -.02))
    fig.tight_layout(pad=.2, w_pad=.3, rect=(0, .09, 1, 1))
    fig.savefig(OUT / "fig_embeddings.png")
    plt.close(fig)


def roc_pr():
    import json
    from sklearn.metrics import precision_recall_curve, roc_curve
    from scripts.modeling import PCAFeatures, augment, columns_for, make_model, prepare, training_matrix

    train, test = load("train"), load("test")
    y_tr, y_te = train[TARGET].reset_index(drop=True), test[TARGET].to_numpy()
    cfg = json.load(open(ROOT / "data" / "processed" / "model_config.json"))
    f_tr, design, X_te = prepare(train, test, SEED)
    f_tr = f_tr.reset_index(drop=True)

    def fit_predict(kind, variables=None, C=1.0, pca_k=None, remedy=False):
        X_tr, yb, cw = training_matrix(f_tr, y_tr, design, "none", SEED)
        cols = columns_for(list(X_tr.columns), variables)
        Xa, Xb = X_tr[cols], X_te[cols]
        if pca_k:
            pc = PCAFeatures(pca_k, SEED).fit(design.transform(f_tr)[cols])
            Xa, Xb = pc.transform(Xa), pc.transform(Xb)
        if remedy:
            Xa, Xb = augment(Xa), augment(Xb)
        return make_model(kind, C, 0.5, cw, SEED).fit(Xa, yb).predict_proba(Xb)[:, 1]

    k = cfg["pca_k"]
    models = [
        ("Logistic, all", fit_predict("logistic"), "#8da0cb", "-"),
        (f"Logistic, PCA (k = {k})", fit_predict("logistic", pca_k=k), "#66c2a5", "--"),
        ("Ridge", fit_predict("ridge", C=cfg["params"]["ridge|none"]["C"], remedy=True), "#a6761d", ":"),
        ("Firth M4", fit_predict("firth", variables=cfg["selected"], remedy=True), "#d62728", "-"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.85))
    for name, prob, col, ls in models:
        fpr, tpr, _ = roc_curve(y_te, prob)
        axes[0].plot(fpr, tpr, color=col, ls=ls, lw=.9, label=name)
        pr, rc, _ = precision_recall_curve(y_te, prob)
        axes[1].plot(rc, pr, color=col, ls=ls, lw=.9)
    m4 = models[-1][1]
    for thr, mk in [(0.5, "o"), (0.153, "s")]:
        pred = m4 >= thr
        sens, fpr_ = pred[y_te == 1].mean(), pred[y_te == 0].mean()
        axes[0].plot(fpr_, sens, mk, ms=3, color="k", label=f"M4, threshold {thr}")
    axes[0].plot([0, 1], [0, 1], color="grey", lw=.5, ls="--")
    axes[1].axhline(y_te.mean(), color="grey", lw=.5, ls="--")
    axes[0].set_xlabel("False positive rate"); axes[0].set_ylabel("Sensitivity")
    axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision")
    axes[0].set_title("(a) ROC", pad=2); axes[1].set_title("(b) Precision-recall", pad=2)
    for ax in axes:
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.01); ax.tick_params(length=2, pad=1)
        ax.set_xticks([0, .5, 1], ['0', '0.5', '1']); ax.set_yticks([0, .5, 1], ['0', '0.5', '1'])
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False,
               fontsize=5.5, handlelength=2.2, columnspacing=.8, bbox_to_anchor=(.5, -.02))
    fig.tight_layout(pad=.2, w_pad=.6, rect=(0, .2, 1, 1))
    fig.savefig(OUT / "fig_roc_pr.png", bbox_inches="tight", pad_inches=.02)
    plt.close(fig)


if __name__ == "__main__":
    box_jitter()
    interaction()
    embeddings()
    roc_pr()
    print("saved to", OUT)
