"""stage 11 (exploratory): eda, class separability, correlation and dimensionality of model a."""

import argparse
import json
from pathlib import Path

import matplotlib
import mne
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.pipeline import make_pipeline

from probe_eeg.features import MAX_ERP_UV
from probe_eeg.models import dataset, lda, loso, within_auc

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

KEY = ["subject", "session", "probe"]
BANDS = ("theta", "alpha", "beta")
PCA_KS = (2, 5, 10, 20, 40, 80)  # every k tried is reported; none is picked
CLASS = {0: ("meditating", "tab:blue"), 1: ("mind wandering", "tab:orange")}


def fisher(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """per feature: (mean difference)^2 / (sum of class variances)."""
    a, b = X[y == 1], X[y == 0]
    return (a.mean(0) - b.mean(0)) ** 2 / (a.var(0) + b.var(0))


def cohen_d(s: np.ndarray, y: np.ndarray) -> float:
    a, b = s[y == 1], s[y == 0]
    return float((a.mean() - b.mean()) / np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2))


def funnel(probes: pd.DataFrame, feats: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """how many probes survive each step, and from how many people."""
    agree = probes[probes.triggers_agree & probes.q1.notna() & probes.q2.notna()]
    clean = feats[feats.pre_clean & feats.probe_clean & (feats.erp_dev_uv < MAX_ERP_UV)]
    steps = {
        "aligned to eeg": probes,
        "triggers agree": agree,
        "usable recording": feats,
        "pre window clean": feats[feats.pre_clean],
        "every window clean": clean,
        "analysis set (labelled)": df,
    }
    return pd.DataFrame(
        [{"step": k, "probes": len(v), "people": v.subject.nunique()} for k, v in steps.items()]
    )


def eda(probes, feats, df, figs: Path) -> pd.DataFrame:
    steps = funnel(probes, feats, df)
    agree = probes[probes.triggers_agree]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.5))
    questions = {"q1": "Q1 depth", "q2": "Q2 wandering", "q3": "Q3 drowsy"}
    for ax, (q, name) in zip(axes, questions.items(), strict=False):
        pd.crosstab(agree[q].dropna().astype(int), agree.group).plot.bar(ax=ax, rot=0)
        ax.set(title=name, xlabel="rating", ylabel="probes")
    share = df.groupby("subject").y.mean().sort_values()
    axes[3].bar(range(len(share)), share, color="gray")
    axes[3].axhline(df.y.mean(), color="black", linestyle="--", linewidth=0.8)
    axes[3].set(title="Mind-wandering share per person", xlabel="person (sorted)", ylim=(0, 1))
    fig.tight_layout()
    fig.savefig(figs / "eda_ratings.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.barh(steps.step[::-1], steps.probes[::-1], color="tab:purple")
    for i, (n, p) in enumerate(zip(steps.probes[::-1], steps.people[::-1], strict=True)):
        ax.text(n, i, f" {n} probes, {p} people", va="center", fontsize=8)
    ax.set(title="From aligned probes to the analysis set", xlim=(0, steps.probes.max() * 1.35))
    fig.tight_layout()
    fig.savefig(figs / "eda_funnel.png", dpi=150)
    plt.close(fig)
    return steps


def topomaps(values: pd.Series, title: str, path: Path) -> None:
    """one scalp map per band for a pre.<band>.<channel> series."""
    info = mne.create_info(mne.channels.make_standard_montage("biosemi64").ch_names, 256, "eeg")
    info.set_montage("biosemi64")
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.5))
    vmax = values.abs().max()
    for ax, band in zip(axes, BANDS, strict=True):
        v = values[[f"pre.{band}.{c}" for c in info.ch_names]].to_numpy()
        im, _ = mne.viz.plot_topomap(v, info, axes=ax, show=False, cmap="viridis", vlim=(0, vmax))
        ax.set_title(band)
    fig.colorbar(im, ax=axes, shrink=0.7)
    fig.suptitle(title)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def separability(df, cols, figs: Path) -> tuple[pd.DataFrame, pd.Series]:
    X, y, g = df[cols].to_numpy(), df.y.to_numpy(), df.subject.to_numpy()
    f = pd.Series(fisher(X, y), index=cols).sort_values(ascending=False)
    s = loso(X, y, g)
    rows = {
        "silhouette by class (192 features)": silhouette_score(X, y),
        "best single-feature fisher ratio": f.iloc[0],
        "median fisher ratio": f.median(),
        "cohen d of held-out lda score": cohen_d(s, y),
        "within-person auc of held-out lda score": within_auc(y, s, g)[0],
    }
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for k, (name, color) in CLASS.items():
        ax.hist(s[y == k], bins=30, alpha=0.6, color=color, label=name, density=True)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set(
        title=f"Held-out LDA score by class (d = {rows['cohen d of held-out lda score']:.2f})",
        xlabel="LDA score (>0 leans mind wandering)",
        ylabel="density",
    )
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(figs / "separability_scores.png", dpi=150)
    plt.close(fig)
    topomaps(
        f,
        "Fisher ratio per channel (higher = separates the classes more)",
        figs / "separability_fisher.png",
    )
    table = pd.DataFrame({"measure": rows.keys(), "value": rows.values()})
    return table, f


def correlation(df, cols, figs: Path) -> pd.DataFrame:
    order = [c for b in BANDS for c in cols if c.split(".")[1] == b]
    r = np.corrcoef(df[order].to_numpy().T)
    band = np.array([c.split(".")[1] for c in order])
    fig, ax = plt.subplots(figsize=(6, 5.5))
    im = ax.imshow(r, cmap="RdBu_r", vmin=-1, vmax=1)
    ticks = [np.flatnonzero(band == b).mean() for b in BANDS]
    ax.set_xticks(ticks, BANDS)
    ax.set_yticks(ticks, BANDS)
    ax.set_title("Correlation of the 192 model A features")
    fig.colorbar(im, ax=ax, shrink=0.8, label="Pearson r")
    fig.tight_layout()
    fig.savefig(figs / "correlation_heatmap.png", dpi=150)
    plt.close(fig)
    rows = []
    for a in BANDS:
        for b in BANDS:
            block = np.abs(r[np.ix_(band == a, band == b)])
            if a == b:
                block = block[~np.eye(len(block), dtype=bool)]
            rows.append({"band_a": a, "band_b": b, "mean_abs_r": block.mean()})
    return pd.DataFrame(rows)


def dimensionality(df, raw, cols, figs: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    X, y, g = df[cols].to_numpy(), df.y.to_numpy(), df.subject.to_numpy()
    ev = np.cumsum(PCA().fit(X).explained_variance_ratio_)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(np.arange(1, len(ev) + 1), ev, color="tab:purple")
    for t in (0.8, 0.9, 0.95):
        k = int(np.searchsorted(ev, t) + 1)
        ax.axhline(t, color="gray", linewidth=0.6, linestyle="--")
        ax.annotate(f"{k} PCs", (k, t), xytext=(5, -12), textcoords="offset points", fontsize=8)
    ax.set(title="PCA of model A features", xlabel="components", ylabel="cumulative variance")
    fig.tight_layout()
    fig.savefig(figs / "pca_scree.png", dpi=150)
    plt.close(fig)

    frozen = within_auc(y, loso(X, y, g), g)[0]
    rows = [{"k": "all 192 (shrinkage, frozen A)", "within_auc": frozen}]
    for k in PCA_KS:  # pca refits inside every fold, so the held-out person never shapes it
        s = cross_val_predict(
            make_pipeline(PCA(k), lda()),
            X,
            y,
            groups=g,
            cv=LeaveOneGroupOut(),
            method="decision_function",
        )
        rows.append({"k": str(k), "within_auc": within_auc(y, s, g)[0], "variance": ev[k - 1]})
    pca_auc = pd.DataFrame(rows)

    Xr = raw[cols].to_numpy()
    Xr = (Xr - Xr.mean(0)) / Xr.std(0)
    views = {"raw (grand z)": Xr, "z within recording": X}
    sil = pd.DataFrame(
        [
            {
                "features": k,
                "silhouette_by_subject": silhouette_score(v, g),
                "silhouette_by_class": silhouette_score(v, y),
            }
            for k, v in views.items()
        ]
    )
    codes = pd.factorize(g)[0]
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for row, (name, method) in enumerate(
        [
            ("PCA", lambda v: PCA(2).fit_transform(v)),
            ("t-SNE", lambda v: TSNE(2, perplexity=30, random_state=42).fit_transform(v)),
        ]
    ):
        emb = {k: method(v) for k, v in views.items()}
        for col, (k, e) in enumerate(emb.items()):
            axes[row, col].scatter(*e.T, c=codes, cmap="tab20", s=8)
            axes[row, col].set_title(f"{name}, {k}: coloured by person")
        e = emb["z within recording"]
        for k, (label, color) in CLASS.items():
            axes[row, 2].scatter(*e[y == k].T, s=8, color=color, label=label, alpha=0.7)
        axes[row, 2].set_title(f"{name}, z within recording: coloured by state")
        axes[row, 2].legend(frameon=False, fontsize=8)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(figs / "embedding.png", dpi=150)
    plt.close(fig)
    return pca_auc, sil


def raw_features(feats: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """the analysis set's probes before within-recording scaling, in df's order."""
    return df[KEY].merge(feats, on=KEY, how="left")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--probes", type=Path, default=Path("data/interim/probes.csv"))
    ap.add_argument("--features", type=Path, default=Path("data/processed/features.csv"))
    ap.add_argument("--tables", type=Path, default=Path("results/tables"))
    ap.add_argument("--figures", type=Path, default=Path("results/figures/analysis"))
    a = ap.parse_args()

    probes, feats = pd.read_csv(a.probes), pd.read_csv(a.features)
    df = dataset(feats)
    cols = [c for c in df if c.startswith("pre.")]
    a.figures.mkdir(parents=True, exist_ok=True)

    steps = eda(probes, feats, df, a.figures)
    sep, f = separability(df, cols, a.figures)
    corr = correlation(df, cols, a.figures)
    pca_auc, sil = dimensionality(df, raw_features(feats, df), cols, a.figures)

    out = {
        "analysis_funnel": steps,
        "analysis_separability": sep,
        "analysis_fisher": f,
        "analysis_correlation": corr,
        "analysis_pca_auc": pca_auc,
        "analysis_silhouette": sil,
    }
    for name, t in out.items():
        t.to_csv(
            a.tables / f"{name}.csv",
            index=name == "analysis_fisher",
            index_label="feature" if name == "analysis_fisher" else None,
        )
        if name != "analysis_fisher":
            print(f"\n{name}\n{t.round(4).to_string(index=False)}")
    print(json.dumps({"figures": sorted(p.name for p in a.figures.glob("*.png"))}))


if __name__ == "__main__":
    main()
