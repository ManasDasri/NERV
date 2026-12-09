"""Exploratory, held-out interventional linear SHAP for frozen Model A."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import LeaveOneGroupOut

from probe_eeg.models import dataset, lda, within_auc


def linear_shap(X, y, groups):
    """shap's linear explainer on lda log odds, each fold's training probes as background."""
    X = np.asarray(X, dtype=float)
    y, groups = np.asarray(y), np.asarray(groups)
    values = np.empty_like(X)
    base = np.empty(len(X))
    scores = np.empty(len(X))
    for train, test in LeaveOneGroupOut().split(X, y, groups):
        model = lda().fit(X[train], y[train])
        w, b = model.coef_[0], model.intercept_[0]
        masker = shap.maskers.Independent(X[train], max_samples=len(train))
        explainer = shap.LinearExplainer((w, b), masker)
        values[test] = explainer.shap_values(X[test])
        # closed form for a linear model: w_j (x_j - mean_j); the package must agree
        np.testing.assert_allclose(values[test], (X[test] - X[train].mean(0)) * w, atol=1e-8)
        base[test] = explainer.expected_value
        scores[test] = model.decision_function(X[test])
    np.testing.assert_allclose(base + values.sum(axis=1), scores, atol=1e-8)
    return values, base, scores


def separation(local, y, subject):
    """per person, mean shap on mind wandering minus on meditation, then averaged over people."""
    local = local.reset_index(drop=True)
    both = pd.Series(y).groupby(subject).transform("nunique").to_numpy() == 2
    means = local[both].groupby([subject[both], y[both]]).mean()
    return (means.xs(1, level=1) - means.xs(0, level=1)).mean()


def explain(df, out, title="Model A"):
    features = [c for c in df if c.startswith("pre.")]
    values, base, scores = linear_shap(df[features], df.y, df.subject)
    out.mkdir(parents=True, exist_ok=True)
    metadata = df[["subject", "session", "probe", "y"]].reset_index(drop=True)
    local = pd.DataFrame(values, columns=features)
    pd.concat([metadata.assign(base_value=base, score=scores), local], axis=1).to_csv(
        out / "shap_local.csv", index=False
    )
    y, subject = metadata.y.to_numpy(), metadata.subject.to_numpy()
    # equal participant weighting rather than letting prolific participants dominate
    importance = local.abs().groupby(subject).mean().mean().sort_values(ascending=False)
    summary = importance.rename("mean_abs_shap").to_frame()
    summary["share"] = summary.mean_abs_shap / summary.mean_abs_shap.sum()
    summary["mw_minus_med"] = separation(local, y, subject)
    summary.to_csv(out / "shap_global.csv", index_label="feature")

    band_of = {c: c.split(".")[1] for c in features}
    by_band = local.T.groupby(band_of).sum().T
    bands = pd.DataFrame(
        {
            "share": summary.share.groupby(band_of).sum(),
            "mw_minus_med": separation(by_band, y, subject),
            "within_auc": {b: within_auc(y, by_band[b].to_numpy(), subject)[0] for b in by_band},
        }
    )
    bands.to_csv(out / "shap_bands.csv", index_label="band")

    fig, ax = plt.subplots(figsize=(8, 6))
    importance.head(20).sort_values().plot.barh(ax=ax)
    ax.axvline(importance.mean(), color="gray", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Mean |SHAP| (LDA log odds, equal participant weight); dashed: mean feature")
    ax.set_title(f"{title}: held-out participant feature attribution")
    fig.tight_layout()
    fig.savefig(out / "shap_global.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))
    for ax, col, ref, name in [
        (axes[0], "share", 1 / len(bands), "Share of total |SHAP|"),
        (axes[1], "mw_minus_med", 0, "Band SHAP, wandering − meditating"),
        (axes[2], "within_auc", 0.5, "Within-person AUC of band SHAP"),
    ]:
        bands[col].plot.bar(ax=ax, color="tab:purple")
        ax.axhline(ref, color="black", linestyle="--", linewidth=0.8)
        ax.set_title(name)
        ax.tick_params(axis="x", rotation=0)
    axes[2].set_ylim(0.4, None)
    fig.suptitle(f"{title}: per band")
    fig.tight_layout()
    fig.savefig(out / "shap_bands.png", dpi=160)
    plt.close(fig)

    top = importance.head(12).index[::-1]
    fig, ax = plt.subplots(figsize=(9, 6))
    rng = np.random.default_rng(42)
    for i, feature in enumerate(top):
        points = ax.scatter(
            local[feature],
            i + rng.uniform(-0.24, 0.24, len(df)),
            c=df[feature],
            cmap="coolwarm",
            vmin=-2,
            vmax=2,
            s=8,
            alpha=0.6,
            linewidths=0,
        )
    ax.set_yticks(range(len(top)), top)
    ax.axvline(0, color="gray", linewidth=0.8)
    ax.set_xlabel("Signed SHAP value (LDA log odds)")
    ax.set_title(f"{title}: local feature contributions")
    fig.colorbar(points, ax=ax, label="Standardized feature value")
    fig.tight_layout()
    fig.savefig(out / "shap_signed.png", dpi=160)
    plt.close(fig)

    auc, _ = within_auc(y, scores, subject)
    metrics = {"n_probes": len(df), "n_subjects": len(set(subject)), "within_auc": auc}
    pd.DataFrame([metrics]).to_csv(out / "metrics.csv", index=False)
    return summary, bands, auc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=Path("data/processed/features.csv"))
    parser.add_argument("--out", type=Path, default=Path("results/explainability/model_a"))
    args = parser.parse_args()
    summary, bands, auc = explain(dataset(pd.read_csv(args.features)), args.out)
    print(summary.head(20), "\n", bands, "\nWithin-person AUC", auc)


if __name__ == "__main__":
    main()
