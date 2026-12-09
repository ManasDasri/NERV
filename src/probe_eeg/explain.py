"""Exploratory, held-out interventional linear SHAP for frozen Model A."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut

from probe_eeg.models import dataset, lda


def linear_shap(X, y, groups):
    """Exact SHAP on LDA log odds with each fold's training mean as background."""
    X = np.asarray(X, dtype=float)
    y, groups = np.asarray(y), np.asarray(groups)
    values = np.empty_like(X)
    base = np.empty(len(X))
    scores = np.empty(len(X))
    for train, test in LeaveOneGroupOut().split(X, y, groups):
        model = lda().fit(X[train], y[train])
        mean = X[train].mean(axis=0)
        values[test] = (X[test] - mean) * model.coef_[0]
        base[test] = model.decision_function(mean[None, :])[0]
        scores[test] = model.decision_function(X[test])
    np.testing.assert_allclose(base + values.sum(axis=1), scores, atol=1e-8)
    return values, base, scores


def explain(df, out, title="Model A"):
    features = [c for c in df if c.startswith("pre.")]
    values, base, scores = linear_shap(df[features], df.y, df.subject)
    out.mkdir(parents=True, exist_ok=True)
    metadata = df[["subject", "session", "probe", "y"]].reset_index(drop=True)
    local = pd.DataFrame(values, columns=features)
    pd.concat([metadata.assign(base_value=base, score=scores), local], axis=1).to_csv(
        out / "shap_local.csv", index=False
    )
    # Equal participant weighting rather than letting prolific participants dominate.
    importance = local.abs().groupby(metadata.subject).mean().mean().sort_values(ascending=False)
    summary = importance.rename("mean_abs_shap").to_frame()
    summary["mean_shap"] = local.groupby(metadata.subject).mean().mean()
    summary.to_csv(out / "shap_global.csv", index_label="feature")
    fig, ax = plt.subplots(figsize=(8, 6))
    importance.head(20).sort_values().plot.barh(ax=ax)
    ax.set_xlabel("Mean absolute SHAP (LDA log odds; equal participant weight)")
    ax.set_title(f"{title}: held-out participant feature attribution")
    fig.tight_layout()
    fig.savefig(out / "shap_global.png", dpi=160)
    plt.close(fig)
    top = importance.head(12).index[::-1]
    fig, ax = plt.subplots(figsize=(9, 6))
    rng = np.random.default_rng(42)
    for i, feature in enumerate(top):
        points = ax.scatter(local[feature], i + rng.uniform(-0.24, 0.24, len(df)),
                            c=df[feature], cmap="coolwarm", vmin=-2, vmax=2,
                            s=8, alpha=0.6, linewidths=0)
    ax.set_yticks(range(len(top)), top)
    ax.axvline(0, color="gray", linewidth=0.8)
    ax.set_xlabel("Signed SHAP value (LDA log odds)")
    ax.set_title(f"{title}: local feature contributions")
    fig.colorbar(points, ax=ax, label="Standardized feature value")
    fig.tight_layout()
    fig.savefig(out / "shap_signed.png", dpi=160)
    plt.close(fig)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=Path("data/processed/features.csv"))
    parser.add_argument("--out", type=Path, default=Path("results/explainability"))
    args = parser.parse_args()
    print(explain(dataset(pd.read_csv(args.features)), args.out).head(20))


if __name__ == "__main__":
    main()
