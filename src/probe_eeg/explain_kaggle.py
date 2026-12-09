"""Exploratory SHAP on the published 485-probe Kaggle export (not frozen Model A)."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import welch

from probe_eeg.explain import explain
from probe_eeg.models import within_auc


def load_export(folder):
    """Extract spectral inputs from the 128 Hz pre-probe waveforms."""
    labels = pd.read_csv(folder / "labels.csv")
    channels = pd.read_csv(folder / "channels.csv").sort_values("index")
    data = np.load(folder / "eegnet_pre.npz", allow_pickle=False)
    x = data["pre"].astype(np.float32)
    np.testing.assert_array_equal(labels.subject.to_numpy(), data["groups"])
    np.testing.assert_array_equal(labels.label.to_numpy(), data["y"])
    np.testing.assert_array_equal(labels.row.to_numpy(), np.arange(len(x)))
    np.testing.assert_array_equal(channels["index"], np.arange(x.shape[1]))
    freq, power = welch(x, fs=128, nperseg=256, axis=-1)
    cols = {}
    for band, (lo, hi) in {"theta": (4, 8), "alpha": (8, 13), "beta": (13, 30)}.items():
        p = np.log10(np.maximum(power[..., (freq >= lo) & (freq < hi)].mean(-1), 1e-30))
        cols.update({f"pre.{band}.{ch}": p[:, i] for i, ch in enumerate(channels.channel)})
    feats = pd.DataFrame(cols)
    groups = feats.groupby([labels.subject, labels.session])
    z = ((feats - groups.transform("mean")) / groups.transform("std")).fillna(0)
    meta = labels[["subject", "session", "probe"]].assign(y=data["y"])
    return pd.concat([meta, z], axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results/explainability/kaggle"))
    args = parser.parse_args()
    df = load_export(args.folder)
    summary = explain(df, args.out, title="Kaggle spectral LDA")
    local = pd.read_csv(args.out / "shap_local.csv")
    auc, _ = within_auc(local.y, local.score, local.subject)
    pd.DataFrame([{"n_probes": len(df), "n_subjects": df.subject.nunique(),
                   "within_auc": auc}]).to_csv(args.out / "metrics.csv", index=False)
    print(summary.head(10), "\nWithin-person AUC", auc)


if __name__ == "__main__":
    main()
