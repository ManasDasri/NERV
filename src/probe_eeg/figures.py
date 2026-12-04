"""figures for the write-up: run with `python -m probe_eeg.figures`."""

import argparse
from pathlib import Path

import matplotlib
import mne
import numpy as np
import pandas as pd

from probe_eeg.preprocess import PROBE, SOUND_DELAY_S

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (after the backend, or macOS opens windows)

mne.set_log_level("error")
VERTEX = ["Cz", "FCz", "C1", "C2", "FC1", "FC2"]  # where hearing a voice shows up first


def erp_figure(
    epochs_dir: Path,
    fig_path: Path,
    n1_search: tuple[float, float] = (SOUND_DELAY_S + 0.05, SOUND_DELAY_S + 0.25),
    delay: float | None = SOUND_DELAY_S,
) -> float:
    """grand-average voice erp, labels unseen (no peeking pre-registration); returns n1 (s)."""
    per_subject = {}
    for f in sorted(epochs_dir.glob("*-epo.fif")):
        if ".part" in f.name:
            continue
        ep = mne.read_epochs(f).crop(*PROBE)
        ep = ep[ep.metadata.probe_clean.to_numpy()].apply_baseline((PROBE[0], 0))
        x = ep.copy().pick(VERTEX).get_data(copy=False).mean(1) * 1e6
        per_subject.setdefault(ep.metadata.subject.iloc[0], []).append(x)

    t = ep.times
    subs = np.array([np.concatenate(v).mean(0) for v in per_subject.values()])
    mean, sem = subs.mean(0), subs.std(0, ddof=1) / np.sqrt(len(subs))
    win = (t > n1_search[0]) & (t < n1_search[1])  # n1 lives here
    n1 = float(t[win][np.argmin(mean[win])])

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(t * 1e3, mean, color="C0", label=f"all clean probes ({len(subs)} subjects)")
    ax.fill_between(t * 1e3, mean - sem, mean + sem, color="C0", alpha=0.25)
    ax.axvline(0, color="k", lw=0.8)
    if delay is not None:
        ax.axvline(delay * 1e3, color="k", ls=":", lw=0.8, label="voice reaches the ear")
    ax.axvline(n1 * 1e3, color="grey", ls="--", lw=0.8, label=f"N1 at {n1 * 1e3:.0f} ms")
    ax.set(
        xlabel="ms after probe trigger",
        ylabel="µV (fronto-central mean)",
        title="The brain hears the voice (QC: labels not used)",
    )
    ax.legend(frameon=False)
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    return n1


def auc_figure(table: Path, fig_path: Path) -> None:
    """per-subject auc for a, b, c; a line per person, hollow = fewer than 3 of a class."""
    per = pd.read_csv(table, index_col="subject")
    fig, ax = plt.subplots(figsize=(5, 4))
    for _, r in per.iterrows():
        ax.plot([0, 1, 2], r[["A", "B", "C"]], color="grey", lw=0.6, alpha=0.5)
        ax.scatter(
            [0, 1, 2],
            r[["A", "B", "C"]],
            s=24,
            zorder=3,
            color=["C0", "C1", "C2"],
            facecolor=["C0", "C1", "C2"] if r.solid else "none",
        )
    ax.axhline(0.5, color="k", ls=":", lw=0.8)
    ax.set_xticks([0, 1, 2], ["A: before", "B: the reaction", "C: both"])
    ax.set(
        ylabel="AUC within subject (MW vs MED)",
        ylim=(0, 1),
        title="One line per person (dotted = chance)",
    )
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epochs", type=Path, default=Path("data/interim/epochs"))
    ap.add_argument("--out", type=Path, default=Path("results/figures/erp_qc.png"))
    ap.add_argument("--aucs", type=Path, default=Path("results/tables/subject_auc.csv"))
    a = ap.parse_args()
    print(f"N1 at {erp_figure(a.epochs, a.out) * 1e3:.0f} ms after the trigger -> {a.out}")
    if a.aucs.exists():  # only after `make models`
        auc_figure(a.aucs, a.out.with_name("subject_auc.png"))


if __name__ == "__main__":
    main()
