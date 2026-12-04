"""stage 9a: med-eeg's gamma/theta biomarkers per probe, from the gamma-kept epochs, label-blind."""

import argparse
import json
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from scipy.signal import hilbert, welch

from probe_eeg.preprocess import PRE

mne.set_log_level("error")

THETA, GAMMA, HIGH = (4.0, 8.0), (30.0, 45.0), (65.0, 95.0)  # high clears 50/60/100 hz in both labs
MINIMAL = ["Fz", "Pz"]  # med-eeg's two-electrode biomarker
MIDLINE = ["Fz", "FCz", "Cz"]  # frontal-midline theta
TEMPORAL = ["FT7", "T7", "TP7", "FT8", "T8", "TP8"]  # over the jaw: the muscle meter
EDGE_S, N_BINS, N_SURR, SEED = 0.5, 18, 200, 42  # med-eeg's pac settings, verbatim
KEY = ["subject", "session", "probe"]


def power(x: np.ndarray, sf: float, band: tuple[float, float]) -> np.ndarray:
    """mean welch power in a band, 2 s segments at 50% overlap like med-eeg's epochs."""
    f, p = welch(x, sf, nperseg=int(2 * sf), axis=-1)
    return p[..., (f >= band[0]) & (f < band[1])].mean(-1)


def pac(phase: np.ndarray, amp: np.ndarray, rng: np.random.Generator) -> float:
    """tort mi minus its mean over circularly shifted surrogates: ~0 when nothing couples."""
    bins = np.minimum(((phase + np.pi) / (2 * np.pi) * N_BINS).astype(int), N_BINS - 1)
    onehot = np.eye(N_BINS)[bins]
    shifts = rng.integers(len(amp) // 10, len(amp) - len(amp) // 10, N_SURR)
    amps = np.stack([amp, *(np.roll(amp, s) for s in shifts)])
    mean = amps @ onehot / onehot.sum(0).clip(1)
    p = np.clip(mean / mean.sum(1, keepdims=True), 1e-12, None)
    mi = 1 + (p * np.log(p)).sum(1) / np.log(N_BINS)
    return float(mi[0] - mi[1:].mean())


def coupling(x: np.ndarray, sf: float) -> np.ndarray:
    """per-epoch pac, averaged over channels; x is (epochs, channels, times)."""
    edge = int(EDGE_S * sf)
    band = {b: mne.filter.filter_data(x, sf, *b, method="iir") for b in (THETA, GAMMA)}
    phase = np.angle(hilbert(band[THETA], axis=-1))[..., edge:-edge]
    amp = np.abs(hilbert(band[GAMMA], axis=-1))[..., edge:-edge]
    rng = np.random.default_rng(SEED)
    return np.array(
        [
            [pac(p, a, rng) for p, a in zip(pe, ae, strict=True)]
            for pe, ae in zip(phase, amp, strict=True)
        ]
    ).mean(1)


def features(ep: mne.Epochs) -> pd.DataFrame:
    """g.* per probe from the 10 s before it: the med-eeg pair on fz+pz, plus theta and muscle."""
    t, sf = ep.times, ep.info["sfreq"]
    x = ep.get_data(copy=False)[..., (t >= PRE[0]) & (t < PRE[1])]
    idx = {c: i for i, c in enumerate(ep.ch_names)}
    m, mid, tmp = ([idx[c] for c in g] for g in (MINIMAL, MIDLINE, TEMPORAL))
    th, ga, hi = (power(x, sf, b) for b in (THETA, GAMMA, HIGH))
    out = {
        "g.ratio": ga[:, m].mean(1) / th[:, m].mean(1),  # med-eeg's minimal_ratio
        "g.pac": coupling(x[:, m], sf),  # med-eeg's minimal_pac
        "g.high_ratio": hi[:, m].mean(1) / th[:, m].mean(1),
        "g.midline_theta": np.log10(th[:, mid].mean(1)),
        "g.muscle": np.log10(hi[:, tmp].mean(1)),
    }
    out |= {f"g.gamma.{c}": np.log10(ga[:, i]) for c, i in idx.items()}
    out |= {f"g.high.{c}": np.log10(hi[:, i]) for c, i in idx.items()}
    md = ep.metadata.reset_index(drop=True)
    md = md[KEY + [c for c in md if c.startswith("g.")]]  # e.g. ds008836's real emg
    md["g_clean"] = ep.metadata.pre_clean.to_numpy()
    return pd.concat([md, pd.DataFrame(out)], axis=1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epochs", type=Path, default=Path("data/interim/gamma_epochs"))
    ap.add_argument("--out", type=Path, default=Path("data/processed/gamma_features.csv"))
    a = ap.parse_args()

    rows = []
    for f in sorted(a.epochs.glob("*-epo.fif")):
        if ".part" in f.name:
            continue
        qc = json.loads(f.with_name(f.name.replace("-epo.fif", "-qc.json")).read_text())
        if qc["usable"]:
            rows.append(features(mne.read_epochs(f)).assign(n_ica_muscle=qc["n_ica_muscle"]))
    df = pd.concat(rows, ignore_index=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"{len(df)} probes x {df.columns.str.startswith('g.').sum()} gamma features -> {a.out}")


if __name__ == "__main__":
    main()
