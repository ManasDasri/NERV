"""stage 10 (exploratory): model a across labs, what it reads, variants, mixed-model slopes."""

import argparse
import json
from pathlib import Path

import mne
import numpy as np
import pandas as pd

from probe_eeg.biomarker import lme, zwithin
from probe_eeg.biomarker import load as load_gamma
from probe_eeg.features import BANDS, band_power
from probe_eeg.models import N_PERM, bootstrap_ci, dataset, lda, loso, shuffle_within, within_auc
from probe_eeg.preprocess import PRE

mne.set_log_level("error")
BANDS5 = {"delta": (1, 4), **BANDS, "low_gamma": (30, 40)}  # 40 hz is the low-pass, so no higher
VARIANTS = {
    "A (theta, alpha, beta)": ("theta", "alpha", "beta"),
    "A + delta": ("delta", "theta", "alpha", "beta"),
    "A + delta + low gamma": tuple(BANDS5),
    "theta only": ("theta",),
}
SHALLOW = {1: 1, 2: 1, 4: 0, 5: 0}  # ds008836 depth -> the "wandering" end, as in stage 6


def pre_power(epochs: Path) -> pd.DataFrame:
    """metadata + pre.<band>.<channel> for every usable recording; one block = one recording."""
    rows = []
    for f in sorted(epochs.glob("*-epo.fif")):
        qc = f.with_name(f.name.replace("-epo.fif", "-qc.json"))
        if ".part" in f.name or not json.loads(qc.read_text())["usable"]:
            continue
        ep = mne.read_epochs(f)
        x = ep.get_data(copy=False)[..., (ep.times >= PRE[0]) & (ep.times < PRE[1])]
        bp = band_power(x, ep.info["sfreq"], 512, BANDS5)
        md = ep.metadata.reset_index(drop=True)
        if "block" in md:
            md["session"] = md.session + "_" + md.block
        cols = {f"pre.{b}.{c}": v[:, i] for b, v in bp.items() for i, c in enumerate(ep.ch_names)}
        rows.append(pd.concat([md, pd.DataFrame(cols)], axis=1))
    return pd.concat(rows, ignore_index=True)


def cols(df: pd.DataFrame, bands, channels=None) -> list[str]:
    """pre.<band>.<channel> columns for these bands (and channels)."""
    parts = [c.split(".") for c in df if c.startswith("pre.")]
    return [".".join(p) for p in parts if p[1] in bands and (channels is None or p[2] in channels)]


def score(name, y, s, groups, n_perm=0) -> dict:
    auc, per = within_auc(y, s, groups)
    d = pd.DataFrame({"y": y, "g": groups}).groupby("g").y.agg(["sum", "count"])
    lo, hi = bootstrap_ci(per, (d["sum"] * (d["count"] - d["sum"]))[per.index])
    row = {"test": name, "within_auc": auc, "ci_lo": lo, "ci_hi": hi, "n": len(y)}
    if n_perm:  # the model never met these people, so its scores stay put and only labels shuffle
        null = [within_auc(shuffle_within(y, groups, k), s, groups)[0] for k in range(n_perm)]
        row["p_perm"] = (1 + np.sum(np.array(null) >= auc)) / (1 + n_perm)
    return row | {"n_subjects": len(per)}


def haufe(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """haufe et al. 2014: what a linear model reads (cov @ w), not how it weighs it."""
    return np.cov(X.T) @ lda().fit(X, y).coef_[0]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epochs", type=Path, default=Path("data/interim/epochs"))
    ap.add_argument("--replication", type=Path, default=Path("data/interim/ds008836"))
    ap.add_argument("--out", type=Path, default=Path("results/tables"))
    ap.add_argument("--perm", type=int, default=N_PERM)
    a = ap.parse_args()

    rep = pre_power(a.replication)
    raw = {"ds001787": pre_power(a.epochs), "ds008836": rep.assign(y=rep.depth.map(SHALLOW))}
    # model a needs only the pre window, so a noisy reaction doesn't bench a probe here
    labs = {k: dataset(v.assign(probe_clean=True, erp_dev_uv=0.0)) for k, v in raw.items()}

    rows = []  # each lab on its own, leave one person out, every variant tried
    for lab, df in labs.items():
        y, g = df.y.to_numpy(), df.subject.to_numpy()
        for name, bands in VARIANTS.items():
            rows.append(score(f"{lab}: {name}", y, loso(df[cols(df, bands)], y, g), g))

    shared = [{c.split(".")[2] for c in cols(df, ("theta",))} for df in labs.values()]
    for tr, te in [("ds001787", "ds008836"), ("ds008836", "ds001787")]:
        train, test = labs[tr], labs[te]
        for name, bands in list(VARIANTS.items())[:2]:  # frozen a, and its one candidate change
            c = cols(train, bands, shared[0] & shared[1])
            s = lda().fit(train[c], train.y).decision_function(test[c])
            y, g = test.y.to_numpy(), test.subject.to_numpy()
            rows.append(score(f"{tr} -> {te}: {name}", y, s, g, a.perm))

    df = labs["ds001787"]
    c = cols(df, VARIANTS["A (theta, alpha, beta)"])
    pattern = pd.Series(haufe(df[c].to_numpy(), df.y.to_numpy()), index=c, name="pattern")
    pattern.index = pd.MultiIndex.from_tuples([i.split(".")[1:] for i in c], names=["band", "ch"])

    g = load_gamma(Path("data/processed/features.csv"), Path("data/processed/gamma_features.csv"))
    z = zwithin(g[g.g_clean].reset_index(drop=True))
    slopes = pd.concat(  # barr et al. 2013: a within-person effect should survive its own slope
        [
            lme(z, "G1 random slope", "q1 ~ ratio + pac + time", "~ratio"),
            lme(z, "G2 random slope", "q2 ~ midline_theta + time", "~midline_theta"),
        ],
        ignore_index=True,
    )

    a.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out / "audit_models.csv", index=False)
    pattern.to_csv(a.out / "audit_pattern.csv")
    slopes.to_csv(a.out / "audit_slopes.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False), "\n")
    print(pattern.groupby(level="band").agg(["mean", "min", "max"]).round(3), "\n")
    print(slopes.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
