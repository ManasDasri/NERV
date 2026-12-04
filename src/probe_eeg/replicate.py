"""stage 6: the same pipeline on ds008836 (vipassana, depth 1-5, another lab)."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mne
import numpy as np
import pandas as pd

from probe_eeg.biomarker import lme, zwithin
from probe_eeg.features import features
from probe_eeg.figures import erp_figure
from probe_eeg.models import dataset, evaluate
from probe_eeg.preprocess import MAX_BAD, PRE, PROBE, UNKNOWN_QA_S, VERSION, clean, epoch
from probe_eeg.spectral import HIGH, power
from probe_eeg.spectral import features as gamma_features

mne.set_log_level("error")
BLOCKS = ("silent_probe", "sapo_probe")  # prompted blocks only; "emerge" reports are self-timed
N1_AFTER_SOUND_S = 0.1  # the textbook n1 latency, used to turn the measured n1 into a delay
SHALLOW = {1: 1, 2: 1, 4: 0, 5: 0}  # depth -> 1 = shallow, the "wandering" end
GAMMA_60 = {"band": (1.0, None), "notch": (60.0, 120.0)}  # santa monica mains


def prompts(events: Path) -> pd.DataFrame:
    """one row per prompt: onset, block, depth (nan unless 1-5), and when the q&a ended."""
    ev = pd.read_csv(events, sep="\t")
    rows = []
    for block in BLOCKS:
        b = ev[ev.block == block]
        starts = b[b.trial_type == "prompt_window_begin"].onset.to_numpy()
        for i, t in enumerate(starts):
            nxt = starts[i + 1] if i + 1 < len(starts) else np.inf
            after = b[(b.onset > t) & (b.onset < nxt)]
            depth = after[after.trial_type == "depth_rating"].depth.astype(float)
            conf = after[after.trial_type == "confidence_rating"].onset
            d = depth.iloc[0] if len(depth) else np.nan
            rows.append(
                {
                    "block": block,
                    "probe": i,
                    "onset_s": t,
                    "depth": d if 1 <= d <= 5 else np.nan,  # 0, 6, 8: clicker slips
                    "qa_s": conf.iloc[0] - t if len(conf) else UNKNOWN_QA_S,
                }
            )
    return pd.DataFrame(rows, columns=["block", "probe", "onset_s", "depth", "qa_s"])


def emg_meter(emg: mne.io.Raw | None, onsets: np.ndarray) -> np.ndarray:
    """log10 65-95 hz power on the real emg leads over each 10 s pre window."""
    if emg is None:
        return np.full(len(onsets), np.nan)
    emg.filter(1.0, None, picks="emg").notch_filter(GAMMA_60["notch"], picks="emg")
    x, sf = emg.get_data(), emg.info["sfreq"]  # mne: emg isn't "data", so picks spelled out
    i = np.round((onsets + PRE[0]) * sf).astype(int)[:, None] + np.arange(int(10 * sf))
    return np.log10(power(x[:, i], sf, HIGH).mean(0))


def run(bids: Path, sub: str, ses: str, out: Path, gamma: bool = False) -> list[dict]:
    """clean and epoch each prompted block in one session (cropped: 90 min -> ~35)."""
    name = f"{sub}_{ses}_task-meditation"
    eeg = bids / sub / ses / "eeg"
    table, qcs = prompts(eeg / f"{name}_events.tsv"), []
    for block, p in table.groupby("block"):
        stem = f"{sub}_{ses}_{block}"
        target, qc_path = out / f"{stem}-epo.fif", out / f"{stem}-qc.json"
        if target.exists() and qc_path.exists():
            qc = json.loads(qc_path.read_text())
            if qc.get("version") == VERSION:
                qcs.append(qc)
                continue
        start = max(p.onset_s.min() + PRE[0] - 30, 0)  # 30 s of runway for the filters
        stop = p.onset_s.max() + PROBE[1] + 30
        raw = mne.io.read_raw_eeglab(eeg / f"{name}_eeg.set", preload=False)
        chans = pd.read_csv(eeg / f"{name}_channels.tsv", sep="\t")
        emg = chans.name[chans.type == "EMG"].tolist() if gamma else []
        raw = (
            raw.pick(chans.name[chans.type == "EEG"].tolist() + emg)
            .crop(start, min(stop, raw.times[-1]))
            .load_data()
            .set_channel_types(dict.fromkeys(emg, "emg"))
            .apply_function(lambda x: np.nan_to_num(x), picks="all")  # aux leads can end on nan
            .resample(256)
        )
        muscle = raw.copy().pick(emg) if emg else None
        raw = mne.add_reference_channels(raw.pick("eeg"), "FCz")  # online ref, back in play
        raw.set_montage("standard_1005")
        raw, qc = clean(raw, **(GAMMA_60 if gamma else {}))
        rel = p.assign(onset_s=p.onset_s - start, subject=sub, session=ses)
        ep = epoch(raw, rel, rel.onset_s.to_numpy())
        assert len(ep) == len(rel), "an epoch fell off the crop"
        if gamma:
            ep.metadata = ep.metadata.assign(**{"g.emg": emg_meter(muscle, rel.onset_s.to_numpy())})

        tmp = out / f"{stem}.part-epo.fif"
        ep.save(tmp, overwrite=True)
        os.replace(tmp, target)
        qc |= {"version": VERSION, "usable": qc["n_bad"] <= MAX_BAD, "subject": sub}
        qc |= {"session": ses, "block": block, "n_epochs": len(ep)}
        qc |= {"n_pre_clean": int(ep.metadata.pre_clean.sum())}
        qc |= {"n_probe_clean": int(ep.metadata.probe_clean.sum())}
        qc_path.write_text(json.dumps(qc))
        qcs.append(qc)
    return qcs


def gamma_replication(qc: pd.DataFrame, out: Path) -> pd.DataFrame:
    """g1 on ds008836 (docs/GAMMA_PLAN.md): depth ~ ratio + pac + time, then + the real emg."""
    rows = []
    for r in qc[qc.usable].itertuples():
        ep = mne.read_epochs(out / f"{r.subject}_{r.session}_{r.block}-epo.fif")
        md = ep.metadata.assign(session=f"{r.session}_{r.block}")  # one recording = one block
        ep.metadata = md
        f = gamma_features(ep)
        rows.append(f.assign(depth=md.depth.to_numpy(), onset_s=md.onset_s.to_numpy()))
    z = zwithin(pd.concat(rows, ignore_index=True).query("g_clean").reset_index(drop=True))
    return pd.concat(
        [
            lme(z, "G1 ds008836", "depth ~ ratio + pac + time"),
            lme(z, "G1 ds008836 + emg", "depth ~ ratio + pac + time + emg"),
            lme(z, "explore: gamma or theta", "depth ~ gamma + theta + time"),
        ],
        ignore_index=True,
    )


def kaggle(bids: Path, plain: Path, gamma: Path, out: Path) -> None:
    """rated 10 s pre windows from both cleans, like stage 9c's ds001787 cut -> out/."""
    qcs = [pd.read_csv(d / "qc.csv").query("usable") for d in (plain, gamma)]
    both = qcs[0].merge(qcs[1][["subject", "session", "block"]])  # usable in both cleans
    xs, xg, metas = [], [], []
    for r in both.itertuples():
        stem = f"{r.subject}_{r.session}_{r.block}-epo.fif"
        ep, eg = mne.read_epochs(plain / stem), mne.read_epochs(gamma / stem)
        keep = (ep.metadata.pre_clean & eg.metadata.pre_clean).to_numpy()
        for e, step, acc in ((ep, 2, xs), (eg, 1, xg)):  # 0.1-40 hz at 128 hz; gamma at 256
            x = e.get_data(copy=False)[keep][..., ::step]
            x = x[..., (e.times[::step] >= PRE[0]) & (e.times[::step] < PRE[1])]
            # z per channel over the recording's clean prompts, rated or not: labels unseen
            acc.append((x - x.mean((0, 2), keepdims=True)) / x.std((0, 2), keepdims=True))
        metas.append(eg.metadata[keep].assign(session=r.session))
    meta = pd.concat(metas, ignore_index=True)
    rated = meta.depth.notna().to_numpy()
    people = pd.read_csv(bids / "participants.tsv", sep="\t").set_index("participant_id")
    labels = meta[rated].reset_index(drop=True)
    labels = labels[["subject", "session", "block", "probe"]].assign(
        depth=labels.depth.astype(int),
        label=labels.depth.map(SHALLOW).astype("Int64"),  # 1 shallow, 0 deep, blank for 3
        emg=labels["g.emg"],  # log10 65-95 hz on the real emg leads, same 10 s
        age=labels.subject.map(people.age),
        sex=labels.subject.map(people.sex),
        years=labels.subject.map(people.meditation_years_experience),
    )
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "ds008836_pre.npz",
        pre=np.concatenate(xs)[rated].astype(np.float16),
        pre_gamma=np.concatenate(xg)[rated].astype(np.float16),
        depth=labels.depth.to_numpy(),
        groups=labels.subject.to_numpy().astype(str),
    )
    labels.rename_axis("row").to_csv(out / "labels.csv")
    pd.Series(ep.ch_names, name="channel").rename_axis("index").to_csv(out / "channels.csv")
    print(f"{rated.sum()} rated prompts, {labels.subject.nunique()} people -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bids", type=Path, default=Path("data/raw/ds008836"))
    ap.add_argument("--out", type=Path)
    ap.add_argument("--gamma", action="store_true", help="gamma-kept clean + the g1 replication")
    ap.add_argument("--jobs", type=int, default=3)  # 16 gb laptop; each job holds a 35 min block
    ap.add_argument("--perm", type=int, default=1000)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--kaggle", type=Path, help="write the kaggle cut here and stop")
    a = ap.parse_args()
    if a.kaggle:
        cleans = Path("data/interim/ds008836"), Path("data/interim/ds008836_gamma")
        return kaggle(a.bids, *cleans, a.kaggle)
    a.out = a.out or Path("data/interim/ds008836" + ("_gamma" if a.gamma else ""))

    people = pd.read_csv(a.bids / "participants.tsv", sep="\t")
    subs = people[people.in_analysis == "yes"].participant_id  # the authors' own inclusion
    subs = [s for s in subs if not a.only or s in a.only]
    a.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.jobs) as pool:
        jobs = [
            pool.submit(run, a.bids, s, ses.name, a.out, a.gamma)
            for s in subs
            for ses in sorted((a.bids / s).glob("ses-*"))
        ]
        qc = pd.DataFrame([q for j in jobs for q in j.result()])
    qc.to_csv(a.out / "qc.csv", index=False)
    print(qc.drop(columns="bad_channels").to_string(index=False))
    if a.gamma:
        tests = gamma_replication(qc, a.out)
        tests.to_csv("results/tables/ds008836_gamma.csv", index=False)
        return print(tests.round(4).to_string(index=False))

    # where does the prompt's voice land? measured label-blind, like the 0.59 s in ds001787.
    fig = Path("results/figures/ds008836_erp_qc.png")
    n1 = erp_figure(a.out, fig, n1_search=(0.05, 1.2), delay=None)
    delay = round(n1 - N1_AFTER_SOUND_S, 2)
    assert delay + 1.01 <= PROBE[1], "voice lands too late for the saved probe window"
    print(f"N1 at {n1 * 1e3:.0f} ms -> voice lands ~{delay:.2f} s after the prompt marker")

    usable = set(qc[qc.usable].apply(lambda r: f"{r.subject}_{r.session}_{r.block}", axis=1))
    eps = [mne.read_epochs(a.out / f"{u}-epo.fif") for u in sorted(usable)]
    feats = pd.concat([features(ep, delay) for ep in eps], ignore_index=True)
    feats["session"] = feats.session + "_" + feats.block  # one recording = one block
    feats["y"] = feats.depth.map(SHALLOW)
    scores, per, summary = evaluate(dataset(feats), a.perm)
    tables = Path("results/tables")
    summary.assign(delay_s=delay).to_csv(tables / "ds008836_summary.csv", index=False)
    per.to_csv(tables / "ds008836_subject_auc.csv", index_label="subject")
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
