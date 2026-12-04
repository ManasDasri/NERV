"""the med-eeg pair: pac sees gamma riding theta, the ratio sees gamma grow."""

import mne
import numpy as np
import pandas as pd

from probe_eeg.preprocess import PRE, PROBE
from probe_eeg.spectral import features


def epochs(coupled: bool, gamma_uv: float) -> mne.Epochs:
    sf, names = 256, mne.channels.make_standard_montage("biosemi64").ch_names
    t = np.arange(round(PRE[0] * sf), round(PROBE[1] * sf) + 1) / sf
    rng = np.random.default_rng(0)
    x = rng.normal(0, 0.5e-6, (2, 64, len(t)))
    freq = 6 + np.convolve(rng.normal(0, 3, len(t)), np.ones(64) / 64, "same")  # theta drifts
    theta = np.sin(2 * np.pi * np.cumsum(freq) / sf)  # or a shifted copy still couples
    env = (1 + theta) / 2 if coupled else 0.5  # gamma loudest at the theta peak, or flat
    for c in ("Fz", "Pz"):
        x[:, names.index(c)] += 10e-6 * theta + gamma_uv * 1e-6 * env * np.sin(2 * np.pi * 38 * t)
    md = pd.DataFrame({"subject": "s", "session": "x", "probe": [0, 1], "pre_clean": True})
    return mne.EpochsArray(x, mne.create_info(names, sf, "eeg"), tmin=t[0], metadata=md)


def test_pac_sees_coupling_and_shrugs_at_none():
    assert (features(epochs(True, 4))["g.pac"] > 0.01).all()
    assert (features(epochs(False, 4))["g.pac"].abs() < 0.002).all()


def test_ratio_tracks_gamma_power():
    lo, hi = (features(epochs(False, a))["g.ratio"] for a in (2, 4))
    assert np.allclose(hi / lo, 4, rtol=0.1)  # twice the amplitude, four times the power
