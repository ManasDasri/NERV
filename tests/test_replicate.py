"""the real-emg meter reads the right 10 s, and a missing lead gives nan, not a crash."""

import mne
import numpy as np

from probe_eeg.replicate import emg_meter


def test_emg_meter_reads_each_pre_window():
    sf = 256
    t = np.arange(0, 120, 1 / sf)
    x = np.random.default_rng(0).normal(0, 1e-6, (2, len(t)))
    x[:, (t >= 50) & (t < 60)] += 20e-6 * np.sin(2 * np.pi * 80 * t[(t >= 50) & (t < 60)])
    raw = mne.io.RawArray(x, mne.create_info(["EMG1", "EMG2"], sf, "emg"))
    hot, calm = emg_meter(raw, np.array([60.05, 100.05]))  # pre windows 50-60 s and 90-100 s
    assert hot > calm + 1  # 10x the power, log10
    assert np.isnan(emg_meter(None, np.array([60.0]))).all()
