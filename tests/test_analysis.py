import numpy as np

from probe_eeg.analysis import cohen_d, fisher


def test_fisher_and_d_see_a_planted_shift_and_shrug_at_noise():
    rng = np.random.default_rng(0)
    y = np.tile([0, 1], 500)
    X = rng.normal(size=(len(y), 2))
    X[:, 0] += y  # one sd apart: fisher = 1 / (1 + 1) = 0.5, d = 1
    f = fisher(X, y)
    assert abs(f[0] - 0.5) < 0.1 and f[1] < 0.01
    assert abs(cohen_d(X[:, 0], y) - 1) < 0.15 and abs(cohen_d(X[:, 1], y)) < 0.15
