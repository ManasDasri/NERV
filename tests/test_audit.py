"""haufe patterns: a channel the model leans on only to cancel noise reads as ~0."""

import numpy as np

from probe_eeg.audit import haufe
from probe_eeg.models import lda


def test_haufe_ignores_noise_the_model_subtracts():
    rng = np.random.default_rng(0)
    y, noise = np.repeat([0, 1], 200), rng.normal(0, 3, 400)
    X = np.c_[y + noise + rng.normal(0, 0.1, 400), noise]  # x2 is pure noise, x1 = signal + x2
    assert abs(lda().fit(X, y).coef_[0][1]) > 1  # the model weighs x2 heavily...
    p = haufe(X, y)
    assert abs(p[1]) < 0.2 * abs(p[0])  # ...yet x2 carries none of the class difference
