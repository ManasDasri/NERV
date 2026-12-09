import numpy as np
import pandas as pd

from probe_eeg.explain import linear_shap, separation
from probe_eeg.models import loso


def test_linear_shap_reconstructs_held_out_scores():
    rng = np.random.default_rng(42)
    g = np.repeat(np.arange(4), 12)
    y = np.tile([0, 1], 24)
    X = rng.normal(size=(len(y), 3)) + y[:, None]
    values, base, scores = linear_shap(X, y, g)
    np.testing.assert_allclose(scores, loso(X, y, g))
    np.testing.assert_allclose(base + values.sum(axis=1), scores)
    # Held-out labels cannot alter that fold's explanations.
    changed = y.copy()
    changed[g == 0] = 1 - changed[g == 0]
    other, other_base, _ = linear_shap(X, changed, g)
    np.testing.assert_allclose(values[g == 0], other[g == 0])
    np.testing.assert_allclose(base[g == 0], other_base[g == 0])


def test_separation_signs_the_feature_that_tracks_the_label():
    rng = np.random.default_rng(0)
    g = np.repeat(np.array(["a", "b", "c"]), 20)
    y = np.tile([0, 1], 30)
    local = pd.DataFrame({"up": y + rng.normal(0, 0.1, 60), "noise": rng.normal(0, 0.1, 60)})
    d = separation(local, y, g)
    assert d["up"] > 0.8 and abs(d["noise"]) < 0.1
