"""stage 9: med-eeg's label bug reproduced on purpose, and a planted ratio effect found."""

import numpy as np
import pandas as pd

from probe_eeg.biomarker import positional, run


def test_positional_labels_slide_after_a_zero():
    # true answers q1=0, q2=2, q3=1 send triggers [4, 2]: med-eeg reads q1=2, q2=1
    assert positional([4, 2])[:2] == [2.0, 1.0] and np.isnan(positional([4, 2])[2])


def test_g1_finds_a_planted_ratio_effect_within_people():
    rng, rows = np.random.default_rng(0), []
    for k in range(10):
        for ses in ("ses-01", "ses-02"):
            for i in range(25):
                r = rng.normal()
                row = {"subject": f"s{k}", "session": ses, "probe": i, "onset_s": 60.0 * i}
                row |= {"group": "expert" if k < 5 else "novice", "sex": "MF"[k % 2]}
                row |= {"q1": float(np.clip(np.round(1.5 + 0.8 * r + rng.normal(0, 0.5)), 0, 3))}
                row |= {"q2": float(rng.integers(0, 4)), "q3": 1.0, "pre_clean": True}
                row |= {"probe_clean": True, "erp_dev_uv": 10.0, "g_clean": True, "n_ica_muscle": k}
                row |= {
                    "g.ratio": 10 + r + 5 * k,
                    "g.pac": rng.normal(),
                    "g.high_ratio": rng.normal(),
                }
                row |= {"g.midline_theta": rng.normal(), "g.muscle": rng.normal()}
                row |= {
                    f"{p}.{c}": rng.normal()
                    for p in ("pre.alpha", "g.gamma", "g.high")
                    for c in ("Fz", "Pz", "Oz")
                }
                rows.append(row)
    tests, summary, _, personal = run(pd.DataFrame(rows), bids=None, n_perm=9)
    g1 = tests.query("test == 'G1' and term == 'ratio'").iloc[0]
    assert g1.coef > 0.3 and g1.p < 1e-6 and g1.p_holm >= g1.p  # 5 * k offsets are scaled away
    assert {"G1", "G2", "G3", "muscle a", "muscle b", "muscle c", "high gamma"} <= set(tests.test)
    assert "explore: gamma or theta" in set(tests.test)
    assert set(summary.model) == {"A", "pair", "A+G"} and len(personal) > 0
