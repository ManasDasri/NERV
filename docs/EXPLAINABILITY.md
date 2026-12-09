# Exploratory SHAP audit

Run `make features` if the processed table is absent, then `make explain`. For the
published Kaggle subset: `make explain-kaggle KAGGLE_EXPORT=/path/to/extracted`.
The frozen Model A (theta, alpha and beta pre-probe features) is unchanged. This is a
post-registration exploratory analysis, not a new frozen result.

## Method

- **Held out.** Each probe is explained by the leave-one-participant-out model that never
  trained on that participant. The background is that fold's training probes.
- **Package.** Values come from `shap.LinearExplainer` with an independent masker
  (interventional SHAP), on the LDA decision score (log odds).
- **Exact.** For a linear model, interventional SHAP has a closed form,
  φ_j = w_j (x_j − E_train[x_j]). The code checks the package against it in every fold,
  and checks that baseline + Σ φ_j equals the held-out score.
- Positive φ pushes a probe towards mind wandering; negative towards meditation.

## Outputs (`results/explainability/<model>/`)

| File | Contents |
|---|---|
| `shap_global.csv` | Per feature: mean \|φ\| (equal participant weight), its share of the total, and `mw_minus_med` |
| `shap_bands.csv` | Per band: share of \|φ\|, `mw_minus_med`, and the within-person AUC of that band's summed φ |
| `shap_global.png` | Top 20 features by mean \|φ\| |
| `shap_bands.png` | The band table as three panels |
| `shap_signed.png` | Signed φ per probe for the top 12 features, coloured by feature value |
| `metrics.csv` | Probes, participants, within-person AUC of the scores explained |
| `shap_local.csv` | φ per probe (generated locally, not committed) |

`mw_minus_med`: per participant, mean φ on mind-wandering probes minus mean φ on
meditation probes, averaged over participants with both. It replaces a plain mean φ,
which is about 0 for every feature here by construction: features are z-scored within
each recording, so each participant's mean φ is 0.

## Results

| | Model A (frozen features) | Kaggle spectral LDA |
|---|---|---|
| Probes, participants | 490, 22 | 485, 22 |
| Within-person AUC | 0.597 | 0.561 |
| Share of \|φ\|: theta / alpha / beta | 0.33 / 0.34 / 0.33 | 0.34 / 0.37 / 0.29 |
| `mw_minus_med`: theta / alpha / beta | **+0.35** / −0.04 / +0.03 | **+0.26** / −0.11 / −0.03 |
| Within-person AUC of band φ: theta / alpha / beta | **0.62** / 0.46 / 0.54 | **0.62** / 0.41 / 0.53 |
| Top feature's share of \|φ\| (uniform = 0.0052) | 0.018 | 0.015 |
| Top 20 features' share | 0.25 | 0.25 |

- **Theta carries the decision.** All three bands move the score by about the same
  amount, but only the theta part moves it the right way: on its own it ranks a
  participant's mind-wandering probes above their meditation probes 62% of the time, in
  both variants. Alpha's part points slightly the wrong way on held-out participants.
- **This agrees with the stage 10 audit** ([AUDIT.md](AUDIT.md)): a theta-only model scored
  best on ds001787, and the activation pattern reads less theta when the mind wanders.
- **No single electrode stands out.** Importance is spread over many correlated
  channels (the top 20 of 192 hold a quarter). Read the per-feature ranking as
  descriptive; read bands, not electrodes.

## What SHAP does and doesn't say here

- SHAP explains the model's **weights** (how the score is built). A large weight can
  exist only to cancel noise shared with a neighbouring channel. What the model *reads*
  in the brain is the activation pattern, cov(X)·w (Haufe et al. 2014), in
  `results/tables/audit_pattern.csv`. Use the two together.
- Interventional SHAP treats features as independent; these are strongly correlated
  (mean |r| 0.5–0.7 within a band), so credit between neighbouring channels is arbitrary.
- These are model explanations, not causal EEG biomarkers, and no significance test was
  run on them. Normalisation uses the whole recording, so none of this is real-time.

The Kaggle variant extracts log Welch band power from the exported 128 Hz windows
(Kaggle dataset `algorithmicbit/nerv-mind-before-the-bell`, archive SHA256
53576dcc73672a5b64dff947419d4e4d34b157cf65896aa232c8532304ac84b3) and normalises over
the exported labelled probes only, which is why it scores lower than Model A.
