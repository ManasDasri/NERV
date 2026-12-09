# 4. Methods and formulas

Notation: probe *i*, person *s*, channel *c*, feature *j*. **x** is a feature vector,
*y* ∈ {0, 1} the label (1 = mind wandering).

## 4.1 Labels

Trigger encoding in `events.tsv`: key *k* → value 2^k, so key 0 → 1, which never
appears. A probe's EEG answers agree with its log when

  responses_EEG = [ 2^{q} for q in (Q1, Q2, Q3) if q ≠ 0 ]

Binary label:

  y = 1 if Q2 ≥ 2;  y = 0 if Q1 ≥ 2 and Q2 ≤ 1;  otherwise excluded.

ds008836: y = 1 if depth ∈ {1, 2}; y = 0 if depth ∈ {4, 5}.

## 4.2 Artifact rules

Peak-to-peak on the 1 Hz high-passed epoch, worst channel:

  p2p_i = max_c ( max_t x_ic(t) − min_t x_ic(t) )   clean if p2p_i < 150 µV

ERP drift rule: max over channels and ERP samples of |ERP_ic(t)| < 100 µV.

## 4.3 Band power (Welch)

The window is cut into segments of length *L* (512 samples = 2 s at 256 Hz for the pre
window), each multiplied by a Hann window *w* and Fourier-transformed. The power spectral
density is the average periodogram over the *K* segments (50% overlap):

  P(f) = (1/K) Σ_k |Σ_n w(n) x_k(n) e^{−2πifn/f_s}|² / (f_s Σ_n w(n)²)

Band power is the mean over the band's bins, then log10:

  BP_band,c = log10( mean_{f ∈ [lo, hi)} P_c(f) )

| Band | Hz |
|---|---|
| theta | 4–8 |
| alpha | 8–13 |
| beta | 13–30 |
| gamma (Med-EEG) | 30–45 |
| high gamma | 65–95 |

Logs make power roughly normal, and turn ratios into differences.

## 4.4 Reaction features

Power change after the voice (voice arrives at *d* = 0.59 s):

  Δ_band,c = BP_band,c[d, d + 1.01] − BP_band,c[−1.05, −0.05]

ERP: subtract the baseline mean (voice − 0.25 to voice − 0.05 s), then average:

  N1_c = mean_{t ∈ d + [0.05, 0.15)} ( x_c(t) − baseline_c )   (likewise P2: 0.15–0.25, P3: 0.25–0.6)

## 4.5 Within-recording z-scoring

For recording *r* (one person, one session), over all its clean probes:

  z_ij = ( x_ij − μ_rj ) / σ_rj

This removes each person's baseline, so the model sees how a probe differs from that
person's usual state. It uses no labels. Without it, the features cluster by
person (silhouette by subject 0.22). After it, they don't (−0.15).

## 4.6 Shrinkage LDA

LDA assumes both classes are Gaussian with a shared covariance Σ. The discriminant
direction and the score are

  w = Σ̂⁻¹ (μ₁ − μ₀)
  score(x) = wᵀx + b,  b = −½ wᵀ(μ₁ + μ₀) + log(π₁/π₀)

With equal priors (π₀ = π₁ = ½) the log term is 0. A score > 0 leans towards mind
wandering. The score is the log posterior odds under the model's assumptions.

With 192 features and ~470 training probes, the sample covariance *S* is poorly
estimated (the features are strongly correlated, see 4.13). Ledoit–Wolf shrinkage pulls
it towards a scaled identity:

  Σ̂ = (1 − λ) S + λ (tr(S)/p) I

λ ∈ [0, 1] is chosen analytically to minimise the expected error. So there's nothing to
tune, and nothing can be tuned on the test set.

## 4.7 Leave-one-subject-out (LOSO)

For each person *s*: fit on everyone else, score *s*'s probes. 22 folds for ds001787.
Every score is out-of-person.

## 4.8 Within-person AUC (primary metric)

Per person, AUC is the probability that a random MW probe outscores a random MED probe
(Mann–Whitney):

  AUC_s = (1 / (n₁ₛ n₀ₛ)) Σ_{i: y=1} Σ_{k: y=0} [ 1(score_i > score_k) + ½ · 1(score_i = score_k) ]

Pooled with pair weights, so each same-person pair counts once:

  AUC_within = Σ_s n₁ₛ n₀ₛ AUC_s / Σ_s n₁ₛ n₀ₛ

People with only one class are skipped. Cross-person pairs are never compared, so a
model can't win by learning that novices wander more. 0.5 is chance.

Also reported: pooled AUC, and balanced accuracy at threshold 0:
BA = ½ (TPR + TNR).

## 4.9 Permutation test

Shuffle the labels inside each person, re-run the whole LOSO, and record the AUC. Do
this *N* = 1,000 times:

  p = ( 1 + #{ AUC_null ≥ AUC_obs } ) / ( 1 + N )

The +1 counts the observed result as one of the possible orderings, so p is never 0.
Shuffling within each person keeps every person's class balance.

## 4.10 Bootstrap confidence interval

Resample people with replacement (10,000 times), recompute the pair-weighted mean of
their per-person AUCs, and take the 2.5th and 97.5th percentiles. Resampling people,
not probes, respects that probes from one person aren't independent.

## 4.11 Paired comparison (H2)

Per person with at least 3 probes of each class: d_s = AUC_C,s − AUC_A,s. One-sided
Wilcoxon signed-rank test of median d > 0.

## 4.12 Mixed models (gamma study)

G1, with a random intercept *u_s* per person:

  Q1_si = β₀ + β₁ ratio_si + β₂ pac_si + β₃ time_si + u_s + ε_si,
  u_s ~ N(0, τ²),  ε ~ N(0, σ²)

The predictors are z-scored within each recording, so β is "change in Q1 per SD of
within-person variation". Fitted by REML (statsmodels `mixedlm`). The audit refits with
a random slope (u₁ₛ · ratio_si), following Barr et al. 2013.

- **G1 ratio:** gamma/theta = P_γ(30–45) / P_θ(4–8), averaged over Fz and Pz.
- **PAC, Tort modulation index:** bin theta phase into *N* = 18 bins, take the mean gamma
  amplitude per bin, normalise to a distribution *P*:

  MI = ( log N − H(P) ) / log N,  H(P) = −Σ_k P_k log P_k

  We report MI minus the mean MI of 200 circular-shift surrogates, so it is about 0 when
  nothing couples.
- **Holm correction** over the four primaries (G1–G4): sort the p-values
  p₍₁₎ ≤ … ≤ p₍₄₎, then p_adj₍ₖ₎ = max_{m ≤ k} min(1, (4 − m + 1) p₍ₘ₎).

## 4.13 Other statistics used

- **Conditional logistic regression** (drowsiness control): logistic regression with a
  separate intercept per person that is conditioned away, never estimated. Odds ratios
  are per SD.
- **Spearman ρ** (H3, muscle check): Pearson correlation of ranks. Per-person ρ values
  are Fisher-transformed (arctanh) and tested against 0 with Wilcoxon.
- **Haufe activation pattern** (what the model reads): a = Cov(X) w. A weight w_j can be
  large just to cancel noise. The pattern shows how each feature actually co-varies
  with the score (Haufe et al. 2014).

## 4.14 EEGNet

Lawhern et al. 2018, stock settings:

1. Temporal conv, F1 = 8 filters, kernel f_s/2 (a learned band-pass), batch norm.
2. Depthwise spatial conv over all 64 channels, D = 2 per filter (learned spatial
   filters), batch norm, ELU, average pool ÷4, dropout 0.5.
3. Separable conv (depthwise 1×16, then pointwise to F2 = 16), batch norm, ELU, pool
   ÷8, dropout 0.5.
4. Linear → one logit.

Loss: BCE with logits, positive class weighted by n₀/n₁. Adam, lr 10⁻³, batch 32, 100
epochs, seed 42, LOSO. Nothing tuned.

## 4.15 Explainability: SHAP (`explain.py`, PRs #17 and #20)

For a linear model f(x) = wᵀx + b with independent ("interventional") features and
background mean E[x] (the training fold's mean), the Shapley value of feature *j* has
an exact closed form:

  φ_j(x) = w_j ( x_j − E[x_j] )

These values are additive: f(E[x]) + Σ_j φ_j(x) = f(x). Each probe's score splits
exactly into per-feature pushes. φ_j > 0 pushes towards mind wandering. Global
importance is the mean |φ_j|, averaged first within each person and then across people.
The values come from `shap.LinearExplainer`, and every fold checks them against this
closed form.

Two summaries are added for interpretation:
- **mw_minus_med_j:** per person, mean φ_j on MW probes minus mean φ_j on MED probes,
  averaged over people. (A plain mean φ_j is 0 by construction, because the features are
  z-scored within each recording.)
- **Band SHAP:** φ_band = Σ_{j ∈ band} φ_j. Its within-person AUC shows how well that band's
  part of the score separates the states on its own.

## 4.16 Class separability and dimensionality (`analysis.py`, PR #21)

- **Fisher ratio** per feature: F_j = (μ₁ⱼ − μ₀ⱼ)² / (σ²₁ⱼ + σ²₀ⱼ)
- **Silhouette:** s_i = (b_i − a_i) / max(a_i, b_i), where a_i is the mean distance to
  the probe's own class and b_i the mean distance to the other class. It ranges from −1 to 1.
- **Cohen's d** of the held-out score: (m₁ − m₀) / √((s₁² + s₀²)/2)
- **PCA:** eigendecomposition of the covariance; explained variance ratio λ_k / Σλ.
