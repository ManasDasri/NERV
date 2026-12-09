# 5. Results and inferences

All numbers come from `results/tables/`. "Frozen" means the test was committed before it
saw a label; "exploratory" means it came later.

## 5.1 Main models, ds001787 (frozen) — [summary.csv](../results/tables/summary.csv)

490 probes, 22 people.

| Model | Features | Within-person AUC | 95% CI | p (1,000 perms) | Balanced acc. |
|---|---|---|---|---|---|
| A: 10 s before | 192 | **0.597** | 0.516–0.661 | **0.021** | 0.560 |
| B: reaction | 320 | 0.487 | 0.412–0.566 | 0.648 | 0.499 |
| C: both | 512 | 0.525 | 0.452–0.604 | 0.311 | 0.506 |

- **H1 (reaction predicts the state): rejected.** B is at chance.
- **H2 (C beats A): rejected,** Wilcoxon p = 0.96. Adding 320 useless features hurts.
- **A is significant but weak.** An AUC of 0.6 means that for 60% of same-person pairs,
  the MW probe outscores the MED probe.

## 5.2 Is A real? (exploratory) — [controls.csv](../results/tables/controls.csv), [h3.csv](../results/tables/h3.csv)

| Check | Result | Inference |
|---|---|---|
| Artifact size alone | AUC 0.50 / 0.49 | A doesn't read muscle or movement |
| A vs drowsiness (Q3), within person | median ρ = 0.05 | A isn't a drowsiness meter |
| A + Q3 + position in session | A: OR 1.29 per SD, p = 0.055 | Part of A is time on task |
| A within experts / novices | 0.63 / 0.57 | Works in both groups |
| H3: ERP vs Q2 | median ρ 0.00–0.04, all p > 0.38 | The reaction doesn't scale with wandering either |

## 5.3 Heavier models (exploratory) — [deep.csv](../results/tables/deep.csv), [eegnet_kaggle.csv](../results/tables/eegnet_kaggle.csv)

| Model | Window | AUC |
|---|---|---|
| Riemannian tangent space | before / reaction | 0.527 / 0.500 |
| EEGNet, CPU | reaction | 0.541 |
| EEGNet, Kaggle T4 | before, 0.1–40 Hz | 0.492 |
| EEGNet, Kaggle T4 | before, gamma kept | 0.467 |

**Inference:** with 485 windows from 22 people, a CNN has far more parameters than the
data can support. Band power + shrinkage LDA wins.

## 5.4 Gamma and theta (frozen, stage 9) — [gamma_tests.csv](../results/tables/gamma_tests.csv)

| Test | β per SD | p | Holm p |
|---|---|---|---|
| G1: gamma/theta ratio → Q1 (concentration) | **−0.077** | 0.002 | **0.008** |
| G1 with a random slope (audit) | −0.081 | 0.004 | |
| G1 + temporal muscle meter | −0.077 | 0.003 | |
| G1 with Med-EEG's positional labels | −0.018 | 0.42 | |
| G2: midline theta → Q2 (wandering) | −0.049 | 0.035 | 0.106 |
| G3: ratio × expert | | 0.32 | 0.64 |
| G4: A + gamma vs A, decoder | 0.599 vs 0.597 | 0.57 | 0.64 |
| ds008836: ratio → depth | −0.049 | 0.24 | |

- **More gamma goes with lower concentration,** the opposite of Med-EEG's claim.
  Muscle controls don't move it.
- **The label bug hid it.** With positional labels the effect vanishes, and a fake time
  trend appears (time β = +0.070, p = 0.002).
- **The second lab shows the same sign, but not significantly.** Treat it as a lead.
- **Theta doesn't rise with wandering** (G2 is negative and fails Holm), the expert
  difference is gone, and gamma adds nothing to the decoder.

## 5.5 Replication on ds008836 — [ds008836_summary.csv](../results/tables/ds008836_summary.csv), [audit_models.csv](../results/tables/audit_models.csv)

| | AUC | p |
|---|---|---|
| A, trained and tested in ds008836 | 0.536 | 0.26 |
| B | 0.486 | 0.61 |
| A trained on ds001787, scored on ds008836 (exploratory) | **0.578** | **0.031** |
| The reverse | 0.503 | 0.48 |

**Inference:** the reaction null replicates. The pre-probe signal transfers one way,
from the dataset with sharp labels to the one with fuzzy labels.

## 5.6 What model A reads — [audit_pattern.csv](../results/tables/audit_pattern.csv)

Haufe patterns (positive = more power when the mind wanders):

| Band | Mean pattern | Channels with that sign |
|---|---|---|
| theta | −0.100 | 89% negative |
| alpha | +0.055 | 80% positive |
| beta | +0.132 | 92% positive |

**Mind wandering = less theta and more beta, across the scalp.** The theta part agrees
with Brandmeyer & Delorme's frontal-midline theta finding.

SHAP (exploratory, [EXPLAINABILITY.md](../docs/EXPLAINABILITY.md)) points the same way.
All three bands move the score by about the same amount (a third of |φ| each), but only
theta's part separates the states. Within each person, theta's part on its own gives
AUC **0.62**, against 0.54 for beta and 0.46 for alpha. The same holds in the Kaggle
variant (0.62 / 0.53 / 0.41). Importance is spread over many correlated channels (the
top 20 of 192 hold a quarter), so read bands, not electrodes.

## 5.6b Separability, correlation, dimensionality ([ANALYSIS.md](../docs/ANALYSIS.md), exploratory)

| Measure | Value | Inference |
|---|---|---|
| Silhouette by class | 0.002 | Classes overlap almost completely |
| Best single-feature Fisher ratio | 0.040 (theta, C1) | No single feature separates them |
| Cohen's d of the held-out score | 0.17 | Many weak features add up to a small shift |
| Mean \|r\| within a band | 0.52–0.68 | Strongly correlated: the case for shrinkage |
| PCs for 80% / 90% variance | 19 / 43 | About 20 independent directions in 192 features |
| PCA (in fold) + LDA | 0.53–0.60 over k = 2…80 | No k reliably beats shrinkage on all 192 |
| Silhouette by person, raw → z within recording | 0.22 → −0.15 | Z-scoring removes "who you are" |

## 5.7 Expertise is sex — [expertise_summary.csv](../results/tables/expertise_summary.csv)

| Target | Features | AUC | p vs chance | p beyond sex |
|---|---|---|---|---|
| expert | sex only | 0.82 | | |
| expert | pre-window EEG | 0.69 | 0.089 | 0.36 |
| male | pre-window EEG | **0.92** | **0.003** | |

**Inference:** EEG decodes sex better than expertise. Expertise isn't significant once
sex is held fixed.

## 5.8 Limits, in one list

- 22 people. A small reaction effect (AUC up to about 0.57) can't be ruled out.
- Labels are self-reports.
- Scaling uses the whole recording, so the meter isn't truly real-time.
- The pre-registration is a git timestamp, not OSF. One condition-split ERP was seen
  before the freeze, and that is disclosed.
- ds008836's rating covers about 3 minutes, which blurs the match to a 10 s window.
