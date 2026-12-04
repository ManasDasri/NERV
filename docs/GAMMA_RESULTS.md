# Stage 9 results: Med-EEG's gamma/theta claims, re-tested

Plan: [GAMMA_PLAN.md](GAMMA_PLAN.md) (frozen in #11 before unblinding).
Code: `make gamma biomarker gamma-replicate`.
Tables:
- `results/tables/gamma_tests.csv`
- `ds008836_gamma.csv`
- `expertise_gamma_summary.csv`
- `gamma_ml.csv`
- `gamma_subject_auc.csv`
- `gamma_personal.csv`

**Data:** 761 rated probes from 22 people for the mixed models; 485 MW/MED probes for
the ML layer.

## In one line

Gamma/theta does track concentration, but **the other way round**: within a person,
more gamma means *less* concentration. Med-EEG missed it because its labels were
misaligned. In a second lab (ds008836) the slope has the same sign but is not
significant, so the finding is **not replicated**.

## Primary tests (Holm across four)

| | Claim | Result | p | Holm p |
|---|---|---|---|---|
| G1 | ratio tracks concentration | **β = −0.077** per within-session SD (95% CI −0.126 to −0.029) | 0.002 | **0.008** |
| G2 | midline theta rises with mind wandering | β = −0.049 (−0.095 to −0.003), wrong sign | 0.036 | 0.106 |
| G3 | the ratio works differently in experts | ratio × novice β = −0.077 (−0.231 to 0.076) | 0.32 | 0.64 |
| G4 | A + gamma beats A (within-subject AUC) | 0.599 vs 0.597 | 0.57 | 0.64 |

- **G1** is significant, and its sign contradicts the abstract. It holds with a random
  slope per person too (β = −0.081, p = 0.004; [AUDIT.md](AUDIT.md)).
- **G2** isn't significant, and its sign is also the abstract's opposite.
- **G3**, Med-EEG's strongest result (p = 0.0003 on its labels), is gone.
- **G4:** gamma adds nothing to model A. The two-number biomarker `[ratio, pac]` alone
  scores 0.554 (CI 0.480–0.622, permutation p = 0.13), below the 64-channel model
  A's 0.597 (p = 0.023).

## Is G1 muscle?

Probably not, though it can't be ruled out completely.

| Check | ratio β | p |
|---|---|---|
| G1 as planned | −0.077 | 0.002 |
| + temporal 65–95 Hz muscle meter | −0.077 | 0.003 (muscle itself: p = 0.98) |
| + muscle ICA components removed | −0.077 | 0.002 |
| high gamma (65–95 Hz) ratio, with the muscle meter | −0.079 | 0.005 |

- Within a person, the ratio and the muscle meter correlate moderately (median
  ρ = 0.28).
- The muscle meter doesn't predict concentration, and adding it doesn't move the ratio
  effect.

## The label bug, isolated

Same EEG, same probes, same models. The only change is Med-EEG's positional labels:
the n-th response trigger counts as question n, so a zero answer shifts the rest.

| | true labels (logs) | Med-EEG's positional labels |
|---|---|---|
| G1 ratio | **−0.077, p = 0.002** | −0.019, p = 0.42 |
| time on task → concentration | −0.020, p = 0.43 | **+0.070, p = 0.003** |
| G3 ratio × group | p = 0.32 | p = 0.064, experts steeper |

Two of Med-EEG's findings follow the labels rather than the EEG:
- its concentration null;
- its "concentration rises over a session" (p = 0.0004 there).

## Exploratory (added after unblinding)

The ratio is split into its parts, both at Fz + Pz:
- **Concentration:** gamma β = −0.088 (p = 0.0004), theta β = +0.037 (p = 0.14).
- **Mind wandering:** gamma β = +0.051 (p = 0.03), theta β = −0.047 (p = 0.04).

The ratio's effect comes from gamma. Within a session, the 10 s before a lower-focus
answer carry more 30–45 Hz power.

## Personalisation

For the 13 people with enough probes:
- general model, mean AUC 0.613;
- calibrated on their own first half, 0.608 (one-sided p = 0.58).

Adding a person's own probes didn't help. That's ~10 probes against ~470 from
everyone else, so this tests light calibration only.

## Replication on ds008836

Prediction committed before the run (c9d7bbf): a negative ratio slope on depth.

**Data:**
- 537 rated prompts from 36 people;
- 69 of 73 blocks usable;
- 60/120 Hz notches;
- muscle ICA removed a median of 13 of 25 components per block.

| | β (per within-block SD, depth 1–5) | 95% CI | p |
|---|---|---|---|
| G1: ratio → depth | −0.049 | −0.131 to 0.033 | 0.24 |
| + real EMG (4 leads, 65–95 Hz) | −0.050 | −0.132 to 0.033 | 0.24 |
| gamma alone (exploratory split) | +0.011 | −0.072 to 0.094 | 0.79 |
| time on task → depth | +0.113 | 0.031 to 0.195 | 0.007 |

- **The sign is as predicted, but the result is not significant.** ds001787's effect
  (−0.077) sits inside this CI, so the two datasets don't contradict each other. This
  one just can't confirm the effect.
- **The gamma part does not carry over** (+0.011).
- **The scales differ:** depth "since the last report" (1–5) vs concentration "right
  now" (0–3).
- **Depth rises over a block.**
- **Bug fixed on the way:** one block's aux channels end on a single NaN sample, which
  the resample spread over the whole EMG trace. NaNs are now zeroed first (30 s from any
  window). That block was then recomputed; no other block was affected.

## Expertise, with gamma

Stage 4's test (leave-one-person-out, with expert labels shuffled within sex):

| features | expert AUC | p vs chance | p beyond sex | sex AUC |
|---|---|---|---|---|
| sex alone | 0.82 | | | |
| gamma | 0.50 | 0.41 | 0.70 | **0.78** (p = 0.02) |
| pre + gamma | 0.84 | 0.012 | 0.071 | 0.87 |

- Gamma carries sex, not expertise.
- Adding gamma to model A's features doesn't beat sex.
- Same verdict as stage 4.

## EEGNet, with and without gamma

Secondary test, run on a Kaggle T4 (`notebooks/eegnet_gamma.ipynb`,
[public run](https://www.kaggle.com/code/algorithmicbit/nerv-eegnet-with-gamma)). Stock
settings, leave-one-subject-out, the same 485 probes. Table: `eegnet_kaggle.csv`.

| input | within-subject AUC | 95% CI | minutes on the T4 |
|---|---|---|---|
| pre (0.1–40 Hz, 128 Hz) | 0.492 | 0.429–0.578 | 24 |
| pre_gamma (1 Hz to Nyquist, 256 Hz) | 0.467 | 0.398–0.541 | 67 |

- **Both sit at chance.** Band power with shrinkage LDA (model A, 0.597) beats the deep
  model on these windows. With 485 probes, EEGNet doesn't find the effect.
- **Keeping gamma doesn't help EEGNet either**, which matches G4.
- No permutation test was run: neither score is above 0.5.

## What this means

- **Med-EEG's abstract:**
  - The direction is wrong: higher gamma does not mean deeper meditation here.
  - Theta doesn't rise with attentional failure.
  - Personalisation didn't help.
- **The real effect:** a moment-to-moment, within-person, negative link between gamma
  and concentration. Med-EEG's label bug hid it. It holds in one dataset, and the
  second lab doesn't confirm it. Treat it as a lead, not a biomarker.
- **Expertise is still sex.**
- **EEGNet** scores at chance with or without gamma (0.49 and 0.47).
