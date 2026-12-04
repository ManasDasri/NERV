# Stage 9 results: Med-EEG's gamma/theta claims, re-tested

Plan: [GAMMA_PLAN.md](GAMMA_PLAN.md) (frozen in #11 before unblinding).
Code: `make gamma biomarker`.
Tables:
- `results/tables/gamma_tests.csv`
- `gamma_ml.csv`
- `gamma_subject_auc.csv`
- `gamma_personal.csv`

**Data:** 761 rated probes from 22 people for the mixed models; 485 MW/MED probes for
the ML layer.

## In one line

Gamma/theta does track concentration, but **the other way round**: within a person,
more gamma means *less* concentration. Med-EEG missed it because its labels were
misaligned.

## Primary tests (Holm across four)

| | Claim | Result | p | Holm p |
|---|---|---|---|---|
| G1 | ratio tracks concentration | **β = −0.077** per within-session SD (95% CI −0.126 to −0.029) | 0.002 | **0.008** |
| G2 | midline theta rises with mind wandering | β = −0.049 (−0.095 to −0.003), wrong sign | 0.036 | 0.106 |
| G3 | the ratio works differently in experts | ratio × novice β = −0.077 (−0.231 to 0.076) | 0.32 | 0.64 |
| G4 | A + gamma beats A (within-subject AUC) | 0.599 vs 0.597 | 0.57 | 0.64 |

- **G1** is significant, and its sign contradicts the abstract.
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

## What this means

- **Med-EEG's abstract:**
  - The direction is wrong: higher gamma does not mean deeper meditation here.
  - Theta doesn't rise with attentional failure.
  - Personalisation didn't help.
- **The real effect:** a moment-to-moment, within-person, negative link between gamma
  and concentration. Med-EEG's label bug hid it.
- **Next:**
  - EEGNet on the T4;
  - the ds008836 replication, where Med-EEG pre-registered a negative slope;
  - the gamma expertise retest.
