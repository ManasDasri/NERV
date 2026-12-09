# 1. Problem and background

## The problem

Mind wandering is when attention drifts from the task to unrelated thoughts. In
meditation it is the main thing the practice tries to notice. The only way to measure it
today is to **interrupt** the person and ask. That interruption is the *thought probe*.

If EEG could tell mind wandering from focused meditation, you could:
- measure it without interrupting anyone;
- give meditators live feedback (our demo meter does this as an exploratory test).

## Our two questions

1. **The reaction (the new idea).** Past work decodes the answer from the 10 s *before*
   the probe. Does the brain's *reaction* to the voice, in the second before the person
   answers, also give the answer away? (Hypotheses H1–H3 in [PLAN.md](../docs/PLAN.md).)
2. **Gamma and theta (re-testing Med-EEG).** The earlier team project, Med-EEG, claimed
   that higher gamma means deeper meditation and that theta rises when attention fails.
   Do those claims hold with correct labels? ([GAMMA_PLAN.md](../docs/GAMMA_PLAN.md))

## Why it matters, and what was there before

- **Thought probes are the standard way to study mind wandering.** EEG work from the
  dataset's own lab ([Brandmeyer & Delorme 2018](https://doi.org/10.1007/s00221-016-4811-5))
  found more frontal-midline theta during meditation than during mind wandering.
- **Probe-locked decoding seems to be new.** A search of about 45 queries (Europe PMC,
  OpenAlex, Semantic Scholar) found no study that decodes the answer from the reaction
  to the probe itself. The closest work uses separate task tones
  ([Braboszcz & Delorme 2011](https://doi.org/10.1016/j.neuroimage.2010.10.008);
  [Dong et al. 2021](https://doi.org/10.1371/journal.pone.0251490)).
- **ML papers on meditation EEG** report high accuracies, e.g.
  [Dadhich et al. 2024](https://doi.org/10.1016/j.health.2023.100286) (92.4%, 10-fold CV)
  and [NeuroState 2026](https://doi.org/10.56578/ataiml050401). When folds don't split by
  person, one person's data lands in both train and test and inflates the score. The full
  review, with every DOI checked, is in [LITERATURE.md](../docs/LITERATURE.md).

## Objectives

| ID | Objective | Where it's tested |
|---|---|---|
| O1 | Recover correct labels from the behavioural logs | `labels.py`, [DATA.md](../docs/DATA.md) |
| O2 | Decode MW vs MED from the pre window (model A) | `models.py` |
| H1 | Decode it from the reaction to the voice (model B) | `models.py` |
| H2 | Pre + reaction beats pre alone (C > A) | `models.py` |
| H3 | Weaker evoked response when the mind wanders | `explore.py` |
| G1–G4 | Med-EEG's gamma/theta claims, re-tested | `biomarker.py` |
| R1–R3 | The same results in a second lab | `replicate.py` |
| X1 | What the model relies on (Haufe patterns, SHAP) | `audit.py`, PR #17 |

## Design principles

- **Split by person.** A model that has seen a person's data learns who they are,
  not what state they're in. Every test leaves whole people out.
- **Score within each person.** Novices wander more than experts. A model could
  score well just by telling people apart. Within-person AUC only compares a person's
  probes with their own.
- **Freeze before looking.** The main tests were committed to git before they saw a
  label ([PREREG.md](../docs/PREREG.md)). Everything added later is marked exploratory.
