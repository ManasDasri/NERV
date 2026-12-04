# Stage 10 (exploratory): audit of the models

Everything here was run after every frozen result was in. Nothing in it changes a frozen
result; it asks how far those results reach and what the next frozen test should be.

Code: `make audit` (`src/probe_eeg/audit.py`, about 3 min).
Tables:
- `results/tables/audit_models.csv`
- `audit_pattern.csv`
- `audit_slopes.csv`

**Probe set:** model A only needs the 10 s before the probe, so here a probe counts if
that window is clean. A noisy reaction no longer drops it. That gives 541 labelled
probes in ds001787 (490 in stage 3) and 379 prompts in ds008836.

## Model A works in the other lab, one way round

Model A was trained once on ds001787, with its frozen features (theta, alpha and beta at
61 shared channels), then scored on ds008836 without any retraining. The permutation
shuffles each person's labels against those fixed scores (1,000 times).

| train → test | within-person AUC | 95% CI | p |
|---|---|---|---|
| ds001787 → ds008836 | **0.578** | 0.495–0.663 | **0.031** |
| ds008836 → ds001787 | 0.503 | 0.434–0.570 | 0.49 |
| ds008836 on its own (stage 6) | 0.54 | | 0.26 |

- **The pre-probe signal transfers to a second lab.** It scores better there than
  ds008836's own model does.
- **The transfer works one way only.** One possible reason is the labels: ds001787
  contrasts two clear answers, while ds008836 rates depth since the last report. This
  wasn't tested.
- This test was chosen after the stage 6 result was known, so it's exploratory. Its
  features and model are the frozen ones; nothing was tuned for it.

## What model A reads

Activation patterns (Haufe et al. 2014, covariance × weights) from model A fitted on all of
ds001787. Positive means more power when the mind wanders.

| band | mean pattern | channels with the same sign |
|---|---|---|
| theta | −0.100 | 89% negative |
| alpha | +0.055 | 80% positive |
| beta | +0.132 | 92% positive |

- **Mind wandering means less theta and more beta**, over most of the scalp.
- **Theta agrees with the dataset's own paper:**
  [Brandmeyer & Delorme](https://doi.org/10.1007/s00221-016-4811-5) found more frontal
  midline theta on task than during mind wandering.
- **Alpha leans the other way:** they found more alpha on task, while model A reads a weak
  rise with mind wandering.

## Feature variants tried

Leave one person out, within each lab. These are all the variants tried, so the best
row is selected on the same data it's scored on.

| features | ds001787 | ds008836 |
|---|---|---|
| A: theta, alpha, beta (frozen) | 0.582 | 0.542 |
| A + delta (1–4 Hz) | 0.610 | 0.566 |
| A + delta + low gamma (30–40 Hz) | 0.631 | 0.541 |
| theta only | 0.639 | 0.512 |

- **Theta only is best in ds001787 and worst in ds008836.** It's an overfit to one lab,
  not an improvement.
- **Adding delta is the only change that helps in both labs** and in the transfer
  (0.578 → 0.591, p = 0.014). Each gain is smaller than its confidence interval, though.
  It's a candidate for the next frozen test, not a new model A.
- **Also tried, on ds001787 only, in scratch runs that aren't in the code:**
  - relative power;
  - a 1/f slope;
  - region averages;
  - the last 4 s only;
  - logistic regression in place of shrinkage LDA.

  None was clearly better, so none was kept.

## G1 with a random slope

G1 was frozen with a random intercept per person. A within-person effect can look
stronger than it is when people differ in their slopes (Barr et al. 2013), so both
primary mixed models were refitted with a random slope.

| | β | 95% CI | p |
|---|---|---|---|
| G1 ratio, random intercept (frozen) | −0.077 | −0.126 to −0.029 | 0.002 |
| G1 ratio, random slope | **−0.081** | −0.135 to −0.026 | **0.004** |
| G2 midline theta, random slope | −0.055 | −0.105 to −0.004 | 0.033 |

G1 holds. Even with the four-test Holm factor, 0.004 stays under 0.05.

## Checked and fine

- **Folds:** every split leaves whole people out, so no one is both trained and tested on.
- **Scaling:** features are z-scored within each recording, over clean probes, without
  labels.
- **Permutations:** labels are shuffled within each person, and the model is refitted
  every time.
- **Confidence intervals:** the bootstrap resamples people, not probes.
- **Priors:** equal priors and automatic shrinkage leave no tuning knob.

## Limits and what's left

- **Scaling uses the whole recording,** including probes later than the one being scored.
  A live meter would need running statistics instead.
- **EEGNet wasn't retuned.** It scored at chance with stock settings. Cropped training (2 s
  slices of each window) is the standard next step, at another 1–2 GPU hours. With band
  power ahead, it's left out.
