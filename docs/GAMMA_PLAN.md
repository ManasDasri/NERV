# Analysis freeze (stage 9: the gamma/theta biomarker)

Written and committed before any gamma feature met a label. The commit that adds this
file is the timestamp. List any later change under *Deviations*.

## Why

NERV succeeds [Med-EEG](https://github.com/ManasDasri/Med-EEG). Its abstract claims:
- higher gamma goes with deeper, more focused meditation;
- theta rises when attention fails.

Its own corrected run did not support either claim:
- concentration AUC 0.53;
- in experts, a higher gamma/theta ratio went with *lower* concentration;
- the ds008836 replication fell short.

Med-EEG also had three handicaps:
- it read ratings by position from `events.tsv`, which drops every zero answer
  ([DATA.md](DATA.md));
- it low-passed at 45 Hz;
- it pooled up to 2 min before each probe.

Stage 9 re-tests Med-EEG's own definitions with NERV's correct labels and a
gamma-preserving pipeline. Its claims are then confirmed, overturned, or traced back to
the label bug.

## What was seen before the freeze

- Med-EEG's published results and code (definitions copied below).
- The grand-average spectrum of the clean pre-probe windows, with no labels
  (`results/figures/gamma_spectrum.png`, `results/tables/gamma_spectrum.csv`). It was
  used only to check that the bands below hold signal above the noise floor.
  - After ICA the spectrum declines smoothly to 127 Hz with no flat floor, and the
    80 Hz hump is gone.
  - The notches sit at 50 and 100 Hz.
  - The temporal ring is about 5× (0.7 log10) above Fz + Pz in 65–95 Hz, so muscle sits
    at the edges.
  - The bands were not changed after seeing it.
- Gamma QC:
  - 39/39 recordings usable, 800 clean pre windows;
  - muscle ICA components removed per recording: median 7 of 25, maximum 20.
- A 4-recording raw spectrum with no labels: smooth 1/f decline to 127 Hz, a small
  50 Hz line and a hump near 80 Hz.

No gamma feature was split by any rating, and no statistic was run.

The analysis code (`src/probe_eeg/biomarker.py`) is committed with this file. Before the
freeze it had run only on synthetic data (`tests/test_biomarker.py`).

## Data

- **Preprocessing:** the stage 2 pipeline with the filter opened up
  (`preprocess --gamma`).
  - 1 Hz high-pass, no low-pass (Nyquist 128 Hz), notches at 50 and 100 Hz.
  - LOF bad channels, average reference.
  - Extended-infomax ICA with blink and muscle components removed.
  - Muscle ICA counts are kept per recording.
- **Probes:**
  - EEG triggers agree with the log;
  - the recording is usable (≤12 bad channels);
  - the 10 s pre window is clean in the gamma-kept data (peak-to-peak < 150 µV above
    1 Hz, and no overlap with the previous probe's Q&A).
- **Window:** −10.05 to −0.05 s before the probe, the same window as model A.
  Med-EEG used up to 2 min. This is a deliberate difference: the short window is
  the one NERV's stage 3 found informative.

## Features (`src/probe_eeg/spectral.py`)

The first two are Med-EEG's definitions, copied.

| Name | Definition |
|---|---|
| `g.ratio` | gamma (30–45 Hz) / theta (4–8 Hz) Welch power, each averaged over Fz + Pz (Med-EEG's `minimal_ratio`) |
| `g.pac` | theta-phase / gamma-amplitude Tort MI, 18 bins, minus the mean of 200 circular-shift surrogates, 0.5 s edges trimmed, per channel, averaged over Fz + Pz (`minimal_pac`) |
| `g.high_ratio` | as `g.ratio` with high gamma 65–95 Hz (clear of 50/60/100 Hz mains in both datasets) |
| `g.midline_theta` | log10 theta power, mean of Fz, FCz, Cz |
| `g.muscle` | log10 65–95 Hz power over FT7, T7, TP7, FT8, T8, TP8 (over the jaw and temples) |
| `g.gamma.*`, `g.high.*` | log10 30–45 and 65–95 Hz power, all 64 channels |

Welch uses 2 s segments with 50% overlap, which matches Med-EEG's 2 s epochs.

**Scaling.** For the statistics, every predictor is z-scored within each recording,
using all of its clean probes. Time on task (probe onset) is z-scored the same way.
The ML layer uses stage 3's `dataset()`.

## Hypotheses: four primary tests, Holm-corrected together

Model fitting (`src/probe_eeg/biomarker.py`):
- linear mixed models in statsmodels `mixedlm`, REML, random intercept per subject;
- outcomes are the raw 0–3 ratings;
- all probes with the rating are used, not only MW/MED.

| | Claim | Model | Test |
|---|---|---|---|
| **G1** | gamma/theta tracks concentration (the abstract) | `q1 ~ ratio + pac + time` | `ratio` coefficient ≠ 0, two-sided |
| **G2** | theta rises with attentional failure (the abstract) | `q2 ~ midline_theta + time` | coefficient ≠ 0, two-sided |
| **G3** | Med-EEG's strongest result: the ratio works differently in experts | `q1 ~ ratio * group + ratio * sex + time`, random ratio slope per subject | `ratio:group` ≠ 0, two-sided |
| **G4** | two numbers vs the full scalp (Med-EEG's question) | stage 3 machinery: LDA, leave-one-subject-out, MW vs MED | within-subject AUC of `[ratio, pac]`, and of A + gamma (`pre.*`, `g.gamma.*`, `g.high.*`), one-sided Wilcoxon over subjects vs A |

How each primary test is decided:
- **G1–G3:** significance is at Holm-adjusted p < 0.05 across the four tests. Each
  result is reported with its coefficient and 95% CI.
- **G4:** the p-value is "A + gamma beats A", one-sided Wilcoxon, as in stage 3 H2.
  The `[ratio, pac]` AUC and its 1000-permutation p are reported alongside.
- **Direction:** a significant G1 coefficient in the negative direction contradicts
  the abstract. It is reported as such, not as support.

## Secondary (reported, not Holm-counted)

- **Label ablation:** G1 and G3 rerun on the same EEG with Med-EEG's positional
  labels (the n-th response trigger after a probe counts as question n). Any
  difference between the two runs is the label bug's effect.
- **Muscle controls:** these apply to any significant G1–G3 term.
  - (a) Add `g.muscle` as a covariate; the term must keep its sign and p < 0.05.
  - (b) Median within-person Spearman of `g.ratio` with `g.muscle`.
  - (c) Rerun with the per-recording muscle ICA count as a covariate.
- **High gamma:** G1 with `g.high_ratio` in place of `g.ratio`, with `g.muscle` as a
  covariate.
- **Personalisation:** the abstract says ML improves personalisation.
  - Features: A + gamma, as in G4.
  - Split: for each person with ≥ 3 MW and ≥ 3 MED probes, the probes are split by
    time.
  - General model: trained on everyone else.
  - Calibrated model: everyone else plus the person's own first half.
  - Both are scored on the person's second half by within-subject AUC.
  - Test: one-sided Wilcoxon, calibrated > general.
- **EEGNet with gamma:** stock settings and 100 epochs, as in stage 5. Input is the
  10 s pre window at 256 Hz from the gamma-kept epochs; leave-one-subject-out
  within-subject AUC. It runs on a Kaggle T4 (`notebooks/eegnet_gamma.ipynb`).
- **Replication on ds008836:**
  - Pipeline: 60/120 Hz notch; same bands and window.
  - G1: `depth ~ ratio + pac + time`. Med-EEG pre-registered a negative slope
    there.
  - Muscle control uses its 4 real EMG channels.
- **Expertise:** stage 4's within-sex permutation test with `g.*` features added.

## Deviations

- **After unblinding:** an exploratory split of the ratio into its gamma and theta
  parts, for q1 and q2. It is labelled as such in the tables and in
  [GAMMA_RESULTS.md](GAMMA_RESULTS.md).
- The primary and secondary tests ran as frozen.
- **Before the ds008836 and expertise runs** (written after the ds001787 unblinding,
  committed before either ran):
  - G1 on ds008836 predicts a **negative** ratio slope on depth. Med-EEG pre-registered
    this, and ds001787's G1 found it. It is tested two-sided at p < 0.05.
  - The EMG model must keep the sign.
  - Expertise uses separate sets: `gamma` (`g.gamma.*` + `g.high.*`) and
    `pre+gamma`, with person-level means over gamma-clean probes. The stage 4 table
    is left untouched.
