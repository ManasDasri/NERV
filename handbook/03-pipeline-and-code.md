# 3. Pipeline and code

Everything lives in `src/probe_eeg/`. Each stage runs as `python -m probe_eeg.<module>`
through a `make` target. Python 3.14 and the exact package versions are pinned in
`.python-version` and `uv.lock`.

```
logs + events.tsv ──labels──▶ probes.csv
BDF EEG ──preprocess──▶ epochs/*.fif ──features──▶ features.csv ──models──▶ summary.csv (A/B/C)
                    │                                       ├─explore──▶ controls.csv, h3.csv
                    │                                       ├─expertise▶ expertise_summary.csv
                    │                                       └─deep─────▶ deep.csv, eegnet_pre.npz ─▶ Kaggle
                    └─preprocess --gamma─▶ gamma_epochs ──spectral──▶ gamma_features.csv ──biomarker──▶ gamma_tests.csv
ds008836 ──replicate──▶ ds008836_summary.csv, ds008836_gamma.csv
features + gamma ──audit──▶ audit_models.csv, audit_pattern.csv, audit_slopes.csv
features ──meter──▶ results/demo/replay.json (the web demo)
```

## Stage by stage

| Make target | Module | In → out | What it does |
|---|---|---|---|
| `make labels` | `labels.py` | logs zip + `events.tsv` → `probes.csv`, `label_audit.csv` | Parses each log, aligns it to a recording by clock offset and answer agreement (see [page 2](02-data-and-labels.md)) |
| `make preprocess` | `preprocess.py` | BDF → `epochs/*-epo.fif`, `qc.csv` | Filtering, bad channels, ICA, epochs, clean flags |
| `make features` | `features.py` | epochs → `features.csv` | Band power before the probe; ERP and power change after the voice |
| `make models` | `models.py` | `features.csv` → `scores.csv`, `subject_auc.csv`, `summary.csv` | Models A/B/C, LOSO, within-person AUC, permutations, bootstrap, Wilcoxon |
| `make expertise` | `expertise.py` | features → `expertise_*.csv` | Expert vs novice per person, tested beyond sex |
| `make explore` | `explore.py`, `deep.py` | features, scores → `controls.csv`, `h3.csv`, `deep.csv` | Drowsiness and time controls, H3, Riemannian and EEGNet |
| `make replicate` | `replicate.py` | ds008836 → `ds008836_*.csv` | The same pipeline on the second lab |
| `make gamma` | `preprocess.py --gamma`, `spectral.py` | BDF → `gamma_features.csv` | Gamma-kept clean and Med-EEG's biomarkers |
| `make biomarker` | `biomarker.py` | features + gamma → `gamma_tests.csv`, `gamma_ml.csv` | Mixed models G1–G3, decoder G4, muscle controls, label-bug ablation |
| `make kaggle` | `deep.py --export`, `replicate.py --kaggle` | epochs → `.npz` + CSVs | The Kaggle cuts |
| `make audit` | `audit.py` | everything → `audit_*.csv` | Cross-lab transfer, feature variants, Haufe patterns, random slopes |
| `make explain` | `explain.py`, `explain_kaggle.py` (PRs #17, #20) | features → `results/explainability/` | Held-out SHAP for model A and the Kaggle variant, per feature and per band |
| `make analysis` | `analysis.py` (PR #21) | probes + features → `results/figures/analysis/`, `analysis_*.csv` | EDA, class separability, correlation, PCA/t-SNE |
| `make demo` | `meter.py` | features + BDF → `replay.json` | Model A as a sliding 10 s meter over whole sessions |
| `make figures` | `figures.py` | epochs, tables → `results/figures/*.png` | ERP sanity check, per-subject AUCs, gamma spectrum |
| `make test` | `tests/` | | 17 pytest checks on synthetic data |

## Preprocessing in detail (`preprocess.py`)

1. **Load:** the first 64 channels of the BDF, renamed to the BioSemi64 montage.
2. **Filter:** 0.1–40 Hz. The 0.1 Hz high-pass keeps slow ERP waves; the 40 Hz low-pass
   also removes 50 Hz mains. The gamma run uses 1 Hz high-pass, no low-pass, and notches
   at 50/100 Hz.
3. **Bad channels:** found with Local Outlier Factor on a 1 Hz high-passed copy.
4. **Reference:** average.
5. **ICA:** extended infomax, 25 components, fitted on the 1 Hz copy (drift confuses
   ICA), seed 42. Blink components are found against Fp1/Fp2 (no EOG lead); muscle
   components by their spectrum. Both are removed.
6. **Interpolate** bad channels, then re-reference to the average.
7. **Epoch** −10.05 to +1.6 s around each probe whose triggers agree with the log.
8. **Flag windows, never drop them:**
   - `pre_clean`: worst channel's peak-to-peak (above 1 Hz) < 150 µV in the pre window,
     and the pre window starts after the previous probe's Q&A ended;
   - `probe_clean`: the same amplitude rule on −0.2 to 1.6 s.
9. **Unusable recording:** more than 12 bad channels (over 20%). This benches sub-010.
10. **Caching:** each output stores a hash of `preprocess.py`. Changed code means a fresh
    clean; files are written to a temp name and renamed, so a crash never leaves half a
    file.

## Features in detail (`features.py`)

64 channels each, so 512 feature columns:

| Prefix | Feature | Window (s, from trigger) | Count |
|---|---|---|---|
| `pre.theta/alpha/beta` | log10 Welch power, 4–8 / 8–13 / 13–30 Hz | −10.05 to −0.05, 2 s segments | 192 |
| `probe.theta_change`, `probe.alpha_change` | log power after the voice − log power before the trigger | 0.59–1.60 vs −1.05 to −0.05 | 128 |
| `probe.n1/p2/p3` | mean ERP amplitude (µV), baseline = voice − 0.25 to voice − 0.05 | voice + 0.05–0.15 / 0.15–0.25 / 0.25–0.6 | 192 |

Window *means* are used instead of peaks because the voice timing jitters (about 80 ms
across people). `erp_dev_uv` (the worst channel at the worst moment of the ERP window) is
kept for the ±100 µV rule.

## Modelling in detail (`models.py`)

- `dataset()`: keeps probes where every window is clean and `erp_dev_uv < 100`,
  z-scores every feature **within each recording** over all of its clean probes
  (fence-sitters too, so no label touches the scaling), then attaches the label.
- `lda()`: `LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto", priors=[0.5, 0.5])`.
  It has nothing to tune.
- `loso()`: out-of-person decision scores via `cross_val_predict` with
  `LeaveOneGroupOut`.
- `within_auc()`: per-person AUC, pooled with pair weights (formula on
  [page 4](04-methods-and-formulas.md)).
- `null_auc()` / `shuffle_within()`: permutation null; shuffles labels inside each
  person and re-runs the whole LOSO.
- `bootstrap_ci()`: resamples **people**, 10,000 times.
- `evaluate()`: runs A, B, C and adds the one-sided Wilcoxon (C > A) over people with at
  least 3 probes of each class.

## Other modules

- **`spectral.py`:** per probe from the gamma-kept 10 s pre window: Med-EEG's
  gamma/theta ratio on Fz+Pz, theta-gamma phase-amplitude coupling (Tort MI minus
  circular-shift surrogates), high-gamma ratio (65–95 Hz), midline theta (Fz, FCz, Cz),
  a temporal muscle meter, and per-channel gamma and high-gamma power.
- **`biomarker.py`:** z-scores those within each recording, fits linear mixed models with
  a random intercept per person (G1: Q1 ~ ratio + pac + time; G2: Q2 ~ midline theta +
  time; G3: ratio × group and ratio × sex), adds muscle controls, swaps in Med-EEG's
  positional labels to isolate the bug, and Holm-corrects the four primaries.
- **`deep.py`:** Riemannian (covariances → tangent space → logistic regression; Xdawn
  for the reaction) and EEGNet (Lawhern et al. 2018, stock settings, 100 epochs, fixed
  seed, class-weighted BCE). Also writes the Kaggle export.
- **`expertise.py`:** one row per person (feature means), leave-one-person-out LDA,
  two permutation nulls: a plain shuffle, and a shuffle *within sex* to test "beyond sex".
- **`explore.py`:** conditional logistic regression (one intercept per person) of the
  label on model A's score + drowsiness + position; H3 Spearman correlations.
- **`replicate.py`:** reads ds008836's EEGLAB files block by block, adds back the FCz
  reference, measures the voice delay from that lab's N1, and reuses `clean()`,
  `epoch()`, `features()`, `dataset()` and `evaluate()` unchanged.
- **`audit.py`:** model A trained on one lab and scored on the other; feature variants;
  Haufe activation patterns; G1/G2 with random slopes.
- **`meter.py`:** slides model A's 10 s window over a whole session every 2 s and
  writes the replay for the [demo page](https://aeivrix.github.io/NERV/).

## Kaggle notebooks

| Notebook | What it runs | Result |
|---|---|---|
| [NERV starter](https://www.kaggle.com/code/algorithmicbit/nerv-starter-look-load-baseline) | Loads the export, plots the spectrum per class, fits band power + LDA, LOSO | within AUC ≈ 0.56 |
| [EEGNet with gamma](https://www.kaggle.com/code/algorithmicbit/nerv-eegnet-with-gamma) (source: `notebooks/eegnet_gamma.ipynb`) | Installs this repo, runs `deep.eegnet_scores` on `pre` (128 Hz) and `pre_gamma` (256 Hz) on a T4 | 0.49 and 0.47 ([eegnet_kaggle.csv](../results/tables/eegnet_kaggle.csv)) |

The starter scores 0.56 and the full pipeline 0.60 on the same 485 windows. The
difference is the scaling: the pipeline z-scores over every clean probe of a recording,
fence-sitters included, and those aren't in the export.

## Tests

`make test` runs 17 checks on synthetic data. Examples:
- logs keep zeros, and alignment uses answers, not just timing (`test_labels`);
- noisy or crowded windows are flagged, not dropped (`test_preprocess`);
- within-person AUC only compares people to themselves, and the models find a planted
  reaction while ignoring who wanders more (`test_models`);
- PAC finds coupling and ignores its absence (`test_spectral`);
- G1 finds a planted effect, and positional labels slide after a zero (`test_biomarker`);
- a "sex-only brain" fools the naive expertise test but not the within-sex one
  (`test_expertise`).

All 17 passed on 2026-12-09 on `master`; PRs #20 and #21 add three more (20 in total).
