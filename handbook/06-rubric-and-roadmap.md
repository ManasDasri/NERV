# 6. Rubric map and roadmap

Checked on 2026-12-09 against `master` (ff308db) and the open SHAP PR #17.

## 6.1 Marks table (CO)

| Component | CO | Marks | What we show |
|---|---|---|---|
| Viva: data modelling | CO1 | 2 | The label bug and fix, the label rule, the probe funnel ([page 2](02-data-and-labels.md)) |
| Viva: model analysis | CO3 | 8 | Why LDA + shrinkage, why LOSO, why within-person AUC, what A reads ([pages 4](04-methods-and-formulas.md), [5](05-results.md)) |
| Project: data modelling | CO1 | 4 | `labels.py`, `preprocess.py`, `features.py` + DATA.md |
| Project: code implementation | CO2 | 6 | 13 modules, one `make` target per stage, 17 tests, pinned environment |
| Project: results analysis | CO4 | 6 | `results/tables/*.csv`, REPORT.md, GAMMA_RESULTS.md |
| Project: inferences | CO4 | 4 | The "Inference" lines on page 5, the limits list |

## 6.2 The six presentation components

| # | Component | Status today | What's there | Gap |
|---|---|---|---|---|
| 1 | Problem, background, motivation | **Present** | README, REPORT, PLAN "Why it's new", [page 1](01-problem.md) | None |
| 2 | Literature review, objectives | **Partial** | Objectives and hypotheses in PLAN/PREREG; about 6 papers cited across docs | No standalone review table |
| 3 | Data exploration, preprocessing | **Present, light on EDA plots** | DATA.md, DATA_NOTE.md, label counts, ERP QC, gamma spectrum | No rating histograms or probe-funnel figure |
| 4 | Training, evaluation, class separability | **Partial** | LDA, LOSO, within AUC, permutations, bootstrap | No explicit separability analysis |
| 5 | Dimensionality reduction, correlation, plots | **Weak** | Spearman tests only | No PCA, no correlation heatmap |
| 6 | Explainability (LIME / SHAP) | **Partial (PR #17 open)** | Closed-form linear SHAP, Haufe patterns in `audit.py` | PR needs fixes (6.4); doesn't call the `shap` package |

The earlier gap list marked #6 as missing. PR #17 (opened 2026-12-09) now covers it in
part.

## 6.3 Plan, one item per gap

Everything below is **exploratory** and must be labelled that way. None of it changes a
frozen result. The numbers marked *measured* come from a scratch run on
`data/processed/features.csv` (model A, 490 probes) on 2026-12-09.

### Gap 2: literature review (`docs/LITERATURE.md`, no code)

One table: paper, dataset, method, split, result, how NERV differs. Group the papers:

1. **Mind wandering and probes:** Brandmeyer & Delorme 2018; Braboszcz & Delorme 2011.
2. **EEG decoding of attention or mind wandering:** Dong et al. 2021, plus 2–3 more from
   the search.
3. **ds001787 ML papers:** Islam & Tabassum 2024; NeuroState 2026. Their epoch-level
   splits are the point to make: they leak a person into both train and test.
4. **Methods we rely on:** Ledoit & Wolf 2004 (shrinkage); Lawhern et al. 2018
   (EEGNet); Haufe et al. 2014 (patterns); Tort et al. 2010 (PAC); Barr et al. 2013
   (random slopes); Lundberg & Lee 2017 (SHAP); Ribeiro et al. 2016 (LIME).

Then restate the objectives (table on [page 1](01-problem.md)) as "gap → objective".
Every citation needs a DOI that someone has opened.

### Gap 3: EDA figures (`src/probe_eeg/eda.py`, about 60 lines)

- Q1/Q2/Q3 histograms, split expert vs novice.
- The probe funnel as a bar chart (938 → 933 → 743 labelled → 490).
- MW share per person (shows the 4 one-class people and why within-person AUC is needed).
- The grand-average spectrum per class (the Kaggle starter already does this; reuse it).

### Gap 4: class separability (add to `eda.py` or a new `separability.py`)

| Measure | Measured | What to say |
|---|---|---|
| Silhouette by class, 192 features | 0.002 | The classes overlap almost completely in feature space |
| Best single-feature Fisher ratio | 0.040 (theta at C1); median 0.003 | No single feature separates them |
| Cohen's d of the held-out LDA score | 0.18 | Combining 192 weak features gives a small but real shift |
| Within-person AUC | 0.597 | The same shift, measured within each person |

Figures: a held-out LDA score histogram by class, and a Fisher-ratio scalp map per band
(`mne.viz.plot_topomap`). **The story for the prof:** this is a hard, low-separability
problem. That's why we use shrinkage, why we score within each person, and why the
permutation test matters more than raw accuracy.

### Gap 5: dimensionality and correlation (same script)

| Analysis | Measured | What to say |
|---|---|---|
| Mean \|r\| between features | 0.38 overall; within band: theta 0.52, alpha 0.68, beta 0.60 | Neighbouring electrodes see the same signal |
| PCA components for 80 / 90 / 95% variance | 19 / 43 / 72 of 192 (PC1 = 40%) | The 192 features have about 20 independent directions |
| PCA (fit inside each fold) + LDA, within AUC | k = 5: 0.537, 10: 0.531, 20: 0.604, 43: 0.547 | No *k* reliably beats shrinkage on all 192. Picking k = 20 afterwards would be tuning on the test set |
| Silhouette by **subject**, before vs after per-recording z-scoring | 0.22 → −0.15 | The raw features cluster by person; z-scoring removes that |

Figures: the 192 × 192 correlation heatmap ordered by band, the PCA scree plot, and a
2-D PCA or t-SNE of the features coloured by subject, before and after z-scoring. That
last pair is the clearest way to explain why we z-score within each recording. t-SNE is
only a picture; never report a number from it.

### Gap 6: explainability (finish PR #17)

1. Apply the review fixes in 6.4.
2. Add `shap.LinearExplainer` as a cross-check. It gives the same values as the closed
   form (max difference 0.0 on a test). This meets "package implementation" without
   changing any result. `shap` installs on Python 3.12 (checked), so it can run in the
   Kaggle notebook; whether it installs on 3.14 is unchecked.
3. Report SHAP **per band** (sum of φ over the 64 channels of a band), next to the Haufe
   patterns. Weights and patterns answer different questions, and the slide should say
   so.
4. Optional: LIME on 2–3 probes, to compare a local surrogate with the exact SHAP
   values. Mainly useful to show *why* exact SHAP is preferred for a linear model.

### Small fixes found in the audit

- Pin `REF` in `notebooks/eegnet_gamma.ipynb` to a commit SHA. `master` will change
  once PR #17 edits `models.py`.
- Add a GitHub Actions job that runs `make test`. Today only the Pages deploy runs.
- `docs/DATA.md` still says "the EEG signals themselves have not been inspected yet",
  which is out of date.

## 6.4 Review of PR #17 (SHAP)

Reproduced on the SSD: `explain_kaggle` on the Kaggle files gives within AUC 0.5611 and
the same top 5 (values match to 5 decimals). `explain` on the frozen model A also runs.

**Correct:**
- The closed form is right for a linear model, and the background is each fold's
  training mean, so explanations are truly held-out.
- The test checks additivity and that a held-out person's labels can't change their own
  explanations.
- The doc is careful: exploratory, not causal, correlated features.

**Fix before merging:**
1. **`mean_shap` is always about 0** (max |value| 1.5 × 10⁻¹⁶ on Kaggle, 0.026 on model A).
   Each person's features are z-scored to mean 0, so their mean φ is 0 by construction.
   Drop the column, or replace it with the mean signed φ among MW probes minus among MED
   probes.
2. **The per-electrode ranking is close to flat.** The top feature holds 1.5–1.8% of the
   total |SHAP| (uniform would be 0.52%), and each band holds about a third. Listing
   "alpha TP8, theta P1, …" in the doc reads as if specific electrodes matter. Report
   bands instead, and say the per-electrode ranking isn't stable.
3. **SHAP on a linear model explains weights, not brain sources** (Haufe et al. 2014).
   Link to the Haufe patterns in `audit_pattern.csv` and explain the difference.
4. **Results only cover the Kaggle variant (AUC 0.56).** Commit `shap_global.csv` and
   the plots for the frozen model A (AUC 0.60); that's the model the talk is about.
5. **The `models.py` import move is unrelated** and touches a frozen file. There's no circular import, and the PR
   gives no reason. Revert it, or explain it in the PR.
6. The README section sits after "License"; move it under "Docs". The PR body is one
   line; say what was run and on which data.
