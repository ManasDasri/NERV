# 6. Rubric map and roadmap

Checked on 2026-12-09 against `master` (ff308db) and PRs #17, #20 and #21.

## 6.1 Marks table (CO)

| Component | CO | Marks | What we show |
|---|---|---|---|
| Viva: data modelling | CO1 | 2 | The label bug and fix, the label rule, the probe funnel ([page 2](02-data-and-labels.md)) |
| Viva: model analysis | CO3 | 8 | Why shrinkage LDA, why LOSO, why within-person AUC, what A reads ([pages 4](04-methods-and-formulas.md), [5](05-results.md)) |
| Project: data modelling | CO1 | 4 | `labels.py`, `preprocess.py`, `features.py`, DATA.md, ANALYSIS.md (EDA) |
| Project: code implementation | CO2 | 6 | 16 modules, one `make` target per stage, 20 tests, pinned environment |
| Project: results analysis | CO4 | 6 | `results/tables/*.csv`, REPORT.md, GAMMA_RESULTS.md, ANALYSIS.md, EXPLAINABILITY.md |
| Project: inferences | CO4 | 4 | The "Inference" lines on page 5, the limits list |

## 6.2 The six presentation components

| # | Component | Before | Now | Where |
|---|---|---|---|---|
| 1 | Problem, background, motivation | Present | Present | README, REPORT, PLAN, [page 1](01-problem.md) |
| 2 | Literature review, objectives | Partial | **Covered (#21)** | [LITERATURE.md](../docs/LITERATURE.md): 16 references, each DOI checked on Crossref, gap → objective table |
| 3 | Data exploration, preprocessing | Present, few plots | **Covered (#21)** | DATA.md, DATA_NOTE.md; rating histograms, MW share per person, probe funnel in [ANALYSIS.md](../docs/ANALYSIS.md) |
| 4 | Training, evaluation, class separability | Partial | **Covered (#21)** | LOSO, within AUC, permutations; silhouette, Fisher maps, held-out score by class |
| 5 | Dimensionality reduction, correlation, plots | Weak | **Covered (#21)** | Correlation heatmap, PCA scree, PCA-in-fold + LDA, PCA/t-SNE before and after z-scoring |
| 6 | Explainability (LIME / SHAP) | Missing | **Covered (#17 + #20)** | `shap.LinearExplainer`, held out, per band; [EXPLAINABILITY.md](../docs/EXPLAINABILITY.md) |

Merge order: #20 into #17's branch, then #17, #21 and this handbook (#19) into master.

## 6.3 The story for each new piece (for the slides)

1. **Literature:** past ML work on meditation EEG reports 90%+ accuracy, often without
   saying whether folds split by person. We leave whole people out and score within each
   person, so our 0.60 is a harder and more honest number.
2. **EDA:** the share of mind-wandering answers ranges from 0 to 1 between people. That's
   why a pooled metric would mislead, and why we use within-person AUC.
3. **Separability:** silhouette 0.002, best Fisher ratio 0.04. The classes overlap
   almost completely, so the right claims are "small but real" (p = 0.021) and "weak".
4. **Correlation and PCA:** features are strongly correlated (|r| 0.5–0.7 within a band),
   with about 20 independent directions. Shrinkage handles this without picking a k;
   PCA + LDA never reliably beats it.
5. **The z-scoring figure:** raw features form one island per person (t-SNE). After
   z-scoring within each recording, the islands are gone. This one picture explains
   the most important design choice.
6. **SHAP:** all bands contribute equally in size, but only theta's part separates the
   states (within-person AUC 0.62). This matches the Haufe pattern (less theta when the
   mind wanders) and the dataset paper's frontal-midline theta finding.

## 6.4 Still open

- Pin `REF` in `notebooks/eegnet_gamma.ipynb` (and the Kaggle copy) to a commit SHA;
  `master` changes as these PRs merge.
- Add a GitHub Actions job that runs `make test`. Today only the Pages deploy runs.
- Read the full text of Dadhich et al. 2024 and NeuroState 2026, and fill in their
  datasets and split units in LITERATURE.md.
- Optional: LIME on 2–3 probes next to the exact SHAP values, to show why exact SHAP is
  preferred for a linear model.
- The Kaggle notebooks don't save outputs; re-run with "Save & Run All" so the viewers
  see results.
