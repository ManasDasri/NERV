# Literature review and objectives

Every DOI below was resolved on Crossref on 2026-12-09, and authors, title, journal and year
were checked against it. "Relevance" says only what the title, the abstract or our own
docs support; where we haven't read the full text, it says so.

## 1. Mind wandering: what it is and how it's measured

| Paper | What it gives us |
|---|---|
| Smallwood & Schooler 2015, *Annu Rev Psychol* 66, [doi:10.1146/annurev-psych-010814-015331](https://doi.org/10.1146/annurev-psych-010814-015331) | Review of mind-wandering research (background for the problem statement) |
| Christoff et al. 2016, *Nat Rev Neurosci* 17, [doi:10.1038/nrn.2016.113](https://doi.org/10.1038/nrn.2016.113) | A framework for mind wandering as spontaneous thought |
| Brandmeyer & Delorme 2018 (online 2016), *Exp Brain Res* 236, [doi:10.1007/s00221-016-4811-5](https://doi.org/10.1007/s00221-016-4811-5) | **Our dataset (ds001787).** Experts reported less mind wandering; more frontal-midline theta on task than during mind wandering |

## 2. Decoding mind wandering from EEG

| Paper | Set-up | How NERV differs |
|---|---|---|
| Braboszcz & Delorme 2011, *NeuroImage* 54, [doi:10.1016/j.neuroimage.2010.10.008](https://doi.org/10.1016/j.neuroimage.2010.10.008) | Neural markers of low alertness during mind wandering, from responses to task tones | We lock to the probe itself, not a separate tone |
| Kawashima & Kumano 2017, *Front Hum Neurosci* 11, [doi:10.3389/fnhum.2017.00365](https://doi.org/10.3389/fnhum.2017.00365) | Predicts mind wandering from EEG with non-linear regression (title; full text not checked) | |
| Jin, Borst & van Vugt 2019, *Cogn Affect Behav Neurosci* 19, [doi:10.3758/s13415-019-00707-1](https://doi.org/10.3758/s13415-019-00707-1) | Predicts mind wandering with EEG across tasks (title; full text not checked) | |
| Dong et al. 2021, *PLOS ONE* 16, [doi:10.1371/journal.pone.0251490](https://doi.org/10.1371/journal.pone.0251490) | Detects mind wandering within and across individuals | We report within-person AUC on people the model never saw |

## 3. Machine learning on meditation EEG

| Paper | Set-up | Note |
|---|---|---|
| Dadhich et al. 2024, *Healthcare Analytics* 5, [doi:10.1016/j.health.2023.100286](https://doi.org/10.1016/j.health.2023.100286) | Wavelet sub-band statistics + ensemble trees; "detect MW subjects", 10-fold CV, 92.4% accuracy (abstract) | The abstract doesn't name the dataset or say whether folds split by person. Splits that put one person in both train and test inflate accuracy. Full text still to check. PLAN.md cited this DOI as "Islam & Tabassum"; that was wrong |
| Singh et al. 2026, *Acadlore Trans AI Mach Learn* 5, [doi:10.56578/ataiml050401](https://doi.org/10.56578/ataiml050401) | NeuroState: comparing EEG classifiers for meditative state (title) | PLAN.md lists it among ds001787 expert-vs-novice papers |

## 4. Methods we rely on

| Method | Paper | Used in |
|---|---|---|
| Shrinkage covariance | Ledoit & Wolf 2004, *J Multivar Anal* 88, [doi:10.1016/S0047-259X(03)00096-4](https://doi.org/10.1016/S0047-259X(03)00096-4) | LDA in `models.py` |
| EEGNet | Lawhern et al. 2018, *J Neural Eng* 15, [doi:10.1088/1741-2552/aace8c](https://doi.org/10.1088/1741-2552/aace8c) | `deep.py`, Kaggle notebook |
| Weights vs patterns | Haufe et al. 2014, *NeuroImage* 87, [doi:10.1016/j.neuroimage.2013.10.067](https://doi.org/10.1016/j.neuroimage.2013.10.067) | `audit.py`, EXPLAINABILITY.md |
| Phase-amplitude coupling | Tort et al. 2010, *J Neurophysiol* 104, [doi:10.1152/jn.00106.2010](https://doi.org/10.1152/jn.00106.2010) | `spectral.py` |
| Random slopes | Barr et al. 2013, *J Mem Lang* 68, [doi:10.1016/j.jml.2012.11.001](https://doi.org/10.1016/j.jml.2012.11.001) | `audit.py` |
| SHAP | Lundberg & Lee 2017, NeurIPS, [arXiv:1705.07874](https://arxiv.org/abs/1705.07874) | `explain.py` |
| LIME | Ribeiro, Singh & Guestrin 2016, KDD, [doi:10.1145/2939672.2939778](https://doi.org/10.1145/2939672.2939778) | Considered; exact SHAP is preferred for a linear model |

## 5. Gaps → objectives

| Gap in the literature or data | Objective | Result |
|---|---|---|
| Ratings in ds001787's `events.tsv` lose every zero | Recover true labels from the logs (O1) | 99.5% trigger agreement ([DATA.md](DATA.md)) |
| Decoding uses the window *before* the probe; the reaction to the probe is untested | H1: decode from the reaction; H2: reaction adds to the pre window | Both rejected, in two labs |
| Within-dataset splits that share people inflate accuracy | Leave whole people out, score within each person | Model A: 0.60, p = 0.021 |
| Med-EEG's gamma/theta claims rest on mis-aligned labels | G1–G4 re-tested with true labels | Gamma goes with *lower* concentration |
| Expert-vs-novice decoders ignore that group tracks sex | Test expertise beyond sex | EEG reads sex (0.92), not expertise |
| Results from one lab | Replicate on ds008836 | Reaction null replicates; A transfers one way |
| A linear decoder's weights are easy to misread | Explain with Haufe patterns and held-out SHAP | Theta carries the decision |
