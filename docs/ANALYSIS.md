# Stage 11 (exploratory): data exploration, separability, correlation and dimensionality

Run after every frozen result was in; nothing here changes one. Same 490 probes and
192 model A features (theta, alpha, beta × 64 channels, z-scored within each recording)
as stage 3.

Code: `make analysis` (`src/probe_eeg/analysis.py`, about 10 s).
Figures: `results/figures/analysis/`. Tables: `results/tables/analysis_*.csv`.

## Data exploration

![ratings](../results/figures/analysis/eda_ratings.png)

- **Experts and novices answer differently.** Experts mostly rate Q1 at 1–2 and Q2 at 1;
  novices more often give Q2 = 2–3. Drowsiness (Q3) is mostly 0–1 in both groups.
- **The mind-wandering share per person runs from 0 to 1** (right panel). A pooled AUC
  would partly reward telling people apart, which is why the primary metric compares
  probes within each person. Four people have only one class and can't be scored that
  way.

![funnel](../results/figures/analysis/eda_funnel.png)

| Step | Probes | People |
|---|---|---|
| Aligned to the EEG | 938 | 23 |
| Triggers agree, Q1 and Q2 present | 933 | 23 |
| In a usable recording (sub-010 out) | 885 | 22 |
| Pre window clean | 670 | 22 |
| Every window clean | 590 | 22 |
| Labelled (MW or MED): the analysis set | 490 | 22 |

## Class separability

| Measure | Value | Reading |
|---|---|---|
| Silhouette by class, 192 features | 0.002 | The classes overlap almost completely (0 = no structure, 1 = perfect) |
| Best single-feature Fisher ratio | 0.040 (theta at C1) | No single feature separates them |
| Median Fisher ratio | 0.003 | |
| Cohen's d of the held-out LDA score | 0.17 | Combining 192 weak features gives a small shift |
| Within-person AUC of that score | 0.597 | The frozen stage 3 result |

![scores](../results/figures/analysis/separability_scores.png)
![fisher](../results/figures/analysis/separability_fisher.png)

- **This is a low-separability problem.** That's why the project uses a regularised
  linear model, scores within each person, and judges results by a permutation test,
  not by raw accuracy.
- **The Fisher map points where SHAP and the audit point:** the strongest single features are
  theta over left-central and posterior sites, with some posterior and right-frontal
  beta. Alpha separates least.

## Correlation

![correlation](../results/figures/analysis/correlation_heatmap.png)

| Mean \|r\| | theta | alpha | beta |
|---|---|---|---|
| theta | 0.52 | 0.21 | 0.19 |
| alpha | 0.21 | 0.68 | 0.42 |
| beta | 0.19 | 0.42 | 0.60 |

- **Within a band, channels are strongly correlated:** neighbouring electrodes pick up
  the same sources, and volume conduction spreads them.
- **Theta is the most independent band** from the other two.
- With 192 correlated features and about 470 training probes per fold, an ordinary
  covariance estimate is unstable. This is the case for Ledoit–Wolf shrinkage.

## Dimensionality

![scree](../results/figures/analysis/pca_scree.png)

- **PC1 explains 40% of the variance;** 19 components reach 80%, 43 reach 90%, 72 reach 95%.

PCA refitted inside every leave-one-person-out fold, then LDA. Every *k* tried is listed;
none is chosen.

| Features | Variance kept | Within-person AUC |
|---|---|---|
| All 192, shrinkage LDA (frozen A) | 100% | 0.597 |
| PCA 2 | 54% | 0.583 |
| PCA 5 | 66% | 0.537 |
| PCA 10 | 73% | 0.531 |
| PCA 20 | 81% | 0.604 |
| PCA 40 | 89% | 0.569 |
| PCA 80 | 96% | 0.600 |

- **No *k* reliably beats shrinkage on all 192 features.** The AUC jumps around between
  0.53 and 0.60 as *k* changes. Picking k = 20 after seeing this table would be tuning on
  the test people.
- **Shrinkage already does what PCA would do here.** It damps the poorly estimated
  directions without throwing any away.

## Why we z-score within each recording

![embedding](../results/figures/analysis/embedding.png)

| Features | Silhouette by person | Silhouette by state |
|---|---|---|
| Raw (one z-score over everyone) | **0.22** | 0.027 |
| Z-scored within each recording | −0.15 | 0.002 |

- **Raw features cluster by person** (left column; t-SNE shows one island per person).
  A model on raw features would learn *who* someone is, and since novices wander more,
  that alone would look like decoding.
- **Within-recording z-scoring removes the islands** (middle column). What's left is how
  each probe differs from that person's usual state, which is what the question is about.
- **The state classes still overlap after it** (right column). The signal is real
  (AUC 0.60, p = 0.021) but small. t-SNE is a picture only; no number in this doc comes
  from it.

## Limits

- Everything here is descriptive and exploratory; no new test was run.
- Silhouette and Fisher ratio pool all people; the within-person AUC remains the
  measure that counts.
