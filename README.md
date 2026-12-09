# NERV

[![Demo](https://img.shields.io/badge/demo-aeivrix.github.io%2FNERV-281d1a)](https://aeivrix.github.io/NERV/)
[![Deploy demo](https://github.com/aeivrix/NERV/actions/workflows/pages.yml/badge.svg)](https://github.com/aeivrix/NERV/actions/workflows/pages.yml)
[![Kaggle dataset](https://img.shields.io/badge/Kaggle-dataset-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/algorithmicbit/nerv-mind-before-the-bell)
[![Kaggle starter](https://img.shields.io/badge/Kaggle-starter%20notebook-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/code/algorithmicbit/nerv-starter-look-load-baseline)
[![Kaggle EEGNet](https://img.shields.io/badge/Kaggle-EEGNet%20notebook-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/code/algorithmicbit/nerv-eegnet-with-gamma)
[![Data: OpenNeuro ds001787](https://img.shields.io/badge/data-OpenNeuro%20ds001787%20%28CC0%29-636d83)](https://openneuro.org/datasets/ds001787)
[![Analysis frozen in git](https://img.shields.io/badge/analysis-frozen%20in%20git-94569f)](docs/PREREG.md)
[![Python 3.14](https://img.shields.io/badge/python-3.14-3776AB?logo=python&logoColor=white)](.python-version)


Re-testing a meditation EEG study, one voice probe at a time.

During meditation, a recorded voice interrupts every 30–90 s and asks people to rate
their depth, mind wandering and drowsiness. NERV uses those recordings
([OpenNeuro ds001787](https://openneuro.org/datasets/ds001787)) to ask two things:

1. Do gamma and theta track how focused someone is, as Med-EEG claimed?
   ([why](docs/GAMMA_PLAN.md#why))
2. Does the brain's *reaction* to the voice give away the answer, in the second before
   the person replies?

The main tests were frozen in git before they saw a real label
([PREREG.md](docs/PREREG.md), [GAMMA_PLAN.md](docs/GAMMA_PLAN.md)); anything added later
is marked exploratory.

**Demo:** https://aeivrix.github.io/NERV/ is the whole project as one page, with a replay
of any session through the mind-wandering meter.

## What it found

- **Gamma tracks concentration, the other way round.** Within a person, more gamma in
  the 10 s before a probe means *less* concentration (β = −0.077 per SD, Holm p = 0.008).
  Muscle controls don't move it. Med-EEG missed it because its labels were misaligned:
  with its positional labels the same test gives −0.019 (p = 0.42).
  [GAMMA_RESULTS.md](docs/GAMMA_RESULTS.md)
- **A second lab doesn't confirm it.** On ds008836 the slope has the same sign but isn't
  significant (−0.049, p = 0.24). Treat it as a lead, not a biomarker.
- **Med-EEG's other claims don't hold:** theta doesn't rise with mind wandering, the
  expert difference is gone (p = 0.32), and adding gamma to a decoder adds nothing
  (AUC 0.599 vs 0.597).
- **EEGNet on a Kaggle T4 scores at chance**, with gamma (AUC 0.47) and without (0.49).
  Simple band power does better.
- **The reaction to the voice gives nothing away**, in two labs, with window means,
  Riemannian geometry and EEGNet (AUC 0.49 in both labs). [REPORT.md](docs/REPORT.md)
- **The 10 s before the probe carry a weak clue** (AUC 0.60, p = 0.021). It doesn't
  reach significance in the second lab on its own (0.54, p = 0.26). The same model
  trained on ds001787 and scored on ds008836 does better: 0.58 (p = 0.031,
  exploratory). It reads less theta and more beta when the mind wanders.
  [AUDIT.md](docs/AUDIT.md)
- **SHAP says theta carries model A's decision** (exploratory): each band moves the
  score about equally, but only theta's part separates the states (within-person AUC
  0.62 on its own). [EXPLAINABILITY.md](docs/EXPLAINABILITY.md)
- **"Expert" decoders here mostly read sex** (sex AUC 0.92, expertise 0.69).
  [EXPERTISE.md](docs/EXPERTISE.md)
- **`events.tsv` in ds001787 drops every zero rating** and shifts the answers after it.
  [DATA_NOTE.md](docs/DATA_NOTE.md)

## Try it

- **Kaggle dataset:** 485 clean pre-probe windows with corrected labels,
  [NERV: Mind before the bell](https://www.kaggle.com/datasets/algorithmicbit/nerv-mind-before-the-bell).
- **Starter notebook:** loads the files and fits a band-power baseline (AUC 0.56),
  [on Kaggle](https://www.kaggle.com/code/algorithmicbit/nerv-starter-look-load-baseline).
- **EEGNet notebook:** [on Kaggle](https://www.kaggle.com/code/algorithmicbit/nerv-eegnet-with-gamma),
  source in [notebooks/eegnet_gamma.ipynb](notebooks/eegnet_gamma.ipynb).

## Data

- [OpenNeuro ds001787](https://openneuro.org/datasets/ds001787) v1.1.1 (CC0), from
  Brandmeyer & Delorme, *Exp Brain Res* 2018,
  [doi:10.1007/s00221-016-4811-5](https://doi.org/10.1007/s00221-016-4811-5).
  The Zenodo record 2536267 is an older copy of the same recordings; don't combine the two.
- Replication: [OpenNeuro ds008836](https://openneuro.org/datasets/ds008836)
  (Cannard, Reggente et al., CC0).

## Setup

Needs [uv](https://docs.astral.sh/uv/). Python 3.14 and exact package versions come
from `.python-version` and `uv.lock`.

```bash
make setup       # install the environment
make data        # download ds001787 (~6 GB) and the behavioural logs into data/raw/
make labels      # stage 1: true ratings from the logs, aligned to the EEG
make preprocess  # stage 2: filter, ICA, probe-locked epochs (~1 h)
make models      # stage 3: features, models A/B/C, permutation tests (~1 h)
make expertise   # side angle: expert vs novice, tested beyond sex
make explore     # stage 5 (exploratory): controls, H3, Riemannian + EEGNet
make replicate   # stage 6: same pipeline on ds008836
make gamma       # stage 9a: gamma-kept clean and Med-EEG's biomarkers
make biomarker   # stage 9b: Med-EEG's claims re-tested (docs/GAMMA_PLAN.md)
make kaggle      # stage 9c: the Kaggle cuts of both datasets
make gamma-replicate  # stage 9d: gamma on ds008836, expertise with gamma
make audit       # stage 10 (exploratory): model A across labs, what it reads
make explain     # exploratory: held-out shap for model a -> results/explainability/
make analysis    # stage 11 (exploratory): eda, separability, correlation, pca
make demo        # the meter over every session -> results/demo/replay.json
make test
```

If the dataset already exists elsewhere, link it instead of downloading:
`ln -s /path/to/ds001787 data/raw/ds001787` and fetch only the logs (see the `data`
target), or pass `BIDS=/path/to/ds001787` to `make`.

## Docs

| | |
|---|---|
| [PLAN.md](docs/PLAN.md) | research plan |
| [PREREG.md](docs/PREREG.md), [GAMMA_PLAN.md](docs/GAMMA_PLAN.md) | the frozen analyses |
| [REPORT.md](docs/REPORT.md) | the write-up |
| [RESULTS.md](docs/RESULTS.md), [GAMMA_RESULTS.md](docs/GAMMA_RESULTS.md) | full results |
| [EXPLORE.md](docs/EXPLORE.md), [EXPERTISE.md](docs/EXPERTISE.md), [REPLICATION.md](docs/REPLICATION.md), [AUDIT.md](docs/AUDIT.md) | follow-ups |
| [DATA.md](docs/DATA.md), [DATA_NOTE.md](docs/DATA_NOTE.md) | dataset issues |
| [LITERATURE.md](docs/LITERATURE.md) | literature review and gap → objective |
| [ANALYSIS.md](docs/ANALYSIS.md) | EDA, class separability, correlation, PCA/t-SNE (exploratory) |
| [EXPLAINABILITY.md](docs/EXPLAINABILITY.md) | SHAP for model A and the Kaggle variant (exploratory) |

## Layout

```
data/raw/         original BIDS datasets, never edited
data/interim/     aligned labels, epochs
data/processed/   feature tables used by models
notebooks/        the Kaggle EEGNet notebook
src/probe_eeg/    pipeline code; each stage runs as `python -m probe_eeg.<stage>`
tests/            pytest checks (make test)
results/          figures/, tables/ and the demo page
docs/             plans, results and data notes
```

## License

Code: MIT. Data: CC0, from the original authors; please cite them.
