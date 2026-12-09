# one target per stage; another dataset copy: make labels BIDS=/path/to/ds001787
BIDS ?= data/raw/ds001787
JOBS ?= 4

.PHONY: setup data labels preprocess features models expertise explore replicate gamma biomarker kaggle gamma-replicate audit analysis demo figures test lint lab

setup:            ## install the pinned environment from uv.lock
	uv sync

data:             ## download ds001787 (~6 gb) and the behavioural logs
	uv run openneuro-py download --dataset ds001787 --target-dir $(BIDS)
	mkdir -p data/raw/behaviour
	curl -sL -o data/raw/behaviour/MW_Current_TextFileBIDS.zip \
		https://s3.amazonaws.com/openneuro.org/ds001787/code/MW_Current_TextFileBIDS.zip

labels:           ## stage 1: true ratings from the logs, aligned to eeg -> data/interim/
	uv run python -m probe_eeg.labels --bids $(BIDS)

preprocess: labels  ## stage 2: filter, ica, probe-locked epochs -> data/interim/epochs/
	uv run python -m probe_eeg.preprocess --bids $(BIDS) --jobs $(JOBS)
	$(MAKE) figures

features:         ## stage 3a: band power + erp windows per probe, label-blind -> data/processed/
	uv run python -m probe_eeg.features

models: features  ## stage 3b: models a/b/c, leave-one-subject-out + permutations -> results/tables/
	uv run python -m probe_eeg.models
	$(MAKE) figures

expertise: features  ## side angle: expert vs novice, tested beyond sex -> results/tables/
	uv run python -m probe_eeg.expertise

explore: models   ## stage 5 (exploratory): controls, h3, riemannian + eegnet -> results/tables/
	uv run python -m probe_eeg.explore
	uv run python -m probe_eeg.deep

replicate:        ## stage 6: same pipeline on ds008836 (needs data/raw/ds008836) -> results/
	uv run python -m probe_eeg.replicate

gamma: labels     ## stage 9a: gamma-kept clean + med-eeg biomarkers, label-blind -> data/processed/
	uv run python -m probe_eeg.preprocess --gamma --bids $(BIDS) --jobs $(JOBS)
	uv run python -m probe_eeg.spectral
	$(MAKE) figures

biomarker: gamma features  ## stage 9b: med-eeg's claims re-tested (docs/GAMMA_PLAN.md) -> results/tables/
	uv run python -m probe_eeg.biomarker

kaggle: gamma     ## stage 9c: the kaggle cuts of both datasets -> data/processed/
	uv run python -m probe_eeg.deep --export data/processed/eegnet_pre.npz
	uv run python -m probe_eeg.replicate --kaggle data/processed/kaggle_ds008836

gamma-replicate: gamma  ## stage 9d: g1 on ds008836 + expertise with gamma -> results/tables/
	uv run python -m probe_eeg.replicate --gamma
	uv run python -m probe_eeg.expertise --gamma data/processed/gamma_features.csv

audit: gamma features  ## stage 10 (exploratory): model a across labs, what it reads -> results/tables/
	uv run python -m probe_eeg.audit

analysis: features  ## stage 11 (exploratory): eda, separability, correlation, pca -> results/
	uv run python -m probe_eeg.analysis

demo: features    ## the meter swept over every session -> results/demo/ (open index.html)
	uv run python -m probe_eeg.meter --replay

figures:          ## erp sanity check and per-subject aucs -> results/figures/
	uv run python -m probe_eeg.figures

test:
	uv run --with pytest pytest -q tests

lint:
	uv run --with ruff ruff format src tests
	uv run --with ruff ruff check --fix src tests

lab:
	uv run jupyter lab

.PHONY: explain explain-kaggle
explain:          ## exploratory held-out SHAP for model A; needs processed features
	uv run python -m probe_eeg.explain

KAGGLE_EXPORT ?= data/processed/kaggle
explain-kaggle:   ## exploratory SHAP on the published Kaggle export
	uv run python -m probe_eeg.explain_kaggle "$(KAGGLE_EXPORT)"
