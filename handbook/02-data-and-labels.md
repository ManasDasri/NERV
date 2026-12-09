# 2. Datasets and labels

## Main dataset: OpenNeuro ds001787

- **Source:** Brandmeyer & Delorme 2018,
  [doi:10.1007/s00221-016-4811-5](https://doi.org/10.1007/s00221-016-4811-5), snapshot
  1.1.1, licence CC0.
- **People:** 24 Himalayan Yoga meditators, 12 expert and 12 novice.
- **Recordings:** 40 sessions of 15–60 min, about 27.6 h in total.
- **Hardware:** BioSemi, 64 EEG channels at 256 Hz (80 channels per file including
  ECG, GSR, respiration and temperature, which we don't use).
- **Probes:** a recorded voice every 30–90 s asks three questions, each rated 0–3:

| Question | Meaning | Used as |
|---|---|---|
| Q1 | Meditation depth | Part of the label; G1 outcome |
| Q2 | Mind-wandering depth | Part of the label; G2/H3 outcome |
| Q3 | Drowsiness | Control variable only |

## The label bug, and the fix

`events.tsv` encodes key *k* as trigger value 2^k. Key 0 would be value 1, which never
appears in any file. So **every zero rating is missing**, and a 0 in Q1 or Q2 shifts the
later answers into the wrong question. Med-EEG read answers by position and inherited this.

We read ratings from the behavioural logs instead (`code/MW_Current_TextFileBIDS.zip`),
which record every key press with its question number. `labels.py` matches each log to
its recording:

1. For every candidate clock offset (log time − EEG time), pair each log probe with the
   nearest unused EEG probe marker within 1 s.
2. Keep the offset where the most pairs have **agreeing answers** (the EEG's response
   triggers equal 2^answer for each non-zero answer).
3. Refine the offset with the median residual and match again.

Timing alone isn't enough: probe schedules are seeded by subject name, so two logs from
one person can share timings. Result: 39 of 40 recordings aligned, 938 probes from
23 people, **99.5%** trigger agreement. sub-013's only log belongs to another session,
so sub-013 is out. Details in [DATA.md](../docs/DATA.md) and
[DATA_NOTE.md](../docs/DATA_NOTE.md).

## The label rule (binary)

```
MW  (y = 1)  if Q2 ≥ 2
MED (y = 0)  if Q1 ≥ 2 and Q2 ≤ 1
otherwise    excluded ("fence-sitter")
```

The rule keeps only clear answers. Code: `state()` in `src/probe_eeg/labels.py`.
Mixed-model tests (G1, G2) use the raw 0–3 ratings instead, so they keep every clean
probe.

## How many probes survive each step (ds001787)

| Step | Probes | People | Source |
|---|---|---|---|
| Aligned to EEG | 938 | 23 | `label_audit.csv` |
| Triggers agree, Q1 and Q2 present | 933 | 23 | `probes.csv` |
| …of which MW / MED / excluded | 340 / 403 / 190 | | [DATA.md](../docs/DATA.md) |
| Epochs in usable recordings (sub-010 out: 20 and 18 bad channels) | 885 | 22 | `epochs/qc.csv` |
| Clean pre window / clean probe window | 670 / 813 | | `epochs/qc.csv` |
| **Frozen analysis set** (all windows clean, ERP within ±100 µV, labelled) | **490** | **22** | `summary.csv` |
| Model A only (pre window clean, used in the audit) | 541 | 22 | `audit_models.csv` |
| Gamma mixed models (gamma-clean pre window, raw ratings) | 761 | 22 | `gamma_tests.csv` |
| **Kaggle export** (frozen set ∩ gamma-clean) | **485** | **22** | Kaggle `labels.csv` |

In the 490-probe set, 45.1% are MW. In the 485-probe Kaggle export:

| | Meditating | Mind wandering | Total |
|---|---|---|---|
| Experts | 159 | 70 | 229 |
| Novices | 108 | 148 | 256 |
| Total | 267 | 218 | 485 |

Four people have only one class (sub-003, sub-007, sub-017, sub-018). They count in
training, but within-person AUC can't score them.

## Confound: group is sex

Experts are 10 men and 2 women; novices are 2 men and 10 women. Any expert-vs-novice
result has to beat a sex-only model ([EXPERTISE.md](../docs/EXPERTISE.md)).

## Replication dataset: OpenNeuro ds008836

- **Source:** Cannard, Reggente et al., CC0. 37 analysed Vipassana meditators (the
  authors' own `in_analysis == yes`), BrainAmp at 500 Hz (we resample to 256 Hz), 60 Hz
  mains.
- **Probes:** spoken prompts in two prompted blocks; one rating of depth since the last
  report, 1–5.
- **Label rule:** depth 1–2 → 1 ("shallow", the wandering end); 4–5 → 0 ("deep");
  3 and invalid clicks (0, 6, 7, 8) excluded.
- **Difference that matters:** one rating covers about 3 minutes, not the moment of the
  probe, so it matches a 10 s window less closely.
- **Sizes:** 375 probes from 37 people in the frozen replication; 379 from 30 people in
  the audit (pre window only); 536 rated prompts from 36 people in the Kaggle cut
  (161 shallow, 192 deep, 183 depth-3).

## Files we produce

| File | Contents |
|---|---|
| `data/interim/probes.csv` | One row per aligned probe: subject, session, onset, Q1–Q3, latency, agreement |
| `data/interim/label_audit.csv` | One row per log: which recording it matched, offset, agreement |
| `data/interim/epochs/*-epo.fif` | One MNE epoch per probe, −10.05 to +1.6 s, with clean flags |
| `data/processed/features.csv` | 1 row per probe: metadata + 512 feature columns |
| `data/processed/gamma_features.csv` | Gamma/theta biomarkers per probe |
| `data/processed/eegnet_pre.npz` | The Kaggle export: `pre` (485 × 64 × 1280, 128 Hz), `pre_gamma` (485 × 64 × 2560, 256 Hz), `y`, `groups` |

Kaggle: [NERV: Mind before the bell](https://www.kaggle.com/datasets/algorithmicbit/nerv-mind-before-the-bell)
ships `eegnet_pre.npz`, `labels.csv` (columns: row, subject, session, probe, group, sex,
q1, q2, q3, label, state) and `channels.csv`.
