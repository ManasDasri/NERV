# NERV handbook

A guided tour of the whole project for the team and the viva. Read it in order. Each page
links to the code and the result tables, so every number can be traced back.

| # | Page | What it answers |
|---|---|---|
| 1 | [Problem and background](01-problem.md) | What we ask, why, and what came before |
| 2 | [Datasets and labels](02-data-and-labels.md) | Where the EEG comes from, what a label is, how many probes survive each step |
| 3 | [Pipeline and code](03-pipeline-and-code.md) | Every stage, every module, what goes in and out |
| 4 | [Methods and formulas](04-methods-and-formulas.md) | All the maths: features, LDA, AUC, permutations, mixed models, SHAP |
| 5 | [Results and inferences](05-results.md) | What we found, and how far each result can be trusted |
| 6 | [Rubric map and roadmap](06-rubric-and-roadmap.md) | How the project meets the six evaluation components, and what to add |

## The project in one paragraph

During meditation, a recorded voice interrupts people every 30–90 s and asks three
questions: how deep is your meditation (Q1), how much is your mind wandering (Q2), how
drowsy are you (Q3). We take the EEG recorded around those interruptions (OpenNeuro
ds001787, 64 channels) and ask whether it can tell **mind wandering** from **meditating**.
To answer it we recover the true ratings (the public event files drop every zero), clean
the EEG, compute band power and evoked responses per probe, and train a shrinkage LDA. We
test it on people it has never seen, score it within each person, and check it against
1,000 label shuffles. Then we repeat everything on a second lab's dataset (ds008836).

## Headline results

- The **10 s before the probe** carry a weak but real signal: within-person AUC **0.60**,
  p = 0.021 ([summary.csv](../results/tables/summary.csv)).
- The brain's **reaction to the voice** carries nothing: AUC 0.49, in both labs.
- **Gamma** goes with *lower* concentration (β = −0.077 per SD, Holm p = 0.008). The
  earlier project, Med-EEG, missed this because of the label bug
  ([gamma_tests.csv](../results/tables/gamma_tests.csv)).
- **EEGNet** scores at chance (0.49 / 0.47). Simple band power does better
  ([eegnet_kaggle.csv](../results/tables/eegnet_kaggle.csv)).
- **Expert vs novice** decoding mostly reads **sex**: AUC 0.92 for sex, 0.69 for expertise
  ([expertise_summary.csv](../results/tables/expertise_summary.csv)).

## Glossary

| Term | Meaning |
|---|---|
| Probe | One voice interruption and its three ratings |
| Pre window | The 10 s of EEG before the probe trigger (−10.05 to −0.05 s) |
| Probe window | The EEG just after the voice arrives (voice lands ~0.59 s after the trigger) |
| MW / MED | Mind wandering (label 1) / meditating (label 0) |
| Model A / B / C | Pre-window features / reaction features / both |
| LOSO | Leave one subject out: train on everyone else, test on one person |
| Within-person AUC | AUC that compares only probes from the same person |
| Frozen | Analysis written and committed to git before it saw a real label |
| Fence-sitter | A probe that is neither MW nor MED by the label rule, so it is left out |
