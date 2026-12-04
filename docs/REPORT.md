# NERV report

## Questions

1. **Gamma and theta.** Med-EEG claimed that higher gamma goes with deeper, more focused
   meditation, and that theta rises when attention fails ([why](GAMMA_PLAN.md#why)).
   Do these claims hold with correct labels and a pipeline that keeps gamma?
2. **The reaction.** Meditation studies interrupt people with a voice ("were you mind
   wandering?") and decode the answer from the EEG in the 10 s *before* the voice.
   Does the brain's *reaction* to the voice itself carry the answer, in the second
   before the person replies?

## Data

- **Main dataset:** OpenNeuro ds001787 (Brandmeyer & Delorme 2018). 24 meditators,
  64-ch EEG, 938 probes rated for depth (Q1), mind wandering (Q2) and drowsiness (Q3).
- **Replication:** ds008836 (Cannard, Reggente et al.). 37 Vipassana meditators,
  spoken prompts, depth rated 1–5.

## What we did

1. **Recovered the true labels.** `events.tsv` silently drops every 0 rating. Ratings
   were taken from the behavioural logs instead, after aligning each log to its
   recording (99.5% trigger agreement). See [DATA.md](DATA.md).
2. **Measured when the voice reaches the ear** (0.59 s after the trigger, from the
   N1) and timed every reaction feature from there.
3. **Froze the analysis** ([PREREG.md](PREREG.md)), then ran it:
   - band power before the probe (A), the reaction (B), and both (C);
   - shrinkage LDA, leave-one-subject-out;
   - AUC within each person;
   - 1,000 permutations.
4. **Tested whether expert-vs-novice decoding is really sex decoding**
   ([EXPERTISE.md](EXPERTISE.md)).
5. **Followed up** with heavier models, drowsiness and time-on-task controls, and H3
   ([EXPLORE.md](EXPLORE.md)), all labelled exploratory.
6. **Replicated** on ds008836 with the same frozen pipeline
   ([REPLICATION.md](REPLICATION.md)).
7. **Re-tested Med-EEG's gamma/theta claims** with a second freeze
   ([GAMMA_PLAN.md](GAMMA_PLAN.md)):
   - four primary tests, Holm-corrected together;
   - the same tests on Med-EEG's positional labels, to isolate the label bug;
   - muscle controls (a temporal 65–95 Hz meter, muscle ICA removed, high gamma);
   - EEGNet with and without gamma, on a Kaggle T4;
   - the main test replicated on ds008836, with real EMG leads.
8. **Audited the models** ([AUDIT.md](AUDIT.md), exploratory): model A across labs,
   what it reads, the feature variants tried, and G1 with random slopes.
9. **Built a meter:** model A swept continuously across a session, with an interactive
   replay, live at https://aeivrix.github.io/NERV/.

## Findings

### Gamma, the other way round ([GAMMA_RESULTS.md](GAMMA_RESULTS.md))

| | ds001787 | ds008836 |
|---|---|---|
| gamma/theta ratio → concentration (β per SD) | **−0.077** (Holm p = 0.008) | −0.049 (p = 0.24) |
| same test, Med-EEG's positional labels | −0.019 (p = 0.42) | |
| EEGNet, without / with gamma (AUC) | 0.49 / 0.47 | |

1. **Gamma tracks concentration, but the other way round.** Within a person, more gamma
   in the 10 s before a probe goes with *lower* concentration. The muscle controls
   don't move the effect.
2. **Med-EEG's label bug hid it.** On positional labels the effect disappears, and a
   fake "concentration rises over a session" appears (p = 0.003).
3. **A second lab doesn't confirm it.** ds008836 gives the same sign, but it isn't
   significant. The two datasets don't contradict each other, but this is a lead, not
   a biomarker.
4. **The rest of the abstract doesn't hold.** Theta doesn't rise with mind wandering,
   the expert difference is gone (p = 0.32), and gamma adds nothing to a decoder
   (0.599 vs 0.597).
5. **EEGNet scores at chance** with and without gamma. Band power with shrinkage LDA
   does better on these 485 windows.

### The reaction, and the 10 s before

| | ds001787 | ds008836 |
|---|---|---|
| A: 10 s before → state | **0.60** (p = 0.021) | 0.54 (p = 0.26) |
| B: reaction → state | 0.49 (p = 0.65) | 0.49 (p = 0.61) |
| C: both | 0.53 (p = 0.31) | 0.52 (p = 0.41) |

6. **The reaction to the probe doesn't reveal the answer.** This holds in two labs,
   with window means, Riemannian geometry and EEGNet, and in a within-person
   correlation with the rating (H3). It's the most consistent result here.
7. **The pre-probe signal is weak and fragile.**
   - It's significant in ds001787.
   - It shrinks to borderline once time on task is controlled.
   - It doesn't reach significance in ds008836, where the rating covers ~3 min and
     there's less data.
   - Trained on ds001787 and scored on ds008836 without retraining, it reaches 0.58
     (p = 0.031, exploratory). The reverse direction doesn't work (0.50).
   - It reads less theta and more beta when the mind wanders.
8. **Expert-vs-novice decoding on ds001787 mostly reads sex.** EEG decodes sex at AUC
   0.92, but expertise only at 0.69, which isn't significant beyond sex. Three of the
   four people whose sex and group disagree are classified by their sex.
9. **Data issues anyone using ds001787 should know** ([DATA_NOTE.md](DATA_NOTE.md)):
   - zero ratings are missing from `events.tsv`;
   - logs and recordings aren't one-to-one;
   - the voice arrives 0.59 s after its trigger.

## Limits

- **Sample size:** 22 people in the main analysis. A small reaction effect (AUC up to
  ~0.57) can't be ruled out.
- **Labels are self-reports:** mind wandering and meditation are what people said.
- **The preregistration is a git timestamp, not OSF.** One condition-split ERP was
  viewed before the freeze, and that is disclosed.

## Reproduce

`make setup data labels preprocess models expertise explore replicate demo`
(about 6 h on a laptop, mostly ICA and permutations), then
`make gamma biomarker gamma-replicate` for stage 9. `make kaggle` writes the input for
the [EEGNet notebook](https://www.kaggle.com/code/algorithmicbit/nerv-eegnet-with-gamma),
which ran in 1 h 31 min on a T4.
