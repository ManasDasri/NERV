# Exploratory SHAP audit

Run `make features` if the processed table is absent, then `make explain`.
The frozen Model A (theta, alpha and beta pre-probe features) is unchanged.
Unlike Med-EEG's full-data SHAP audit, each explanation comes from a model
that never trained on that participant. The background is the mean feature vector
of the training participants' probes only.

For a linear decision function, interventional SHAP has an exact closed form:
phi_j = w_j (x_j - E_train[x_j]). The baseline is the decision function at
the training mean. Baseline plus all feature contributions equals the held-out
LDA decision score (log odds). Positive contributions favor mind wandering;
negative favor meditation. No sampling approximation or additional package
is necessary.

Outputs in results/explainability are per-probe signed attributions and
baseline/score (shap_local.csv), a global ranking with equal participant
weight (shap_global.csv), and a top-20 importance plot (shap_global.png).
These are model explanations, not causal EEG biomarkers or evidence of
predictive validity. Correlated features can distribute importance differently;
interventional SHAP breaks feature dependencies. The pipeline retains
retrospective whole-recording normalization, so these are not live predictions.
This is a post-registration exploratory analysis, not a new frozen result.

## Published Kaggle export: executed exploratory analysis

Source: https://www.kaggle.com/datasets/algorithmicbit/nerv-mind-before-the-bell
(archive SHA256: 53576dcc73672a5b64dff947419d4e4d34b157cf65896aa232c8532304ac84b3).
Extract the archive, then run `make explain-kaggle KAGGLE_EXPORT=/path/to/extracted`.

The export contains 485 labeled pre-probe windows from 22 participants, sampled at
128 Hz after decimation. We extract log Welch band power for theta, alpha and beta
(64 electrodes each), normalize within recording over the exported labeled probes,
and fit shrinkage LDA in leave-one-participant-out folds. This is a separate
exploratory variant, not the frozen Model A (different sampling rate and available
normalization population). No real-time claim is made. The model's within-person
AUC is 0.5611, a weak discrimination signal; no significance test was performed.
The highest equal-participant mean absolute SHAP values were alpha TP8 (0.3653),
theta P1 (0.3585), theta C1 (0.3516), beta FC6 (0.3344), and alpha PO4 (0.3338).
These are descriptive importance measures, not causal or statistically significant
biomarkers. Signed SHAP plots show individual contributions and feature values;
positive contributions move the model score toward mind wandering. Correlated
features and retrospective normalization limit interpretation.

Outputs: [global importance](../results/explainability/kaggle/shap_global.png),
[signed contributions](../results/explainability/kaggle/shap_signed.png),
[feature ranking](../results/explainability/kaggle/shap_global.csv),
[metrics](../results/explainability/kaggle/metrics.csv).
The per-probe CSV is generated locally and need not be committed.
