"""stage 9b: med-eeg's gamma/theta claims re-tested with true labels (docs/GAMMA_PLAN.md)."""

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import spearmanr, wilcoxon
from sklearn.metrics import roc_auc_score
from statsmodels.stats.multitest import multipletests

from probe_eeg.labels import read_events
from probe_eeg.models import MIN_PER_CLASS, N_PERM, dataset, evaluate, lda
from probe_eeg.spectral import KEY, MINIMAL

SETS = {"A": ("pre.",), "pair": ("g.ratio", "g.pac"), "A+G": ("pre.", "g.gamma.", "g.high.")}
PREDICTORS = ["ratio", "pac", "high_ratio", "midline_theta", "muscle", "time"]


def load(features: Path, gamma: Path) -> pd.DataFrame:
    """stage 3 features + labels, joined to the gamma features of the same probes."""
    return pd.read_csv(features).merge(pd.read_csv(gamma), on=KEY)


def zwithin(d: pd.DataFrame) -> pd.DataFrame:
    """short names, each z-scored within its recording over every clean probe, labels unseen."""
    x = d[[f"g.{c}" for c in PREDICTORS[:-1]]].set_axis(PREDICTORS[:-1], axis=1)
    x["time"] = d.onset_s
    gamma = np.log10((10 ** d[[f"g.gamma.{c}" for c in MINIMAL]]).mean(1))  # fz+pz, as in ratio
    x["gamma"], x["theta"] = gamma, gamma - np.log10(d["g.ratio"])  # the ratio, taken apart
    g = x.groupby([d.subject, d.session])
    z = (x - g.transform("mean")) / g.transform("std")
    ica = (d.n_ica_muscle - d.n_ica_muscle.mean()) / d.n_ica_muscle.std()  # per recording: grand z
    return pd.concat(
        [d[["subject", "group", "sex", "q1", "q2"]], z, ica.rename("ica_muscle")], axis=1
    )


def lme(d: pd.DataFrame, test: str, formula: str, re: str | None = None) -> pd.DataFrame:
    """random-intercept (or slope) mixed model; fixed effects with 95% ci, minus the intercept."""
    d = d.dropna(subset=[formula.split(" ~")[0]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # statsmodels frets about boundary fits; converged is kept
        fit = smf.mixedlm(formula, d, groups=d.subject, re_formula=re).fit(
            reml=True, method=["lbfgs", "powell", "nm"]
        )
    ci, fe = fit.conf_int(), fit.fe_params.index.drop("Intercept")
    return pd.DataFrame(
        {"test": test, "term": fe, "coef": fit.fe_params[fe], "ci_lo": ci.loc[fe, 0]}
        | {"ci_hi": ci.loc[fe, 1], "p": fit.pvalues[fe], "n": len(d), "converged": fit.converged}
    ).reset_index(drop=True)


def positional(responses: list[int]) -> list[float]:
    """med-eeg's reading: the n-th response trigger is question n, so a zero shifts the rest."""
    r = [np.log2(v) for v in responses][:3]
    return r + [np.nan] * (3 - len(r))


def ablate(d: pd.DataFrame, bids: Path) -> pd.DataFrame:
    """swap in med-eeg's positional q1/q2 for the same probes; nothing else changes."""
    out = d.copy()
    for (sub, ses), g in d.groupby(["subject", "session"]):
        name = f"{sub}_{ses}_task-meditation_events.tsv"
        onsets, responses = read_events(bids / sub / ses / "eeg" / name)
        for i, t in zip(g.index, g.onset_s, strict=True):
            out.loc[i, ["q1", "q2", "q3"]] = positional(responses[np.argmin(np.abs(onsets - t))])
    return out


def personalise(df: pd.DataFrame, prefixes: tuple[str, ...]) -> pd.DataFrame:
    """per person: everyone else vs everyone else + their own first half, scored on the second."""
    cols, rows = df.columns[df.columns.str.startswith(prefixes)], []
    for s, me in df.groupby("subject"):
        me = me.sort_values(["session", "onset_s"])
        first, second = me.iloc[: len(me) // 2], me.iloc[len(me) // 2 :]
        if min(me.y.sum(), (1 - me.y).sum()) < MIN_PER_CLASS or second.y.nunique() < 2:
            continue
        rest, row = df[df.subject != s], {"subject": s, "n_test": len(second)}
        for name, train in {"general": rest, "calibrated": pd.concat([rest, first])}.items():
            score = lda().fit(train[cols], train.y).decision_function(second[cols])
            row[name] = roc_auc_score(second.y, score)
        rows.append(row)
    return pd.DataFrame(rows)


def run(df: pd.DataFrame, bids: Path | None, n_perm: int = N_PERM):
    """-> (every lme/test row with holm on the four primaries, ml summary, personalisation)."""
    clean = df[df.g_clean].reset_index(drop=True)
    z = zwithin(clean)
    g1 = "q1 ~ ratio + pac + time"
    g3 = ("q1 ~ ratio * group + ratio * sex + time", "~ratio")
    tests = [
        lme(z, "G1", g1),
        lme(z, "G2", "q2 ~ midline_theta + time"),
        lme(z, "G3", *g3),
        lme(z, "muscle a", g1 + " + muscle"),
        lme(z, "muscle c", g1 + " + ica_muscle"),
        lme(z, "high gamma", "q1 ~ high_ratio + pac + time + muscle"),
        lme(z, "explore: gamma or theta", "q1 ~ gamma + theta + time"),  # added after unblinding
        lme(z, "explore: gamma or theta, q2", "q2 ~ gamma + theta + time"),  # ditto
    ]
    if bids is not None:
        zp = zwithin(ablate(clean, bids))
        tests += [lme(zp, "G1 positional labels", g1), lme(zp, "G3 positional labels", *g3)]
    rho = z.groupby("subject").apply(
        lambda g: spearmanr(g.ratio, g.muscle).statistic, include_groups=False
    )
    b = {"test": "muscle b", "term": "median rho(ratio, muscle)", "coef": rho.median()}
    tests = pd.concat([*tests, pd.DataFrame([b | {"n": len(rho)}])], ignore_index=True)

    ml = dataset(clean.drop(columns=["g_clean", "n_ica_muscle"]))
    _, per, summary = evaluate(ml, n_perm, SETS)
    personal = personalise(ml, SETS["A+G"])

    primary = {
        "G1": tests.query("test == 'G1' and term == 'ratio'").p.iloc[0],
        "G2": tests.query("test == 'G2' and term == 'midline_theta'").p.iloc[0],
        "G3": tests.query("test == 'G3' and term.str.startswith('ratio:group')").p.iloc[0],
        "G4": summary.set_index("model").loc["A+G", "p_vs_A"],
    }
    holm = dict(zip(primary, multipletests(list(primary.values()), method="holm")[1], strict=True))
    summary["p_holm"] = summary.model.map({"A+G": holm["G4"]})
    for t in ("G1", "G2", "G3"):
        term = {"G1": "ratio", "G2": "midline_theta", "G3": "ratio:group"}[t]
        tests.loc[(tests.test == t) & tests.term.str.startswith(term), "p_holm"] = holm[t]
    if len(personal):
        d = personal.calibrated - personal.general
        personal.attrs["p"] = wilcoxon(d, alternative="greater").pvalue
    return tests, summary, per, personal


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features", type=Path, default=Path("data/processed/features.csv"))
    ap.add_argument("--gamma", type=Path, default=Path("data/processed/gamma_features.csv"))
    ap.add_argument("--bids", type=Path, default=Path("data/raw/ds001787"))
    ap.add_argument("--out", type=Path, default=Path("results/tables"))
    ap.add_argument("--perm", type=int, default=N_PERM)
    a = ap.parse_args()

    tests, summary, per, personal = run(load(a.features, a.gamma), a.bids, a.perm)
    a.out.mkdir(parents=True, exist_ok=True)
    tests.to_csv(a.out / "gamma_tests.csv", index=False)
    summary.to_csv(a.out / "gamma_ml.csv", index=False)
    per.to_csv(a.out / "gamma_subject_auc.csv", index_label="subject")
    personal.assign(p_calibrated_beats_general=personal.attrs.get("p")).to_csv(
        a.out / "gamma_personal.csv", index=False
    )
    print(tests.round(4).to_string(index=False), "\n")
    print(summary.round(3).to_string(index=False), "\n")
    print(personal.describe().round(3), "p =", personal.attrs.get("p"))


if __name__ == "__main__":
    main()
