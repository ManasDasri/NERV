"""side angle: expert vs novice, tested against a within-sex shuffle so sex can't pass as skill."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from probe_eeg.features import MAX_ERP_UV
from probe_eeg.models import lda

SETS = {"pre": ("pre.",), "probe": ("probe.",), "both": ("pre.", "probe.")}
GAMMA_SETS = {"gamma": ("g.gamma.", "g.high."), "pre+gamma": ("pre.", "g.gamma.", "g.high.")}
N_PERM, SEED = 1000, 42


def people(df: pd.DataFrame) -> pd.DataFrame:
    """one row per person: raw feature means over clean probes (traits live between people)."""
    df = df[df.pre_clean & df.probe_clean & (df.erp_dev_uv < MAX_ERP_UV) & df.get("g_clean", True)]
    feats = df.columns[df.columns.str.contains(".", regex=False)]
    p = (
        df.groupby("subject")[list(feats)]
        .mean()
        .join(df.groupby("subject")[["group", "sex"]].first())
        .copy()  # one block, not 450 slivers
    )
    return p.assign(expert=(p.group == "expert").astype(int), male=(p.sex == "M").astype(int))


def lopo(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """leave-one-person-out scores; >0 leans towards class 1."""
    model = make_pipeline(StandardScaler(), lda())
    return cross_val_predict(model, X, y, cv=LeaveOneOut(), method="decision_function")


def shuffle_within(y: np.ndarray, strata: np.ndarray, seed: int) -> np.ndarray:
    rng, y = np.random.default_rng([SEED, seed]), y.copy()
    for s in np.unique(strata):
        i = np.flatnonzero(strata == s)
        y[i] = rng.permutation(y[i])
    return y


def p_value(X, y, strata, auc, n_perm) -> float:
    def null(k):
        yp = shuffle_within(y, strata, k)
        return roc_auc_score(yp, lopo(X, yp))

    with parallel_config("loky", inner_max_num_threads=1):
        nulls = np.array(Parallel(n_jobs=-1)(delayed(null)(k) for k in range(n_perm)))
    return (1 + np.sum(nulls >= auc)) / (1 + n_perm)


def evaluate(p: pd.DataFrame, n_perm: int = N_PERM, sets: dict = SETS):
    """-> (one row per feature set x target, one row per person with every score)."""
    rows, scores = [], p[["group", "sex"]].copy()
    anyone = np.zeros(len(p))  # one stratum = a plain shuffle across people
    rows.append(
        {"target": "expert", "features": "sex only", "auc": roc_auc_score(p.expert, p.male)}
    )
    for target in ("expert", "male"):
        y = p[target].to_numpy()
        for name, prefixes in sets.items():
            X = p.loc[:, p.columns.str.startswith(prefixes)].to_numpy()
            s = scores[f"{target}_{name}"] = lopo(X, y)
            auc = roc_auc_score(y, s)
            row = {
                "target": target,
                "features": name,
                "auc": auc,
                "accuracy": np.mean((s > 0) == y),
            }
            row["p_vs_chance"] = p_value(X, y, anyone, auc, n_perm)
            if target == "expert":  # the one that matters
                row["p_beyond_sex"] = p_value(X, y, p.male.to_numpy(), auc, n_perm)
            rows.append(row)
    scores["odd_one_out"] = (p.expert == 1) != (p.male == 1)  # female experts, male novices
    return pd.DataFrame(rows), scores


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--features", type=Path, default=Path("data/processed/features.csv"))
    ap.add_argument("--out", type=Path, default=Path("results/tables"))
    ap.add_argument("--perm", type=int, default=N_PERM)
    ap.add_argument("--gamma", type=Path, help="stage 9: retest with gamma_features.csv added")
    a = ap.parse_args()

    df, tag = pd.read_csv(a.features), ""
    if a.gamma:
        df, tag = df.merge(pd.read_csv(a.gamma), on=["subject", "session", "probe"]), "_gamma"
    summary, scores = evaluate(people(df), a.perm, GAMMA_SETS if a.gamma else SETS)
    a.out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(a.out / f"expertise{tag}_summary.csv", index=False)
    scores.to_csv(a.out / f"expertise{tag}_scores.csv", index_label="subject")
    print(summary.round(3).to_string(index=False))
    print("\nThe tie-breakers (sex says one thing, group another):")
    print(scores[scores.odd_one_out].filter(regex="group|sex|^expert_").round(2).to_string())


if __name__ == "__main__":
    main()
