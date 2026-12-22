# experiments/exp8_benign_config_transfer.py
# ============================================================
#  Experiment 8 — Transfer between the two benign capture configurations
#
#  The benign snapshots of CIC-MalMem-2022 fall into two groups by
#  svcscan.nservices: 395 (about 74 %) and 392 (about 25 %). The malware
#  snapshots sit mostly at 389. If the two benign groups come from two
#  capture configurations, a detector trained with only one of them
#  should misclassify the other as malware.
#
#  (a) Description: do the two benign groups also differ on variables
#      other than the service counters? (|2·AUC − 1| per variable)
#  (b) Transfer, for each direction (395 → 392 and 392 → 395),
#      over 5 seeds:
#        train = 80 % of the malware binaries (binary-disjoint)
#                + 80 % of the SEEN benign configuration
#        test  = the other 20 % of malware binaries (detection rate)
#                + the other 20 % of the seen configuration (control FPR)
#                + ALL of the unseen configuration (transfer FPR)
#      Three variable sets:
#        all          — the 52 variables (partly circular: the groups
#                       are defined by a service counter)
#        no_svcscan   — without the 6 svcscan.* variables (main result)
#        no_eit       — without the variables the environment-invariance
#                       test flags, computed on the training rows only
#
#  Benign rows with another service count (393, 394, …) are left out.
# ============================================================

from common import parse_args, get_data, save_csv, save_json, banner
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import mannwhitneyu
from sklearn.model_selection import GroupShuffleSplit

from src.config import MODELS
from src.preprocessing import feature_columns
from src.symbolic.audit import environment_invariance_test

CONFIGS = {"395": 395, "392": 392}
SEEDS = [0, 1, 2, 3, 4]


def describe_configs(df, feats):
    """Separability between the two benign groups, variable by variable."""
    ben = df[df.cls == "Benign"]
    a = ben[ben["svcscan.nservices"] == 395]
    b = ben[ben["svcscan.nservices"] == 392]
    rows = []
    for f in feats:
        u = mannwhitneyu(a[f], b[f], alternative="two-sided").statistic
        auc = u / (len(a) * len(b))
        rows.append(dict(feature=f, median_395=a[f].median(), median_392=b[f].median(),
                         separability=abs(2 * auc - 1)))
    return pd.DataFrame(rows).sort_values("separability", ascending=False), len(a), len(b)


def one_run(df, feats_all, seen, unseen, seed):
    mal = df[df.cls != "Benign"]
    ben = df[df.cls == "Benign"]
    seen_b = ben[ben["svcscan.nservices"] == CONFIGS[seen]]
    unseen_b = ben[ben["svcscan.nservices"] == CONFIGS[unseen]]

    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    m_tr, m_te = next(gss.split(mal, groups=mal["group"]))
    m_tr, m_te = mal.iloc[m_tr], mal.iloc[m_te]
    assert not set(m_tr.group) & set(m_te.group)
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(seen_b))
    cut = int(0.8 * len(seen_b))
    b_tr, b_te = seen_b.iloc[idx[:cut]], seen_b.iloc[idx[cut:]]

    train = pd.concat([m_tr, b_tr])
    y_train = (train.cls != "Benign").astype(int)

    eit = environment_invariance_test(train[feats_all], train[["cls", "family"]])
    flagged = set(eit.index[eit.confounded])
    sets = {
        "all": feats_all,
        "no_svcscan": [f for f in feats_all if not f.startswith("svcscan.")],
        "no_eit": [f for f in feats_all if f not in flagged],
    }
    params = dict(MODELS["xgboost"], random_state=seed)
    rows = []
    for name, feats in sets.items():
        m = xgb.XGBClassifier(**params)
        m.fit(train[feats], y_train)
        rows.append(dict(
            direction=f"{seen} -> {unseen}", seed=seed, features=name, n_features=len(feats),
            unseen_benign_flagged=float(m.predict(unseen_b[feats]).mean()),
            seen_benign_flagged=float(m.predict(b_te[feats]).mean()),
            malware_detected=float(m.predict(m_te[feats]).mean()),
            n_unseen_benign=len(unseen_b), n_eit_flagged=len(flagged)))
    return rows


def main():
    args = parse_args(__doc__)
    banner("EXPERIMENT 8 — Transfer between the two benign configurations")
    df = get_data(args)
    feats = feature_columns(df)

    desc, n_a, n_b = describe_configs(df, feats)
    save_csv(desc.round(4), "exp8_benign_configs.csv", index=False)
    other = desc[~desc.feature.str.startswith("svcscan.")]
    n_sep = int((other.separability >= 0.5).sum())
    print(f"  benign 395: {n_a:,} rows | benign 392: {n_b:,} rows")
    print(f"  non-svcscan variables separating the two groups (|2·AUC−1| ≥ 0.5): {n_sep}")
    print(other.head(6).round(3).to_string(index=False))

    seeds = SEEDS[:2] if args.quick else SEEDS
    rows = []
    for seen, unseen in [("395", "392"), ("392", "395")]:
        for s in seeds:
            rows += one_run(df, feats, seen, unseen, s)
    T = pd.DataFrame(rows)
    save_csv(T.round(4), "exp8_transfer_runs.csv", index=False)

    metrics = ["unseen_benign_flagged", "seen_benign_flagged", "malware_detected"]
    S = T.groupby(["direction", "features"])[metrics].agg(["mean", "std"]).round(4)
    S.columns = [f"{a}_{b}" for a, b in S.columns]
    S = S.reset_index()
    save_csv(S, "exp8_transfer_summary.csv", index=False)
    print(S.to_string(index=False))

    save_json(dict(n_benign_395=n_a, n_benign_392=n_b,
                   n_non_svcscan_separating=n_sep, seeds=seeds,
                   summary=S.to_dict(orient="records")), "exp8_summary.json")


if __name__ == "__main__":
    main()
