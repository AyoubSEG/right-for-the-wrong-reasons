# experiments/exp15_benign_sessions.py
# ============================================================
#  Experiment 15 — Session structure of the captured benign dumps
#  (added 9 Dec 2026, revision of the article, point R9-1)
#
#  The captured benign rows of CIC-MalMem-2022 carry no identifier, and
#  every other experiment treats each benign row as its own group. Yet
#  rows that are close in the file are often near-identical: for most
#  captured benign rows, the nearest row in feature space lies a few rows
#  away in the file, which suggests consecutive snapshots of one session.
#  Near-identical benign snapshots can then fall on both sides of a split.
#
#  (a) Diagnostic. For each captured benign row, is its nearest row
#      (standardised features) within k rows of it in the file? Same,
#      inside each capture configuration (395 / 392 services). Share of
#      nearest neighbours that fall in the same block of B consecutive rows.
#  (b) Detection on the captured benign rows only (exp9): binary task,
#      group CV, with consecutive blocks of B captured benign rows as
#      groups (B = 1 reproduces exp9).
#  (c) Controls of check C5 (exp9 / exp8): the held-out dumps of the
#      configuration seen in training are drawn by blocks of B consecutive
#      rows of that configuration instead of row by row (B = 1 ~ exp9).
#
#  Nothing else is re-run; results go to results/exp15_*.
#
#    python experiments/exp15_benign_sessions.py
# ============================================================

from common import parse_args, get_data, save_csv, save_json, banner
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import pairwise_distances

from src.config import MODELS
from src.preprocessing import feature_columns, real_only
from src.symbolic.audit import environment_invariance_test
from exp9_benign_provenance import detection_cv
from exp8_benign_config_transfer import CONFIGS

BLOCKS_DETECTION = (1, 10, 20, 50)
BLOCKS_CONTROL = (1, 10, 20, 50)


def captured_benign(dr):
    return dr[dr.cls == "Benign"].sort_values("raw_index")


def standardised(X):
    X = np.asarray(X, dtype=float)
    sd = X.std(0)
    return (X - X.mean(0)) / np.where(sd > 0, sd, 1)


def diagnostic(dr, feats):
    b = captured_benign(dr)
    out = {}
    for name, sub in [("all_captured", b)] + [(f"config_{g}", b[b["svcscan.nservices"] == v])
                                              for g, v in CONFIGS.items()]:
        X = standardised(sub[feats].values)
        D = pairwise_distances(X)
        np.fill_diagonal(D, np.inf)
        nn = D.argmin(1)
        gap = np.abs(nn - np.arange(len(X)))          # distance in the (sub-)file order
        rng = np.random.RandomState(0)
        i, j = rng.randint(0, len(X), 20000), rng.randint(0, len(X), 20000)
        m = i != j
        res = dict(n=len(X),
                   nn_within_1=float((gap <= 1).mean()), nn_within_10=float((gap <= 10).mean()),
                   chance_within_10=float(min(1.0, 20 / (len(X) - 1))),
                   median_dist_consecutive=float(np.median(np.linalg.norm(X[1:] - X[:-1], axis=1))),
                   median_dist_random=float(np.median(np.linalg.norm(X[i[m]] - X[j[m]], axis=1))),
                   share_near_duplicate=float((D.min(1) < 0.05).mean()))
        for B in (5, 10, 20, 50, 100):
            blk = np.arange(len(X)) // B
            res[f"nn_same_block_{B}"] = float((blk[nn] == blk).mean())
        out[name] = res
        print(f"  {name:14s} n={len(X):5d}  NN within 1 row {res['nn_within_1']:.3f}, within 10 rows "
              f"{res['nn_within_10']:.3f} (chance {res['chance_within_10']:.3f}); NN in same block of 20: "
              f"{res['nn_same_block_20']:.3f}")
    return out


def with_benign_blocks(dr, B):
    """Copy of the frame where captured benign rows are grouped by blocks of B consecutive rows."""
    d = dr.copy()
    b = captured_benign(d)
    block = {idx: f"benign_block_{k // B}" for k, idx in enumerate(b.index)}
    d.loc[b.index, "group"] = [block[i] for i in b.index]
    return d


def control_run(dr, feats_all, seen, unseen, seed, B):
    """As exp8.one_run, but the held-out seen-configuration dumps are drawn by blocks."""
    mal = dr[dr.cls != "Benign"]
    ben = captured_benign(dr)
    seen_b = ben[ben["svcscan.nservices"] == CONFIGS[seen]]
    unseen_b = ben[ben["svcscan.nservices"] == CONFIGS[unseen]]
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    m_tr, m_te = next(gss.split(mal, groups=mal["group"]))
    m_tr, m_te = mal.iloc[m_tr], mal.iloc[m_te]
    blocks = np.arange(len(seen_b)) // B                 # seen_b is in file order
    b_tr, b_te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
                      .split(seen_b, groups=blocks))
    b_tr, b_te = seen_b.iloc[b_tr], seen_b.iloc[b_te]
    train = pd.concat([m_tr, b_tr])
    y_train = (train.cls != "Benign").astype(int)
    eit = environment_invariance_test(train[feats_all], train[["cls", "family"]])
    flagged = set(eit.index[eit.confounded])
    sets = {"all": feats_all,
            "no_svcscan": [f for f in feats_all if not f.startswith("svcscan.")],
            "no_eit": [f for f in feats_all if f not in flagged]}
    rows = []
    for name, feats in sets.items():
        m = xgb.XGBClassifier(**dict(MODELS["xgboost"], random_state=seed))
        m.fit(train[feats], y_train)
        rows.append(dict(direction=f"{seen} -> {unseen}", block=B, seed=seed, features=name,
                         seen_benign_flagged=float(m.predict(b_te[feats]).mean()),
                         unseen_benign_flagged=float(m.predict(unseen_b[feats]).mean()),
                         malware_detected=float(m.predict(m_te[feats]).mean()),
                         n_seen_test=len(b_te)))
    return rows


def main():
    args = parse_args(__doc__)
    banner("EXPERIMENT 15 — Session structure of the captured benign dumps")
    df = get_data(args)
    feats = feature_columns(df)
    dr = real_only(df)
    out = {}

    print("\n(a) nearest neighbours in the file order")
    out["diagnostic"] = diagnostic(dr, feats)

    print("\n(b) detection on captured benign rows, benign grouped by blocks")
    seeds = (0,) if args.quick else (0, 1, 2)
    det = []
    for B in BLOCKS_DETECTION:
        T = detection_cv(with_benign_blocks(dr, B), "binary", seeds)
        det.append(dict(block=B, **{f"{c}_mean": T[c].mean() for c in T.columns[2:]},
                        **{f"{c}_std": T[c].std(ddof=1) for c in T.columns[2:]}))
        print(f"    block {B:3d}: bal.acc={T.balanced_accuracy.mean():.4f}  benign FPR={T.benign_fpr.mean():.4f} "
              f"(sd {T.benign_fpr.std(ddof=1):.4f})  malware recall={T.malware_recall.mean():.4f}")
    D = pd.DataFrame(det)
    save_csv(D.round(5), "exp15_detection_benign_blocks.csv", index=False)
    out["detection"] = D.round(5).to_dict(orient="records")

    print("\n(c) controls of C5, held-out seen dumps drawn by blocks")
    rows = []
    for B in BLOCKS_CONTROL:
        for seen, unseen in [("395", "392"), ("392", "395")]:
            for s in ((0, 1) if args.quick else (0, 1, 2, 3, 4)):
                rows += control_run(dr, feats, seen, unseen, s, B)
    T = pd.DataFrame(rows)
    save_csv(T.round(4), "exp15_c5_controls_runs.csv", index=False)
    S = (T.groupby(["direction", "features", "block"])[["seen_benign_flagged", "unseen_benign_flagged", "malware_detected"]]
         .agg(["mean", "std"]).round(4))
    S.columns = [f"{x}_{y}" for x, y in S.columns]
    S = S.reset_index()
    save_csv(S, "exp15_c5_controls_summary.csv", index=False)
    out["c5_controls"] = S.to_dict(orient="records")
    print(S.to_string(index=False))
    save_json(out, "exp15_summary.json")


if __name__ == "__main__":
    main()
