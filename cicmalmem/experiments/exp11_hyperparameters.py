# experiments/exp11_hyperparameters.py
# ============================================================
#  Experiment 11 — Do the default XGBoost settings bias the results?
#
#  Nested, binary-disjoint cross-validation:
#    outer loop  the same 5 folds as exp1 (seed 42)
#    inner loop  3-fold GroupKFold on the TRAINING binaries of each
#                outer fold; the grid point with the best mean inner
#                balanced accuracy is refitted on the whole outer training
#                part and scored once on the outer test fold.
#  Grid: max_depth {4, 6, 8} × n_estimators {200, 400} × learning_rate
#  {0.05, 0.1} (12 points; subsample / colsample stay at 0.8).
#  The test folds never take part in the choice.
#
#  Reported per task: default vs tuned outer accuracy and balanced
#  accuracy, and the grid points chosen. The binary task is included
#  although it is saturated, to show that no setting changes it.
# ============================================================

from common import parse_args, get_data, save_csv, save_json, banner
import itertools
import time
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold

from src.config import MODELS, RANDOM_STATE
from src.preprocessing import group_kfold

TASKS = ["binary", "multiclass", "ransomware_vs_malware", "ransomware_family"]
GRID = [dict(max_depth=d, n_estimators=n, learning_rate=lr)
        for d, n, lr in itertools.product([4, 6, 8], [200, 400], [0.05, 0.1])]


def model(nc, **kw):
    p = dict(MODELS["xgboost"]); p.update(kw)
    if nc == 2:
        p.update(objective="binary:logistic", eval_metric="logloss")
    else:
        p.update(objective="multi:softprob", num_class=nc, eval_metric="mlogloss")
    return xgb.XGBClassifier(**p)


def inner_choice(X, y, groups, nc, seed):
    rng = np.random.RandomState(seed)
    uniq = pd.unique(groups)
    perm = dict(zip(uniq, rng.permutation(len(uniq))))
    g = pd.Series(groups).map(perm).values
    folds = list(GroupKFold(n_splits=3).split(X, y, groups=g))
    scores = []
    for pt in GRID:
        s = []
        for tr, va in folds:
            m = model(nc, **pt).fit(X.iloc[tr], y.iloc[tr])
            s.append(balanced_accuracy_score(y.iloc[va], m.predict(X.iloc[va])))
        scores.append(np.mean(s))
    best = int(np.argmax(scores))
    return GRID[best], float(scores[best]), scores


def main():
    args = parse_args(__doc__)
    banner("EXPERIMENT 11 — Nested hyper-parameter selection (XGBoost)")
    df = get_data(args)
    rows, t0 = [], time.time()
    tasks = ["multiclass"] if args.quick else TASKS
    for task in tasks:
        for k, s in enumerate(group_kfold(df, task)):
            nc = len(s.class_names)
            best, inner, _ = inner_choice(s.X_train, s.y_train, s.meta_train.group.values, nc, RANDOM_STATE + k)
            y = s.y_test.values
            p_def = model(nc).fit(s.X_train, s.y_train).predict(s.X_test)
            p_tun = model(nc, **best).fit(s.X_train, s.y_train).predict(s.X_test)
            rows.append(dict(task=task, fold=k, **{f"chosen_{a}": v for a, v in best.items()},
                             inner_balanced_accuracy=inner,
                             default_accuracy=(p_def == y).mean(), tuned_accuracy=(p_tun == y).mean(),
                             default_balanced_accuracy=balanced_accuracy_score(y, p_def),
                             tuned_balanced_accuracy=balanced_accuracy_score(y, p_tun)))
            r = rows[-1]
            print(f"    {task:22s} fold {k}: chosen {best} | bal.acc default {r['default_balanced_accuracy']:.4f} "
                  f"→ tuned {r['tuned_balanced_accuracy']:.4f}  ({(time.time() - t0) / 60:.1f} min)")
    T = pd.DataFrame(rows)
    save_csv(T.round(4), "exp11_hyperparameters_folds.csv", index=False)
    m = ["default_accuracy", "tuned_accuracy", "default_balanced_accuracy", "tuned_balanced_accuracy"]
    S = T.groupby("task")[m].agg(["mean", "std"]).round(4)
    S.columns = [f"{a}_{b}" for a, b in S.columns]
    S["gain_balanced_accuracy_pts"] = ((S.tuned_balanced_accuracy_mean - S.default_balanced_accuracy_mean) * 100).round(2)
    S = S.reset_index()
    save_csv(S, "exp11_hyperparameters_summary.csv", index=False)
    chosen = T.groupby("task").apply(lambda g: g[[c for c in T.columns if c.startswith("chosen_")]]
                                     .astype(str).agg(" / ".join, axis=1).value_counts().to_dict()).to_dict()
    print(S.to_string(index=False))
    save_json(dict(grid=GRID, summary=S.to_dict(orient="records"), chosen=chosen,
                   elapsed_min=(time.time() - t0) / 60), "exp11_summary.json")


if __name__ == "__main__":
    main()
