# experiments/exp1_detection.py
# ============================================================
#  Experiment 1 — Detection performance under a leakage-free protocol
#
#  RQ1: How well can memory features detect / classify malware when
#       no binary contributes snapshots to both train and test?
#  RQ1b: How much do random (leaky) splits inflate the numbers?
#
#  Protocol : 5-fold GroupKFold over malware binaries (mean ± std)
#  Tasks    : binary, multiclass, ransomware_vs_malware (environment-
#             controlled), ransomware_family (5 families)
#  Models   : majority, logistic regression, RF, XGBoost, MLP, RBF-SVM
#             (SVM on a 5k stratified subsample)
#  Note     : The symbolic layer does not change predictions, so it
#             has no row here — its contribution is measured in exp3/4.
# ============================================================

from common import parse_args, get_data, save_csv, save_json, banner, ROOT  # noqa: F401
import time
import numpy as np
import pandas as pd

from src.config import TASK_CLASS_NAMES
from src.preprocessing import group_kfold, leaky_random_kfold
from src.neural.trainer import NeuralTrainer
from src.neural.evaluator import detection_metrics, plot_confusion, per_class_report

TASKS = ["binary", "multiclass", "ransomware_vs_malware", "ransomware_family"]
MODELS = ["majority", "logreg", "random_forest", "xgboost", "mlp", "svm"]


def run_cv(df, task, models, folds_iter, tag, collect_oof=False):
    rows, oof = [], {m: ([], []) for m in models}
    for k, split in enumerate(folds_iter):
        nc = len(split.class_names)
        for m in models:
            tr = NeuralTrainer(m, nc, verbose=False).build().train(split.X_train, split.y_train)
            t0 = time.time(); proba = tr.predict_proba(split.X_test)
            infer_ms = (time.time() - t0) / len(split.X_test) * 1e3
            pred = proba.argmax(1)
            met = detection_metrics(split.y_test, pred, proba, nc)
            rows.append(dict(task=task, protocol=tag, model=m, fold=k, train_s=tr.train_time,
                             infer_ms=infer_ms, **met))
            if collect_oof:
                oof[m][0].append(split.y_test.values); oof[m][1].append(pred)
        print(f"    [{tag}] {task} fold {k}: " +
              ", ".join(f"{r['model']}={r['accuracy']:.4f}" for r in rows[-len(models):]))
    return rows, oof


def main():
    args = parse_args(__doc__)
    t0 = banner("EXPERIMENT 1 — Detection (binary-disjoint 5-fold CV)")
    df = get_data(args)
    models = MODELS if not args.quick else ["majority", "xgboost"]
    rows, leak_rows = [], []
    for task in TASKS:
        r, oof = run_cv(df, task, models, group_kfold(df, task), "group", collect_oof=True)
        rows += r
        names = TASK_CLASS_NAMES[task]
        yt, yp = np.concatenate(oof["xgboost"][0]), np.concatenate(oof["xgboost"][1])
        plot_confusion(yt, yp, names, f"XGBoost — {task} (out-of-fold, group CV)",
                       f"exp1_cm_{task}.png")
        save_csv(per_class_report(yt, yp, names), f"exp1_per_class_{task}.csv")
        # Leakage quantification (XGBoost + RF only)
        lr, _ = run_cv(df, task, ["random_forest", "xgboost"], leaky_random_kfold(df, task), "leaky")
        leak_rows += lr

    res = pd.DataFrame(rows + leak_rows)
    save_csv(res, "exp1_detection_folds.csv", index=False)
    metrics = ["accuracy", "balanced_accuracy", "f1", "mcc", "auc_roc", "train_s", "infer_ms"]
    summ = res.groupby(["task", "protocol", "model"])[metrics].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    save_csv(summ.round(4), "exp1_detection_summary.csv")

    # leakage gap table
    piv = res[res.model.isin(["random_forest", "xgboost"])].groupby(
        ["task", "model", "protocol"])["accuracy"].mean().unstack("protocol")
    piv["inflation_pts"] = (piv["leaky"] - piv["group"]) * 100
    save_csv(piv.round(4), "exp1_leakage_gap.csv")
    print(summ[["accuracy_mean", "accuracy_std", "balanced_accuracy_mean", "mcc_mean"]].round(4).to_string())
    print(piv.round(4).to_string())
    save_json(dict(elapsed_s=time.time() - t0), "exp1_meta.json")


if __name__ == "__main__":
    main()
