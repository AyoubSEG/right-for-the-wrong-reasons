# experiments/unseen_families_accuracy.py
# ============================================================
#  16 Dec 2026: plain accuracy for experiment G of audit_mlran.py
#  (unseen ransomware families, MI release, all features).
#  audit_mlran.py kept only balanced accuracy, recall and FPR for G;
#  this script repeats G with the same folds, model and seed and keeps
#  accuracy too. Its balanced accuracy must equal the one of
#  results/mlran_unseen_families_MI.csv (0.978).
#
#  Output: results/mlran_unseen_families_accuracy_MI.json
# ============================================================
from common import data, fit_xgb, metrics, save_json, banner
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold


def main():
    banner("MLRan — unseen families, plain accuracy (MI, all features)")
    X, Xs, y, meta, onto = data("MI")
    fam = meta.family.values.copy()
    rng = np.random.RandomState(0)
    groups = np.where(y == 1, fam, np.array([f"g{i}" for i in rng.randint(0, 50, len(y))]))
    rows = []
    for k, (a, b) in enumerate(GroupKFold(5).split(Xs, y, groups)):
        m = fit_xgb(Xs[a], y[a])
        rows.append(dict(fold=k, n_ransomware=int(y[b].sum()), n_goodware=int((y[b] == 0).sum()),
                         **metrics(y[b], m.predict(Xs[b]))))
    G = pd.DataFrame(rows)
    mean = G[["accuracy", "balanced_accuracy", "f1", "recall", "fpr"]].mean().to_dict()
    ref = pd.read_csv("../results/mlran_unseen_families_MI.csv").set_index("feature_set").loc["all", "balanced_accuracy"]
    assert abs(mean["balanced_accuracy"] - ref) < 5e-4, (mean["balanced_accuracy"], ref)
    print(G.round(4).to_string(index=False)); print(mean)
    save_json({"version": "MI", "feature_set": "all", "mean": mean, "folds": rows}, "mlran_unseen_families_accuracy_MI.json")


if __name__ == "__main__":
    main()
