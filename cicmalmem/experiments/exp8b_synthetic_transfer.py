# experiments/exp8b_synthetic_transfer.py
# ============================================================
#  Experiment 8b — Why do the synthetic rows hide the transfer effect?
#
#  On the captured benign dumps, a detector trained with the 392-service
#  group flags about half of the 395-service dumps as malicious (exp9).
#  With the synthetic rows in training, it flags only about 1 % (exp8).
#  Two explanations are tested here:
#
#  (a) MIXING — the interpolations of one group look like the other group.
#      A classifier trained on the captured dumps to tell the two
#      configurations apart (46 non-svcscan features, 5-fold out-of-fold
#      accuracy reported) is applied to the synthetic rows of each group.
#  (b) WEIGHT — the synthetic rows only make the benign class larger.
#      392 -> 395 transfer, scored on the captured 395 dumps, with four
#      benign training sets of the seen group:
#         real               the captured 392 dumps only
#         real duplicated    the same dumps repeated to the size of real + synthetic
#         real weighted      the same dumps, class-balanced sample weights
#         real + synthetic   captured and synthetic 392 rows
#      Malware training rows: 80 % of the binaries (GroupShuffleSplit), as exp8.
#
#  Output: results/exp8b_synthetic_transfer.json
# ============================================================

from common import parse_args, get_data, save_json, banner
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import GroupShuffleSplit, cross_val_predict

from src.config import MODELS
from src.preprocessing import feature_columns

SEEDS = [0, 1, 2, 3, 4]


def main():
    args = parse_args(__doc__)
    banner("EXPERIMENT 8b — Synthetic rows and the transfer between benign configurations")
    df = get_data(args)
    feats = feature_columns(df)
    ben, mal = df[df.cls == "Benign"], df[df.cls != "Benign"]
    g395 = ben[ben["svcscan.nservices"] == 395]
    g392 = ben[ben["svcscan.nservices"] == 392]
    r395, r392 = g395[g395.origin == "real"], g392[g392.origin == "real"]
    s395, s392 = g395[g395.origin == "synthetic"], g392[g392.origin == "synthetic"]
    print(f"  395: {len(r395)} captured, {len(s395)} synthetic | 392: {len(r392)} captured, {len(s392)} synthetic")

    # (a) mixing
    nos = [f for f in feats if not f.startswith("svcscan.")]
    real = pd.concat([r395, r392])
    y = (real["svcscan.nservices"] == 392).astype(int).values
    clf = xgb.XGBClassifier(**dict(MODELS["xgboost"], random_state=0))
    oof = cross_val_predict(clf, real[nos], y, cv=5, method="predict_proba")[:, 1]
    clf.fit(real[nos], y)
    mixing = dict(n_features=len(nos), oof_accuracy_captured=float(((oof > .5) == y).mean()),
                  synthetic_395_as_392=float((clf.predict_proba(s395[nos])[:, 1] > .5).mean()),
                  synthetic_392_as_395=float((clf.predict_proba(s392[nos])[:, 1] <= .5).mean()),
                  n_synthetic_395=len(s395), n_synthetic_392=len(s392))
    print(f"  (a) {mixing}")

    # (b) weight
    seeds = SEEDS[:2] if args.quick else SEEDS
    rows = []
    for seed in seeds:
        m_tr, _ = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed).split(mal, groups=mal["group"]))
        M = mal.iloc[m_tr]
        rng = np.random.RandomState(seed)
        b_real = r392.iloc[rng.permutation(len(r392))[: int(.8 * len(r392))]]
        b_all = g392.iloc[rng.permutation(len(g392))[: int(.8 * len(g392))]]
        rep = int(round(len(b_all) / len(b_real)))
        variants = {"real": (b_real, False), "real_duplicated": (pd.concat([b_real] * rep), False),
                    "real_weighted": (b_real, True), "real_and_synthetic": (b_all, False)}
        for name, (B, weighted) in variants.items():
            T = pd.concat([M, B])
            yt = (T.cls != "Benign").astype(int).values
            sw = np.where(yt == 0, (yt == 1).sum() / (yt == 0).sum(), 1.0) if weighted else None
            m = xgb.XGBClassifier(**dict(MODELS["xgboost"], random_state=seed)).fit(T[feats], yt, sample_weight=sw)
            rows.append(dict(seed=seed, variant=name, benign_train_rows=len(B), duplication=rep if name == "real_duplicated" else 1,
                             flagged_captured_395=float(m.predict(r395[feats]).mean()),
                             flagged_synthetic_395=float(m.predict(s395[feats]).mean())))
    R = pd.DataFrame(rows)
    S = R.groupby("variant", sort=False).agg(benign_train_rows=("benign_train_rows", "first"),
                                             duplication=("duplication", "first"),
                                             flagged_captured_395_mean=("flagged_captured_395", "mean"),
                                             flagged_captured_395_std=("flagged_captured_395", "std"),
                                             flagged_synthetic_395_mean=("flagged_synthetic_395", "mean")).reset_index()
    print(S.round(4).to_string(index=False))
    save_json(dict(seeds=seeds, mixing=mixing, weight=S.to_dict(orient="records"), runs=R.to_dict(orient="records")),
              "exp8b_synthetic_transfer.json")


if __name__ == "__main__":
    main()
