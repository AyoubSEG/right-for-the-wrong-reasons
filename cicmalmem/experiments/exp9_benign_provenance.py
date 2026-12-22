# experiments/exp9_benign_provenance.py
# ============================================================
#  Experiment 9 — Provenance of the benign class
#
#  (a) Ratio identities. In a genuine VolMemLyzer row every "average"
#      column is a ratio of two integer counts (avg_threads × nproc is an
#      integer, nhandles ÷ avg_handles_per_proc is an integer, …).
#      We count the rows that satisfy four such identities, per class and
#      by position in the CSV.
#      Observed: 100 % of malware rows; among benign rows only the first
#      ~1,535 of the file. The remaining ~27,760 benign rows are
#      interpolations: their counts were rounded, their averages were not.
#      This is the layout an oversampler such as SMOTE produces (original
#      rows first, synthetic rows appended) and matches the statement of
#      arXiv:2602.02184 that the benign class was oversampled.
#      → check the wording of Carrier et al. (ICISSP 2022) before citing
#        "SMOTE" by name; the data shows interpolation, not which tool.
#
#  (b) Consequences. Every benign statistic of the other experiments is
#      computed on a class that is ~95 % synthetic, and a "group" split is
#      leak-free on the malware side only. We therefore repeat the key
#      measurements with the REAL benign rows only:
#        detection (group CV), best single variables, invariance test,
#        inverted indicators, transfer between the 395 / 392 groups.
# ============================================================

from common import parse_args, get_data, save_csv, save_json, banner
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import balanced_accuracy_score, matthews_corrcoef

from src.preprocessing import (feature_columns, ratio_consistent, real_only,
                               group_kfold)
from src.neural.trainer import NeuralTrainer
from src.symbolic.audit import environment_invariance_test, inverted_indicators
from src.symbolic.attck_kb import FEATURE_KB
from exp8_benign_config_transfer import one_run


def detection_cv(d, task="binary", seeds=(0, 1, 2)):
    rows = []
    for seed in seeds:
        for k, s in enumerate(group_kfold(d, task, seed=seed)):
            tr = NeuralTrainer("xgboost", len(s.class_names), verbose=False).build().train(s.X_train, s.y_train)
            p = tr.predict(s.X_test); y = s.y_test.values
            rows.append(dict(seed=seed, fold=k, accuracy=(p == y).mean(),
                             balanced_accuracy=balanced_accuracy_score(y, p),
                             mcc=matthews_corrcoef(y, p),
                             benign_fpr=float((p[y == 0] != 0).mean()),
                             malware_recall=float((p[y != 0] != 0).mean())))
    return pd.DataFrame(rows)


def stump_cv(d, feats, seeds=(0, 1, 2)):
    acc = {f: [] for f in feats}
    for seed in seeds:
        for s in group_kfold(d, "binary", seed=seed):
            for f in feats:
                m = DecisionTreeClassifier(max_depth=1, class_weight="balanced", random_state=0)
                m.fit(s.X_train_raw[[f]], s.y_train)
                acc[f].append(balanced_accuracy_score(s.y_test, m.predict(s.X_test_raw[[f]])))
    return (pd.DataFrame({"feature": list(acc), "balanced_accuracy_mean": [np.mean(v) for v in acc.values()],
                          "balanced_accuracy_std": [np.std(v, ddof=1) for v in acc.values()]})
            .sort_values("balanced_accuracy_mean", ascending=False))


def main():
    args = parse_args(__doc__)
    banner("EXPERIMENT 9 — Provenance of the benign class (real vs synthetic rows)")
    df = get_data(args)
    feats = feature_columns(df)
    out = {}

    # (a) ratio identities ------------------------------------------------
    raw = pd.read_csv(args.csv)                       # untouched file order
    okr = ratio_consistent(raw)
    isb = (raw["Class"] == "Benign").values
    ben_ok = okr[isb]
    boundary = int(np.argmin(ben_ok)) if not ben_ok.all() else int(isb.sum())
    out["ratio_identities"] = dict(
        n_rows=len(raw), n_benign=int(isb.sum()), n_malware=int((~isb).sum()),
        malware_consistent=float(okr[~isb].mean()),
        benign_consistent=float(ben_ok.mean()),
        benign_first_inconsistent_position=boundary,
        benign_consistent_before_boundary=float(ben_ok[:boundary].mean()) if boundary else np.nan,
        benign_consistent_after_boundary=float(ben_ok[boundary:].mean()) if boundary < len(ben_ok) else np.nan,
        benign_consistent_by_decile_of_file=[int(x.sum()) for x in np.array_split(ben_ok, 10)])
    ben = df[df.cls == "Benign"]
    out["benign_rows_after_dedup"] = dict(
        real=int((ben.origin == "real").sum()), synthetic=int((ben.origin == "synthetic").sum()),
        real_by_nservices=ben[ben.origin == "real"]["svcscan.nservices"].value_counts().head(6).to_dict(),
        all_by_nservices=ben["svcscan.nservices"].value_counts().head(6).to_dict())
    print("  ", out["ratio_identities"])
    print("  ", out["benign_rows_after_dedup"])

    # (b) repeat the key measurements on real benign rows only --------------
    dr = real_only(df)
    seeds = (0,) if args.quick else (0, 1, 2)
    det = []
    for name, d in (("all_rows", df), ("real_benign_only", dr)):
        for task in ("binary", "multiclass"):
            T = detection_cv(d, task, seeds)
            det.append(dict(benign=name, task=task, **{f"{c}_mean": T[c].mean() for c in T.columns[2:]},
                            **{f"{c}_std": T[c].std(ddof=1) for c in T.columns[2:]}))
            print(f"    {name:17s} {task:10s} bal.acc={T.balanced_accuracy.mean():.4f} "
                  f"benign FPR={T.benign_fpr.mean():.4f} malware recall={T.malware_recall.mean():.4f}")
    D = pd.DataFrame(det); save_csv(D.round(4), "exp9_detection_real_vs_all.csv", index=False)
    out["detection"] = D.round(4).to_dict(orient="records")

    st = stump_cv(dr, feats, seeds)
    save_csv(st.round(4), "exp9_stumps_real_benign.csv", index=False)
    out["best_stumps_real_benign"] = st.head(5).round(4).to_dict(orient="records")
    print(st.head(5).round(4).to_string(index=False))

    cmp_rows = []
    for name, d in (("all_rows", df), ("real_benign_only", dr)):
        eit = environment_invariance_test(d[feats], d[["cls", "family"]])
        inv = inverted_indicators(eit, FEATURE_KB)
        cmp_rows.append(dict(benign=name, n_benign=int((d.cls == "Benign").sum()),
                             eit_confounded_iqr=int(eit.confounded.sum()),
                             eit_confounded_range=int(eit.confounded_range.sum()),
                             n_indicators=len(inv), n_inverted=int(inv.inverted.sum()),
                             malfind_inverted=int(inv.loc[[f for f in inv.index if f.startswith("malfind.")], "inverted"].sum()),
                             confounded=sorted(eit.index[eit.confounded])))
        if name == "real_benign_only":
            save_csv(eit.round(4), "exp9_eit_real_benign.csv")
    C = pd.DataFrame(cmp_rows)
    out["audit_real_vs_all"] = C.to_dict(orient="records")
    a, b = set(cmp_rows[0]["confounded"]), set(cmp_rows[1]["confounded"])
    out["eit_flag_agreement"] = dict(both=len(a & b), only_all=sorted(a - b), only_real=sorted(b - a))
    print(C.drop(columns="confounded").to_string(index=False))

    rows = []
    for seen, unseen in [("395", "392"), ("392", "395")]:
        for s in ((0, 1) if args.quick else (0, 1, 2, 3, 4)):
            rows += one_run(dr, feats, seen, unseen, s)
    T = pd.DataFrame(rows)
    save_csv(T.round(4), "exp9_transfer_real_benign_runs.csv", index=False)
    S = T.groupby(["direction", "features"])[["unseen_benign_flagged", "seen_benign_flagged",
                                              "malware_detected", "n_unseen_benign"]].agg(["mean", "std"]).round(4)
    S.columns = [f"{x}_{y}" for x, y in S.columns]
    S = S.reset_index().drop(columns="n_unseen_benign_std")
    save_csv(S, "exp9_transfer_real_benign_summary.csv", index=False)
    out["transfer_real_benign"] = S.to_dict(orient="records")
    print(S.to_string(index=False))
    save_json(out, "exp9_summary.json")


if __name__ == "__main__":
    main()
