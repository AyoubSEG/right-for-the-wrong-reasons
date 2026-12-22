# experiments/exp2_dataset_audit.py
# ============================================================
#  Experiment 2 — Dataset audit: is benign-vs-malware separation a
#  capture-environment artifact?
#
#  (a) Environment fingerprint: per-family medians of system-state
#      features — behaviour would differ across unrelated families
#      (adware vs banking trojan vs ransomware); an environment shift
#      is identical for all of them.
#  (b) Environment-Invariance Test (EIT) on every feature: IQR variant
#      (middle half of the families) and strict range variant (all
#      families); sensitivity to both thresholds; inverted indicators
#      (ATT&CK indicators that move AGAINST their expected direction).
#  (c) Single-feature depth-1 stumps (binary): one group split (legacy
#      number) AND grouped 5-fold CV × 3 seeds (the number to report).
#  (d) Feature-group ablation: all / contextual-only / indicators-only /
#      EIT-clean / EIT-clean indicators — accuracy AND semantic support.
#      The EIT-clean sets are defined on the TRAINING rows of the split
#      (the test rows never choose the variables); binary accuracy is
#      also given in grouped 5-fold CV.
# ============================================================

from common import parse_args, get_data, save_csv, save_json, banner
import numpy as np
import pandas as pd
import xgboost as xgb

from sklearn.tree import DecisionTreeClassifier
from src.preprocessing import group_split, group_kfold, feature_columns, META_COLS
from src.neural.trainer import NeuralTrainer
from src.symbolic.audit import environment_invariance_test, inverted_indicators
from src.symbolic.attck_kb import FEATURE_KB
from src.pipeline.framework import AuditPipeline, results_frame
from src.plotting import plt, save, SERIES, INK2, MUTED

FINGERPRINT = ["svcscan.nservices", "svcscan.shared_process_services", "svcscan.kernel_drivers",
               "handles.nhandles", "handles.nevent", "dlllist.ndlls", "handles.nfile",
               "handles.nmutant", "malfind.ninjections"]


def main():
    args = parse_args(__doc__)
    banner("EXPERIMENT 2 — Dataset audit (environment fingerprint)")
    df = get_data(args)
    feats = feature_columns(df)
    out = {}

    # (a) fingerprint table
    fam = df.groupby(["cls", "family"])[FINGERPRINT].median()
    save_csv(fam, "exp2_family_medians.csv")
    mal = fam.drop(index="Benign", level=0)
    ben = fam.loc["Benign"].iloc[0]
    out["n_malware_families"] = int(len(mal))
    out["nservices_family_medians_unique"] = sorted(mal["svcscan.nservices"].unique().tolist())
    out["nservices_benign_median"] = float(ben["svcscan.nservices"])

    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    for i, f in enumerate(FINGERPRINT):
        r = mal[f] / ben[f]
        ax.scatter(np.full(len(r), i) + np.random.RandomState(i).uniform(-.18, .18, len(r)), r,
                   s=22, color=SERIES[0], alpha=.75, edgecolor="white", linewidth=.6,
                   label="malware family median" if i == 0 else None)
    ax.axhline(1, color=SERIES[1], lw=2, label="benign median")
    ax.set_xticks(range(len(FINGERPRINT)), FINGERPRINT, fontsize=7.5, rotation=30, ha="right")
    ax.set_ylabel("family median ÷ benign median")
    ax.set_title("All 15 malware families sit at the same distance from benign")
    ax.legend(loc="upper left", fontsize=8)
    save(fig, "exp2_environment_fingerprint.png")

    # (b) EIT on full data (audit view)
    eit = environment_invariance_test(df[feats], df[["cls", "family"]])
    eit["kind"] = [FEATURE_KB.get(f, {}).get("kind", "contextual") for f in eit.index]
    save_csv(eit.sort_values("separability", ascending=False).round(4), "exp2_eit.csv")
    out["eit_confounded"] = sorted(eit.index[eit.confounded])
    out["eit_n_confounded"] = int(eit.confounded.sum())
    out["eit_confounded_range"] = sorted(eit.index[eit.confounded_range])
    out["eit_n_confounded_range"] = int(eit.confounded_range.sum())
    grid = [dict(min_separability=a, max_dispersion=b,
                 n_iqr=int(((eit.separability >= a) & (eit.family_dispersion <= b)).sum()),
                 n_range=int(((eit.separability >= a) & (eit.family_dispersion_range <= b)).sum()))
            for a in (0.3, 0.5, 0.7, 0.9) for b in (0.05, 0.10, 0.20, 0.30)]
    save_csv(pd.DataFrame(grid), "exp2_eit_threshold_sensitivity.csv", index=False)
    out["eit_threshold_sensitivity"] = dict(
        n_iqr_min=min(g["n_iqr"] for g in grid), n_iqr_max=max(g["n_iqr"] for g in grid),
        n_range_min=min(g["n_range"] for g in grid), n_range_max=max(g["n_range"] for g in grid))

    inv = inverted_indicators(eit, FEATURE_KB)
    save_csv(inv.round(4), "exp2_inverted_indicators.csv")
    out["n_indicators"] = int(len(inv))
    out["n_inverted_indicators"] = int(inv.inverted.sum())
    out["inverted_indicators"] = sorted(inv.index[inv.inverted])
    out["malfind_medians_benign_vs_malware"] = {
        f: [float(inv.loc[f, "benign_median"]), float(inv.loc[f, "malware_median"])]
        for f in inv.index if f.startswith("malfind.")}
    print(f"  EIT flagged: {out['eit_n_confounded']} (IQR) / {out['eit_n_confounded_range']} (range); "
          f"inverted indicators: {out['n_inverted_indicators']} of {out['n_indicators']}")

    # (c) single-feature stumps, binary, group split
    s = group_split(df, "binary")
    stumps = []
    for f in feats:
        m = xgb.XGBClassifier(n_estimators=1, max_depth=1, learning_rate=1.0, n_jobs=-1)
        m.fit(s.X_train_raw[[f]], s.y_train)
        acc = (m.predict(s.X_test_raw[[f]]) == s.y_test.values).mean()
        stumps.append(dict(feature=f, kind=FEATURE_KB.get(f, {}).get("kind"), stump_accuracy=acc))
    stumps = pd.DataFrame(stumps).sort_values("stump_accuracy", ascending=False)
    save_csv(stumps.round(4), "exp2_single_feature_stumps.csv", index=False)
    out["best_stump"] = stumps.iloc[0].to_dict()
    out["n_features_stump_ge_99"] = int((stumps.stump_accuracy >= .99).sum())
    print(stumps.head(8).to_string(index=False))

    # (c') the same stumps in grouped CV: 5 folds × 3 seeds — report THIS
    cv_acc = {f: [] for f in feats}
    for seed in ([0] if args.quick else [0, 1, 2]):
        for sp in group_kfold(df, "binary", seed=seed):
            for f in feats:
                m = DecisionTreeClassifier(max_depth=1, random_state=0).fit(sp.X_train_raw[[f]], sp.y_train)
                cv_acc[f].append((m.predict(sp.X_test_raw[[f]]) == sp.y_test.values).mean())
    scv = pd.DataFrame({"feature": feats,
                        "cv_accuracy_mean": [np.mean(cv_acc[f]) for f in feats],
                        "cv_accuracy_std": [np.std(cv_acc[f], ddof=1) for f in feats]}
                       ).sort_values("cv_accuracy_mean", ascending=False)
    save_csv(scv.round(6), "exp2_single_feature_stumps_cv.csv", index=False)   # 6 decimals: rounded again in the article
    out["best_stumps_cv"] = scv.head(5).round(6).to_dict(orient="records")
    out["n_features_stump_cv_ge_99"] = int((scv.cv_accuracy_mean >= .99).sum())
    print(scv.head(5).round(4).to_string(index=False))

    # (d) feature-group ablation with semantic support.
    # The flagged set comes from the TRAINING rows of the group split
    # (group_split uses the same seed for every task, and the benign/malware
    # training rows of 'binary' and 'multiclass' are identical).
    eit_tr = environment_invariance_test(s.X_train_raw, s.meta_train)
    flagged_tr = set(eit_tr.index[eit_tr.confounded])
    out["eit_confounded_train_only"] = sorted(flagged_tr)
    out["eit_train_vs_full_identical"] = bool(flagged_tr == set(out["eit_confounded"]))
    groups = {
        "all": feats,
        "contextual_only": [f for f in feats if FEATURE_KB[f]["kind"] == "contextual"],
        "indicators_only": [f for f in feats if FEATURE_KB[f]["kind"] == "indicator"],
        "eit_clean": [f for f in feats if f not in flagged_tr],
        "eit_clean_indicators": [f for f in feats if f not in flagged_tr
                                 and FEATURE_KB[f]["kind"] == "indicator"],
    }
    rows = []
    for gname, gf in groups.items():
        dsub = df[gf + META_COLS]
        for task in ["binary", "multiclass", "ransomware_vs_malware"]:
            sp = group_split(dsub, task)
            fw = AuditPipeline(task, "xgboost", verbose=False).fit(sp)
            met = fw.evaluate(sp.X_test, sp.y_test)
            R = results_frame(fw.explain(sp.X_test, sp.X_test_raw), sp.y_test)
            mp = R[R.pred != 0]
            rows.append(dict(feature_set=gname, n_features=len(gf), task=task,
                             accuracy=met["accuracy"], balanced_accuracy=met["balanced_accuracy"],
                             mcc=met["mcc"], mean_ssr_malicious_preds=mp.ssr.mean(),
                             pct_ungrounded_R6=(mp.rule == "R6").mean(),
                             pct_grounded_R4=(mp.rule == "R4").mean()))
            print(f"    {gname:22s} {task:22s} acc={met['accuracy']:.4f} SSR={mp.ssr.mean():.3f}")
    abl = pd.DataFrame(rows)
    save_csv(abl.round(4), "exp2_feature_group_ablation.csv", index=False)

    # binary accuracy of every feature set in grouped 5-fold CV (flags re-computed per fold)
    cv_rows = []
    for sp in group_kfold(df, "binary"):
        fl = environment_invariance_test(sp.X_train_raw, sp.meta_train)
        fl = set(fl.index[fl.confounded])
        sets = dict(groups, eit_clean=[f for f in feats if f not in fl],
                    eit_clean_indicators=[f for f in feats if f not in fl
                                          and FEATURE_KB[f]["kind"] == "indicator"])
        for gname, gf in sets.items():
            tr = NeuralTrainer("xgboost", 2, verbose=False).build().train(sp.X_train[gf], sp.y_train)
            cv_rows.append(dict(feature_set=gname, n_features=len(gf),
                                accuracy=(tr.predict(sp.X_test[gf]) == sp.y_test.values).mean()))
    acv = pd.DataFrame(cv_rows).groupby("feature_set").agg(
        n_features=("n_features", "mean"), cv_accuracy_mean=("accuracy", "mean"),
        cv_accuracy_std=("accuracy", "std")).reset_index()
    save_csv(acv.round(4), "exp2_feature_group_ablation_cv.csv", index=False)
    out["ablation_binary_cv"] = acv.round(4).to_dict(orient="records")
    print(acv.round(4).to_string(index=False))
    out["ablation"] = abl.round(4).to_dict(orient="records")
    out["feature_sets"] = {k: v for k, v in groups.items()}
    save_json(out, "exp2_summary.json")


if __name__ == "__main__":
    main()
