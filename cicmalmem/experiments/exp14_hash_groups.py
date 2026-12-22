# experiments/exp14_hash_groups.py
# ============================================================
#  Experiment 14 — Does the grouping key leak? (1 Dec 2026)
#
#  The group key of src/preprocessing.py is category-family-hash. Chudasama
#  et al. (arXiv:2611.01225, Table 8) report that 19 binaries of
#  CIC-MalMem-2022 are listed under TWO families (366 rows). With our key
#  each of them forms two groups, so its dumps can fall on both sides of a
#  split: "binary-disjoint" does not hold for these 19 binaries.
#
#  The key measurements are repeated with the hash alone as the key:
#    (a) detection, four tasks, 5-fold group CV, seeds 42, 0, 1, 2;
#    (b) verdicts out of fold over the five folds (seed 42);
#    (c) inverted indicators with one value per distinct binary.
#  Both keys are run with the same code and the same seeds. Nothing is
#  overwritten: results go to exp14_*.
# ============================================================

from common import parse_args, get_data, save_csv, save_json, banner
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from src.preprocessing import group_kfold, feature_columns, real_only
from src.neural.trainer import NeuralTrainer
from src.pipeline.framework import AuditPipeline, results_frame
from src.symbolic.attck_kb import FEATURE_KB
from exp13_method_audit import auc

TASKS = ["binary", "multiclass", "ransomware_vs_malware", "ransomware_family"]


def with_family_groups(df):
    """The key used before 1 Dec 2026 (src/preprocessing.py now uses the hash alone)."""
    d = df.copy()
    mal = d.cls != "Benign"
    d.loc[mal, "group"] = d.loc[mal, "Category"].str.split("-").str[:3].str.join("-")
    d.attrs = df.attrs
    return d


def shared_hashes(s):
    h = lambda m: set(m.loc[m.cls != "Benign", "group"].str.split("-").str[-1])
    return h(s.meta_train) & h(s.meta_test)


def main():
    args = parse_args(__doc__)
    banner("EXPERIMENT 14 — Grouping by hash alone")
    dh = get_data(args)
    df = with_family_groups(dh)
    mal = df[df.cls != "Benign"]
    h = mal.group.str.split("-").str[2]
    fam = mal.groupby(h).family.unique()
    two = fam[fam.map(len) > 1]
    out = dict(n_groups_family_key=int(mal.group.nunique()), n_distinct_hashes=int(h.nunique()),
               n_hashes_two_families=int(len(two)), n_rows_two_families=int(h.isin(two.index).sum()),
               family_pairs=pd.Series([" / ".join(sorted(x)) for x in two]).value_counts().to_dict())
    print(out)

    # (a) detection
    rows = []
    for key, d in [("family_key", df), ("hash_key", dh)]:
        for task in TASKS:
            for seed in (42, 0, 1, 2):
                for k, s in enumerate(group_kfold(d, task, seed=seed)):
                    m = NeuralTrainer("xgboost", len(s.class_names), verbose=False).build().train(s.X_train, s.y_train)
                    p, y = m.predict(s.X_test), s.y_test.values
                    sh = shared_hashes(s)
                    g = s.meta_test.group.str.split("-").str[-1]
                    rows.append(dict(key=key, task=task, seed=seed, fold=k, accuracy=(p == y).mean(),
                                     balanced_accuracy=balanced_accuracy_score(y, p),
                                     n_hashes_both_sides=len(sh), n_test_rows_leaking=int(g.isin(sh).sum())))
        print("  detection done:", key)
    R = pd.DataFrame(rows)
    save_csv(R.round(5), "exp14_detection.csv", index=False)
    S = R[R.seed == 42].groupby(["task", "key"]).agg(
        accuracy=("accuracy", "mean"), std=("accuracy", "std"), balanced_accuracy=("balanced_accuracy", "mean"),
        hashes_both_sides=("n_hashes_both_sides", "sum"), leaking_rows=("n_test_rows_leaking", "sum"))
    print("seed 42 (the folds of the article)\n", S.round(4).to_string())
    A = R.groupby(["task", "key"]).agg(accuracy=("accuracy", "mean"), balanced_accuracy=("balanced_accuracy", "mean"))
    print("four seeds\n", A.round(4).to_string())
    out["detection_seed42"] = S.round(5).reset_index().to_dict(orient="records")
    out["detection_four_seeds"] = A.round(5).reset_index().to_dict(orient="records")

    # (b) verdicts, out of fold
    V = []
    for key, d in [("family_key", df), ("hash_key", dh)]:
        for task in TASKS[:3]:
            parts = []
            for s in group_kfold(d, task):
                fw = AuditPipeline(task, "xgboost", verbose=False).fit(s)
                r = results_frame(fw.explain(s.X_test, s.X_test_raw), s.y_test)
                parts.append(r[r.pred != fw.ref_index])
            P = pd.concat(parts)
            r6 = [(p.rule == "R6").mean() for p in parts]
            V.append(dict(key=key, task=task, n=len(P), pct_R4=(P.rule == "R4").mean(), pct_R5=(P.rule == "R5").mean(),
                          pct_R6=(P.rule == "R6").mean(), R6_min=min(r6), R6_max=max(r6), mean_ssr=P.ssr.mean(),
                          mean_ssr_fold_max=max(p.ssr.mean() for p in parts)))
            print("  ", {a: (round(b, 4) if isinstance(b, float) else b) for a, b in V[-1].items()})
    save_csv(pd.DataFrame(V).round(5), "exp14_verdicts.csv", index=False)
    out["verdicts"] = V

    # (c) inverted indicators per distinct binary
    for key, d in [("family_key", df), ("hash_key", dh)]:
        real = real_only(d)
        feats = [f for f in feature_columns(d) if FEATURE_KB.get(f, {}).get("kind") == "indicator" and d[f].nunique() > 1]
        B = real[real.cls == "Benign"]
        M = real[real.cls != "Benign"].groupby("group")[feats].median()
        inv = [f for f in feats if (auc(M[f].to_numpy(float), B[f].to_numpy(float)) <= 0.45
                                    if FEATURE_KB[f]["direction"] == "up"
                                    else auc(M[f].to_numpy(float), B[f].to_numpy(float)) >= 0.55)]
        out[f"inverted_{key}"] = dict(n_binaries=len(M), n_indicators=len(feats), n_inverted=len(inv), features=sorted(inv))
        print("  inverted", key, len(M), len(inv), "of", len(feats))
    out["inverted_sets_identical"] = out["inverted_family_key"]["features"] == out["inverted_hash_key"]["features"]
    save_json(out, "exp14_summary.json")


if __name__ == "__main__":
    main()
