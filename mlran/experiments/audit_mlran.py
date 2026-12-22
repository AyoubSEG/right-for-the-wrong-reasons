# experiments/audit_mlran.py
# ============================================================
#  Knowledge-guided audit of MLRan (ransomware vs goodware, Cuckoo,
#  Windows 7), with both releases: RFE (483 features) and MI (24,162).
#
#  A  Description: classes by reconstructed capture VM, source, file type.
#  B  Authors' split (3,905 / 975): XGBoost, random forest, logistic
#     regression — the published figure is 98.7 % accuracy.
#  C  Feature natures (ontology): train/test on the authors' split with
#     one nature only, or without a nature. Natures: behaviour, contextual,
#     machine identity, sandbox artefact, provenance (installers).
#  D  Single variables: best decision stumps; file type alone; the
#     .exe-only subset (both classes as executables).
#  E  Capture machine: the 2024-05-28 VM is the only one that ran both
#     classes (52 goodware, 617 ransomware). Train on every run captured
#     elsewhere, test on that VM: are its goodware flagged as ransomware?
#     Control: goodware from the same download category ('most_popular')
#     captured elsewhere, held out with the same training set. 5 seeds.
#  F  Time: train on first submission ≤ 2019, test ≥ 2020.
#  G  Unseen ransomware families: 5-fold GroupKFold over families.
#
#  python experiments/audit_mlran.py [--version RFE|MI|both]
# ============================================================
from common import data, fit_xgb, metrics, save_csv, save_json, banner
import argparse
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.tree import DecisionTreeClassifier

NATURES = ["BEHAVIOUR", "CONTEXTUAL", "ENV_IDENTITY", "SANDBOX_ARTIFACT", "PROVENANCE", "STATIC_CAPABILITY"]
SHORTCUT = {"ENV_IDENTITY", "SANDBOX_ARTIFACT", "PROVENANCE", "ENV_CONDITIONED"}


def feature_sets(onto):
    k = onto.kind
    sets = {"all": np.ones(len(k), bool)}
    for n in NATURES:
        if (k == n).any():
            sets[f"only_{n.lower()}"] = (k == n).values
            sets[f"without_{n.lower()}"] = (k != n).values
    sets["without_identity_sandbox_provenance"] = (~k.isin(SHORTCUT)).values
    sets["behaviour_and_capability"] = k.isin(["BEHAVIOUR", "STATIC_CAPABILITY"]).values
    return sets


def run(version, out):
    banner(f"MLRan audit — {version} release")
    t0 = time.time()
    X, Xs, y, meta, onto = data(version)
    tr = (meta.authors_split == "train").values
    te = ~tr
    res = {"n_runs": len(y), "n_features": X.shape[1], "kinds": onto.kind.value_counts().to_dict()}

    # A — description
    res["vm_by_class"] = pd.crosstab(meta.vm, y).to_dict()
    res["extension_by_class"] = pd.crosstab(meta.extension, y).to_dict()
    res["source_by_vm"] = pd.crosstab(meta.source, meta.vm).to_dict()
    vec = pd.util.hash_pandas_object(X, index=False)
    res["identical_vectors_train_test"] = int(vec[te].isin(set(vec[tr])).sum())

    # B — authors' split
    rowsB = []
    models = {"xgboost": lambda: None,
              "random_forest": lambda: RandomForestClassifier(300, n_jobs=-1, random_state=0),
              "logreg": lambda: LogisticRegression(max_iter=3000, C=1.0)}
    for name, mk in models.items():
        m = fit_xgb(Xs[tr], y[tr]) if name == "xgboost" else mk().fit(Xs[tr], y[tr])
        rowsB.append(dict(version=version, model=name, **metrics(y[te], m.predict(Xs[te]))))
    print(pd.DataFrame(rowsB).round(4).to_string(index=False))

    # C — natures
    rowsC = []
    for sname, mask in feature_sets(onto).items():
        cols = np.where(mask)[0]
        m = fit_xgb(Xs[tr][:, cols], y[tr])
        rowsC.append(dict(version=version, feature_set=sname, n_features=len(cols),
                          **metrics(y[te], m.predict(Xs[te][:, cols]))))
    C = pd.DataFrame(rowsC)
    print(C[["feature_set", "n_features", "balanced_accuracy", "fpr", "recall"]].round(4).to_string(index=False))

    # D — single variables, file type, exe-only
    Xd = X.to_numpy()
    prev1, prev0 = Xd[tr & (y == 1)].mean(0), Xd[tr & (y == 0)].mean(0)
    cand = np.argsort(-np.abs(prev1 - prev0))[:300]          # pre-screen on training rows only
    rowsD = []
    for j in cand:
        st = DecisionTreeClassifier(max_depth=1).fit(Xd[tr][:, [j]], y[tr])
        p = st.predict(Xd[te][:, [j]])
        rowsD.append(dict(version=version, feature=X.columns[j], kind=onto.kind.iat[j],
                          prevalence_goodware=prev0[j], prevalence_ransomware=prev1[j],
                          **metrics(y[te], p)))
    D = pd.DataFrame(rowsD).sort_values("balanced_accuracy", ascending=False).head(25)
    print(D[["feature", "kind", "balanced_accuracy"]].head(8).round(4).to_string(index=False))
    ext = pd.get_dummies(meta.extension).to_numpy(float)
    st = DecisionTreeClassifier(max_depth=3).fit(ext[tr], y[tr])
    res["file_type_only"] = metrics(y[te], st.predict(ext[te]))
    exe = (meta.extension == "exe").values
    m = fit_xgb(Xs[tr & exe], y[tr & exe])
    res["exe_only_subset"] = dict(n_train=int((tr & exe).sum()), n_test=int((te & exe).sum()),
                                  **metrics(y[te & exe], m.predict(Xs[te & exe])))

    # E — the shared VM
    shared = (meta.vm == "2024-05-28").values
    mp = (meta.source == "software_informer_most_popular").values
    rowsE = []
    sets = feature_sets(onto)
    for sname in ["all", "without_env_identity", "without_identity_sandbox_provenance", "only_behaviour"]:
        if sname not in sets:
            continue
        cols = np.where(sets[sname])[0]
        for seed in range(5):
            rng = np.random.RandomState(seed)
            ctrl = (~shared) & mp & (y == 0) & (rng.rand(len(y)) < 0.2)   # held-out control goodware
            train = (~shared) & (~ctrl)
            m = fit_xgb(Xs[train][:, cols], y[train], seed=seed)
            p = m.predict(Xs[:, cols])
            rowsE.append(dict(version=version, feature_set=sname, seed=seed,
                              shared_vm_goodware_flagged=float(p[shared & (y == 0)].mean()),
                              shared_vm_ransomware_recall=float(p[shared & (y == 1)].mean()),
                              control_goodware_flagged=float(p[ctrl].mean()),
                              n_shared_goodware=int((shared & (y == 0)).sum()), n_control=int(ctrl.sum())))
    E = pd.DataFrame(rowsE)
    Es = E.groupby("feature_set")[["shared_vm_goodware_flagged", "control_goodware_flagged",
                                   "shared_vm_ransomware_recall"]].agg(["mean", "std"]).round(4)
    print(Es.to_string())

    # F — time
    yr = meta.year.values
    rowsF = []
    for sname in ["all", "without_identity_sandbox_provenance", "only_behaviour"]:
        if sname not in sets:
            continue
        cols = np.where(sets[sname])[0]
        trn, tst = yr <= 2019, yr >= 2020
        m = fit_xgb(Xs[trn][:, cols], y[trn])
        rowsF.append(dict(version=version, feature_set=sname, n_train=int(trn.sum()), n_test=int(tst.sum()),
                          **metrics(y[tst], m.predict(Xs[tst][:, cols]))))
    F = pd.DataFrame(rowsF)
    print(F[["feature_set", "balanced_accuracy", "fpr", "recall"]].round(4).to_string(index=False))

    # G — unseen families (goodware assigned to folds at random)
    fam = meta.family.values.copy()
    rng = np.random.RandomState(0)
    groups = np.where(y == 1, fam, np.array([f"g{i}" for i in rng.randint(0, 50, len(y))]))
    rowsG = []
    for sname in ["all", "without_identity_sandbox_provenance", "only_behaviour"]:
        if sname not in sets:
            continue
        cols = np.where(sets[sname])[0]
        for k, (a, b) in enumerate(GroupKFold(5).split(Xs, y, groups)):
            m = fit_xgb(Xs[a][:, cols], y[a])
            rowsG.append(dict(version=version, feature_set=sname, fold=k, **metrics(y[b], m.predict(Xs[b][:, cols]))))
    G = pd.DataFrame(rowsG).groupby(["version", "feature_set"])[["accuracy", "balanced_accuracy", "recall", "fpr"]].mean().reset_index()
    print(G.round(4).to_string(index=False))

    out["B"].append(pd.DataFrame(rowsB)); out["C"].append(C); out["D"].append(D)
    out["E"].append(E); out["F"].append(F); out["G"].append(G)
    res["elapsed_min"] = (time.time() - t0) / 60
    out["summary"][version] = res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="both", choices=["RFE", "MI", "both"])
    a = ap.parse_args()
    out = {k: [] for k in "BCDEFG"}; out["summary"] = {}
    for v in (["RFE", "MI"] if a.version == "both" else [a.version]):
        run(v, out)
    tag = "" if a.version == "both" else f"_{a.version}"
    for k, name in [("B", "authors_split"), ("C", "natures"), ("D", "single_variables"),
                    ("E", "shared_vm_runs"), ("F", "temporal"), ("G", "unseen_families")]:
        save_csv(pd.concat(out[k]).round(4), f"mlran_{name}{tag}.csv", index=False)
    E = pd.concat(out["E"])
    save_csv(E.groupby(["version", "feature_set"])[["shared_vm_goodware_flagged", "control_goodware_flagged",
                                                    "shared_vm_ransomware_recall"]].agg(["mean", "std"]).round(4),
             f"mlran_shared_vm_summary{tag}.csv")
    save_json(out["summary"], f"mlran_audit_summary{tag}.json")


if __name__ == "__main__":
    main()
