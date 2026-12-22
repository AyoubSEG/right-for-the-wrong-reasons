# experiments/exp7_family.py
# ============================================================
#  Experiment 7 — Can ransomware FAMILIES be identified?
#
#  (a) Supervised 5-family classification (Ako/Conti/Maze/Pysa/Shade)
#      under binary-disjoint 5-fold CV vs leaky CV vs chance.
#  (b) Knowledge-based consistency ranking (family TTP profiles vs the
#      techniques grounded for a sample): top-1 agreement with the
#      true family, and how often the evidence is insufficient/tied.
#      Profiles come from the ATT&CK Software pages (Conti, Maze, Pysa).
#      Ako and Shade have no page: they are left out of the ranking.
#  (c) Do grounded-technique profiles differ between families?
#  (d) External check of the verifier: T1055 is documented for Conti and
#      Maze, not for Pysa. Is T1055 grounded more often for the binaries
#      of the families that document it? (binary level, Fisher exact test)
#  → Expected/observed: a NEGATIVE result. The paper reports family
#    TTP-consistency, never identification.
# ============================================================

from common import parse_args, get_data, save_csv, save_json, banner
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, fisher_exact
from src.symbolic.attck_kb import RANSOMWARE_FAMILY_PROFILES

from src.config import RANSOMWARE_FAMILIES
from src.preprocessing import group_kfold, leaky_random_kfold, group_split
from src.neural.trainer import NeuralTrainer
from src.neural.evaluator import plot_confusion
from src.pipeline.framework import AuditPipeline


def cv(folds):
    accs, yt, yp = [], [], []
    for s in folds:
        tr = NeuralTrainer("xgboost", 5, verbose=False).build().train(s.X_train, s.y_train)
        p = tr.predict(s.X_test); accs.append((p == s.y_test.values).mean())
        yt.append(s.y_test.values); yp.append(p)
    return np.array(accs), np.concatenate(yt), np.concatenate(yp)


def main():
    args = parse_args(__doc__)
    banner("EXPERIMENT 7 — Ransomware family identification (negative result)")
    df = get_data(args)
    out = {}
    acc_g, yt, yp = cv(group_kfold(df, "ransomware_family"))
    acc_l, _, _ = cv(leaky_random_kfold(df, "ransomware_family"))
    rw = df[df.cls == "Ransomware"]
    out["supervised"] = dict(group_cv_acc_mean=acc_g.mean(), group_cv_acc_std=acc_g.std(ddof=1),  # sample std, as in exp1
                             leaky_cv_acc_mean=acc_l.mean(), chance=0.2,
                             majority=rw.family.value_counts(normalize=True).max())
    plot_confusion(yt, yp, RANSOMWARE_FAMILIES, "XGBoost — ransomware family (group CV)",
                   "exp7_family_confusion.png")
    print("  supervised:", {k: round(v, 4) for k, v in out["supervised"].items()})

    # (b)+(c) knowledge-based consistency on the environment-controlled model
    s = group_split(df, "ransomware_vs_malware")
    fw = AuditPipeline("ransomware_vs_malware", "xgboost", verbose=False).fit(s)
    # the ransomware tag lives on class index 1 in this task
    fw.reasoner.ransomware_index = 1
    res = fw.explain(s.X_test, s.X_test_raw)
    rows = []
    for r, fam, grp, y in zip(res, s.meta_test.family, s.meta_test.group, s.y_test.values):
        if y != 1 or r["pred"] != 1:
            continue
        fc = r["family_consistency"]
        sc = fc["scores"]
        if not sc:
            top, tie = "INSUFFICIENT", False
        else:
            best = max(sc.values()); tops = [f for f, v in sc.items() if v == best]
            top, tie = (tops[0], len(tops) > 1)
        rows.append(dict(true_family=fam, group=grp, top_family=top, tie=tie,
                         grounded=";".join(r["grounded_ttps"])))
    C = pd.DataFrame(rows)
    save_csv(C, "exp7_consistency_per_sample.csv", index=False)
    profiled = sorted(RANSOMWARE_FAMILY_PROFILES)
    Cp = C[C.true_family.isin(profiled)]              # families that HAVE an ATT&CK profile
    decided = Cp[(Cp.top_family != "INSUFFICIENT") & (~Cp.tie)]
    out["consistency"] = dict(
        profiled_families=profiled,
        n_true_ransomware_detected=len(C),
        n_with_profile=len(Cp),
        pct_insufficient_evidence=(Cp.top_family == "INSUFFICIENT").mean(),
        pct_tied_top=Cp.tie.mean(),
        top1_agreement_when_decided=(decided.true_family == decided.top_family).mean() if len(decided) else np.nan,
        chance=1 / len(profiled),
        n_decided=len(decided))

    # (d) external check: T1055 documented (Conti, Maze) vs not documented (Pysa)
    doc = [f for f in profiled if "T1055" in RANSOMWARE_FAMILY_PROFILES[f]]
    nodoc = [f for f in profiled if "T1055" not in RANSOMWARE_FAMILY_PROFILES[f]]
    has = C.assign(t1055=C.grounded.str.contains("T1055")).groupby(["true_family", "group"]).t1055.any()
    per_fam = has.groupby("true_family").agg(["sum", "count"])
    a = per_fam.reindex(doc).fillna(0).sum(); b = per_fam.reindex(nodoc).fillna(0).sum()
    table = [[int(a["sum"]), int(a["count"] - a["sum"])], [int(b["sum"]), int(b["count"] - b["sum"])]]
    odds, pval = fisher_exact(table, alternative="greater") if min(a["count"], b["count"]) > 0 else (np.nan, np.nan)
    out["external_check_T1055"] = dict(
        documented_families=doc, not_documented_families=nodoc,
        binaries_with_T1055_grounded_by_family={f: f"{int(r['sum'])}/{int(r['count'])}" for f, r in per_fam.iterrows()},
        rate_documented=float(a["sum"] / a["count"]) if a["count"] else np.nan,
        rate_not_documented=float(b["sum"] / b["count"]) if b["count"] else np.nan,
        fisher_odds_ratio=float(odds), fisher_p_one_sided=float(pval),
        note="Only one family lacks T1055 in its profile; ATT&CK pages list observed techniques, "
             "not absent ones. Read as a plausibility check, not as a validation.")
    print("  external T1055 check:", out["external_check_T1055"])
    # (c) grounded-technique profile per family
    prof = (C.assign(t=C.grounded.replace("", "none").str.split(";")).explode("t").reset_index(drop=True)
              .pipe(lambda d: pd.crosstab(d.true_family, d.t)))
    save_csv(prof, "exp7_grounded_profile_by_family.csv")
    if prof.shape[1] > 1:
        chi2, p, dof, _ = chi2_contingency(prof.values)
        out["profile_chi2"] = dict(chi2=chi2, p_value=p, dof=dof,
                                   cramers_v=np.sqrt(chi2 / (prof.values.sum() * (min(prof.shape) - 1))))
    print("  consistency:", out["consistency"])
    save_json(out, "exp7_summary.json")


if __name__ == "__main__":
    main()
