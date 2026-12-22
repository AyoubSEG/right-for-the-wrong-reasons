# experiments/exp13_method_audit.py
# ============================================================
#  Experiment 13 — Robustness checks added by the audit of the method
#  (24 Nov 2026). Nothing here changes a result of exp1–exp12; it tests
#  whether three of them depend on a choice of protocol.
#
#  (a) Verdicts over the five group folds. exp3 reports the verdicts on
#      ONE binary-disjoint 80/20 split (seed 42). Here every row is
#      explained once, out of fold, by the model that did not see its
#      binary: share of R4 / R5 / R6 and mean SSR per fold, for the three
#      tasks, and the same for top-N in {5, 10, 20, all} (q = 0.90).
#
#  (b) Inverted indicators. exp2 counts an indicator as inverted when the
#      row-level AUC is beyond 0.5 ± 0.05. Rows are not independent (about
#      ten snapshots per binary; 95 % of the benign rows are synthetic).
#      Here: one value per malware binary (median of its snapshots), the
#      captured benign dumps only, and a bootstrap over binaries and dumps
#      (2,000 resamples). An indicator is "inverted beyond sampling error"
#      when its whole 95 % interval lies on the wrong side of 0.5.
#      Also: in how many of the 15 families is each indicator inverted?
#
#  (c) Negative control of the environment-invariance test. The test is
#      a screening rule, not a statistical test: it has no null
#      distribution. A control tells whether it flags features when the
#      two classes come from the SAME sandbox. Each malware category in
#      turn is the "malicious" class (its five families are the
#      environments) and the two other categories are the reference.
# ============================================================

from common import parse_args, get_data, save_csv, save_json, banner
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from src.preprocessing import group_kfold, feature_columns, real_only
from src.pipeline.framework import AuditPipeline, results_frame
from src.symbolic.reasoner import SymbolicReasoner
from src.symbolic.audit import environment_invariance_test
from src.symbolic.attck_kb import FEATURE_KB

TASKS = ["binary", "multiclass", "ransomware_vs_malware"]
TOP_NS = [5, 10, 20, None]          # None = every feature


def auc(pos, neg):
    """P(pos > neg) + 0.5 P(pos = neg)."""
    return mannwhitneyu(pos, neg, alternative="two-sided").statistic / (len(pos) * len(neg))


# ── (a) out-of-fold verdicts ─────────────────────────────────
def oof_verdicts(df):
    rows, pooled = [], {}
    for task in TASKS:
        parts = []
        for k, s in enumerate(group_kfold(df, task)):
            fw = AuditPipeline(task, "xgboost", verbose=False).fit(s)
            res = fw.explain(s.X_test, s.X_test_raw)
            E = fw.last_E
            proba = fw.predict_proba(s.X_test)
            pred = proba.argmax(1)
            rans = s.class_names.index("Ransomware") if "Ransomware" in s.class_names else None
            for top_n in TOP_NS:
                n = top_n or len(s.feature_names)
                if top_n == 10:
                    R = results_frame(res, s.y_test)
                else:
                    rs = SymbolicReasoner(s.feature_names, s.class_names, fw.ref_index, rans, top_n=n)
                    rs.fit(fw.thresholds, fw.reasoner.confounded)
                    R = results_frame(rs.reason_batch(E, s.X_test_raw, pred, proba), s.y_test)
                m = R[R.pred != fw.ref_index]
                rows.append(dict(task=task, fold=k, top_n=n, n_malicious_preds=len(m),
                                 pct_R4=(m.rule == "R4").mean(), pct_R5=(m.rule == "R5").mean(),
                                 pct_R6=(m.rule == "R6").mean(), mean_ssr=m.ssr.mean(),
                                 pct_ssr_ge_10=(m.ssr >= 0.10).mean(),
                                 pct_any_technique=(m.n_grounded_ttps > 0).mean()))
                if top_n == 10:
                    parts.append(m)
            print(f"    {task:22s} fold {k}: R6 = {rows[-3]['pct_R6']:.4f} (top-10)")
        P = pd.concat(parts)
        r6 = [(p.rule == "R6").mean() for p in parts]
        pooled[task] = dict(n=len(P), pct_R4=(P.rule == "R4").mean(), pct_R5=(P.rule == "R5").mean(),
                            pct_R6=(P.rule == "R6").mean(), mean_ssr=P.ssr.mean(),
                            pct_ssr_ge_10=(P.ssr >= 0.10).mean(),
                            pct_R6_fold_min=min(r6), pct_R6_fold_max=max(r6),
                            mean_ssr_fold_max=max(p.ssr.mean() for p in parts),
                            share_contextual=P.share_contextual.mean(), share_counter=P.share_counter.mean(),
                            share_confounded=P.share_confounded.mean(), share_grounded=P.share_grounded.mean())
    F = pd.DataFrame(rows)
    save_csv(F.round(5), "exp13_oof_verdicts_folds.csv", index=False)
    S = (F.groupby(["task", "top_n"])[["pct_R4", "pct_R5", "pct_R6", "mean_ssr", "pct_ssr_ge_10",
                                        "pct_any_technique"]]
         .agg(["mean", "std", "min", "max"]).round(5))
    S.columns = [f"{a}_{b}" for a, b in S.columns]
    save_csv(S.reset_index(), "exp13_oof_verdicts_summary.csv", index=False)
    print(S[["pct_R6_mean", "pct_R6_min", "pct_R6_max", "mean_ssr_mean", "mean_ssr_max"]].to_string())
    return dict(pooled_top10=pooled, summary=S.reset_index().to_dict(orient="records"))


# ── (b) inverted indicators: binary level, bootstrap, per family ─
def inverted_robustness(df, n_boot=2000, seed=0):
    feats = feature_columns(df)
    real = real_only(df)
    ben = real[real.cls == "Benign"]
    mal = real[real.cls != "Benign"]
    per_bin = mal.groupby("group")[feats].median()                 # one value per binary
    per_fam = mal.groupby(["family", "group"])[feats].median()     # a hash can be listed under two families
    indicators = [f for f in feats if FEATURE_KB.get(f, {}).get("kind") == "indicator"
                  and df[f].nunique() > 1]
    rng = np.random.RandomState(seed)
    B = ben[indicators].to_numpy(float)
    M = per_bin[indicators].to_numpy(float)
    boot = np.empty((n_boot, len(indicators)))
    for b in range(n_boot):
        bi = rng.randint(0, len(B), len(B))
        mi = rng.randint(0, len(M), len(M))
        for j in range(len(indicators)):
            boot[b, j] = auc(M[mi, j], B[bi, j])
    rows = []
    families = sorted(mal.family.unique())
    for j, f in enumerate(indicators):
        up = FEATURE_KB[f]["direction"] == "up"
        a = auc(M[:, j], B[:, j])
        lo, hi = np.quantile(boot[:, j], [0.025, 0.975])
        fam_auc = {fam: auc(per_fam.loc[fam][f].to_numpy(float), B[:, j])
                   for fam in families}
        wrong = [(v < 0.5) if up else (v > 0.5) for v in fam_auc.values()]
        rows.append(dict(
            feature=f, expected=FEATURE_KB[f]["direction"], auc_binary_level=a, ci_low=lo, ci_high=hi,
            inverted_margin=bool(a <= 0.45 if up else a >= 0.55),
            inverted_beyond_sampling_error=bool(hi < 0.5 if up else lo > 0.5),
            as_expected_beyond_sampling_error=bool(lo > 0.5 if up else hi < 0.5),
            n_families_wrong_side=int(sum(wrong)), n_families=len(families)))
    T = pd.DataFrame(rows).sort_values("auc_binary_level")
    save_csv(T.round(4), "exp13_inverted_indicators_bootstrap.csv", index=False)
    inv = T[T.inverted_beyond_sampling_error]
    out = dict(
        n_indicators=len(T), n_captured_benign=len(ben), n_malware_binaries=len(per_bin), n_boot=n_boot,
        n_inverted_margin=int(T.inverted_margin.sum()),
        n_inverted_beyond_sampling_error=int(T.inverted_beyond_sampling_error.sum()),
        n_as_expected_beyond_sampling_error=int(T.as_expected_beyond_sampling_error.sum()),
        n_undetermined=int((~T.inverted_beyond_sampling_error & ~T.as_expected_beyond_sampling_error).sum()),
        n_inverted_in_all_families=int((inv.n_families_wrong_side == inv.n_families).sum()),
        min_families_wrong_side_among_inverted=int(inv.n_families_wrong_side.min()) if len(inv) else None,
        inverted_margin_auc_min=float(T[T.inverted_margin & T.expected.eq("up")].auc_binary_level.min()),
        inverted_margin_auc_max=float(T[T.inverted_margin & T.expected.eq("up")].auc_binary_level.max()))
    print(T.round(3).to_string(index=False))
    print({k: v for k, v in out.items()})
    return out


# ── (c) negative control of the invariance test ──────────────
def eit_negative_control(df):
    feats = feature_columns(df)
    mal = df[df.cls != "Benign"]
    rows = []
    for cat in sorted(mal.cls.unique()):
        meta = pd.DataFrame({"cls": np.where(mal.cls.values == cat, cat, "Benign"),     # reference = other malware
                             "family": mal.family.values})
        e = environment_invariance_test(mal[feats].reset_index(drop=True), meta)
        rows.append(dict(malicious_class=cat, reference="other malware (same sandbox)",
                         n_families=int(e.n_families.iloc[0]), n_features=len(e),
                         n_flagged_iqr=int(e.confounded.sum()), n_flagged_range=int(e.confounded_range.sum()),
                         max_separability=float(e.separability.max()),
                         n_separability_ge_05=int((e.separability >= 0.5).sum())))
    # benign as reference, for comparison (the audit view of exp2)
    e = environment_invariance_test(df[feats], df[["cls", "family"]])
    rows.append(dict(malicious_class="all malware", reference="benign (other environment)",
                     n_families=int(e.n_families.iloc[0]), n_features=len(e),
                     n_flagged_iqr=int(e.confounded.sum()), n_flagged_range=int(e.confounded_range.sum()),
                     max_separability=float(e.separability.max()),
                     n_separability_ge_05=int((e.separability >= 0.5).sum())))
    T = pd.DataFrame(rows)
    save_csv(T.round(4), "exp13_eit_negative_control.csv", index=False)
    print(T.round(3).to_string(index=False))
    return T.to_dict(orient="records")


def main():
    args = parse_args(__doc__)
    banner("EXPERIMENT 13 — Robustness checks of the audit of the method")
    df = get_data(args)
    out = {}
    print("\n  (c) negative control of the invariance test")
    out["eit_negative_control"] = eit_negative_control(df)
    print("\n  (b) inverted indicators at the binary level")
    out["inverted_indicators"] = inverted_robustness(df, n_boot=300 if args.quick else 2000)
    print("\n  (a) out-of-fold verdicts over the five group folds")
    out["oof_verdicts"] = oof_verdicts(df)
    save_json(out, "exp13_summary.json")


if __name__ == "__main__":
    main()
