# experiments/exp3_grounding.py
# ============================================================
#  Experiment 3 — Are detections grounded in ATT&CK-consistent
#  behavioural evidence?
#
#  RQ3a: verdict distribution (R1–R6) and semantic support (SSR) per
#        true class, for binary / multiclass / ransomware_vs_malware
#  RQ3b: v3 (direction-blind) vs v4 (value-aware): how many v3 TTP
#        activations and ransomware "confirmations" were invalid?
#  RQ3c: sensitivity to the reference quantile q and top-N
#  RQ3d: are symbolic flags informative about model errors?
#        — R2 is compared with a plain confidence threshold flagging the
#          same number of samples (does the symbolic flag add anything?)
#  RQ3e: model-agnostic check with an MLP (permutation SHAP)
#  RQ3f: "ratification": what the knowledge base alone would conclude
#        without the environment audit (EIT off), with the corrected KB
#        and with the earlier, wrong "fewer services → T1489" entry
#  + per-sample timing and example reports
# ============================================================

from common import parse_args, get_data, save_csv, save_json, banner
import numpy as np
import pandas as pd

from src.config import TASK_CLASS_NAMES, CLASS_NAMES_MULTICLASS
from src.preprocessing import group_split
from src.pipeline.framework import AuditPipeline, results_frame
from src.symbolic.audit import reference_thresholds
from sklearn.metrics import roc_auc_score
from src.symbolic.reasoner import SymbolicReasoner, GROUNDED
from src.symbolic.attck_kb import NAIVE_KB_OVERRIDES
from src.symbolic.legacy_v3 import (V3_FEATURE_TO_ATTCK, V3_RANSOMWARE_CORE_TTPS,
                                    V3_RANSOMWARE_TTP_THRESHOLD)
from src.plotting import plt, save, SERIES, INK2

RULES = ["R1", "R2", "R3", "R4", "R5", "R6"]
# fixed categorical slots; green (slot 6) is skipped so "ungrounded" never reads as "good"
RULE_COLORS = dict(zip(RULES, [SERIES[0], SERIES[1], SERIES[2], SERIES[3], SERIES[4], SERIES[6]]))
RULE_NAMES = {"R1": "R1 ref-consistent", "R2": "R2 review (possible FN)", "R3": "R3 ref, low conf.",
              "R4": "R4 grounded", "R5": "R5 partially grounded", "R6": "R6 ungrounded"}


def v3_activations(fw, split, top_n=10):
    """Re-create v3 behaviour: predicted-class SHAP, sign-aware but
    value-blind mapping with the v3 feature→TTP table."""
    X = split.X_test
    sv = fw.explainer.raw_shap(X)
    pred = fw.predict(X)
    n, nf = X.shape
    if sv.ndim == 3:
        phi = sv[np.arange(n), :, pred]             # predicted-class SHAP
    else:                                            # binary margin of class 1
        phi = np.where(pred[:, None] == 1, sv, -sv)
    feats = split.feature_names
    E4 = fw.last_E
    rows = []
    for i in range(n):
        if pred[i] == fw.ref_index:
            continue
        top = np.argsort(-np.abs(phi[i]))[:top_n]
        acts, statuses = set(), []
        for j in top:
            if phi[i, j] <= 0:
                continue
            ttps = V3_FEATURE_TO_ATTCK.get(feats[j], [])
            if not ttps:
                continue
            acts.update(t.split(".")[0] for t in ttps)
            st = fw.reasoner._status(feats[j], float(split.X_test_raw.iat[i, j]))
            statuses.append(st if E4[i, j] > 0 else "NOT_MALICE_EVIDENCE")
        core = acts & set(V3_RANSOMWARE_CORE_TTPS)
        rows.append(dict(i=i, pred=int(pred[i]), true=int(split.y_test.iat[i]),
                         v3_n_ttps=len(acts), v3_n_core=len(core),
                         v3_ransomware_confirmed=len(core) >= V3_RANSOMWARE_TTP_THRESHOLD,
                         v3_activations=len(statuses),
                         v3_valid_activations=sum(s == GROUNDED for s in statuses)))
    return pd.DataFrame(rows)


def verdict_plot(tables, fname):
    fig, axes = plt.subplots(1, len(tables), figsize=(4.2 * len(tables), 3.4), squeeze=False)
    for ax, (title, ct) in zip(axes[0], tables.items()):
        left = np.zeros(len(ct))
        for k, r in enumerate(RULES):
            v = ct[r].values if r in ct else np.zeros(len(ct))
            ax.barh(range(len(ct)), v, left=left, color=RULE_COLORS[r], height=.62,
                    edgecolor="white", linewidth=1.5, label=RULE_NAMES[r])
            for y, (l, w) in enumerate(zip(left, v)):
                if w >= .08:
                    ax.text(l + w / 2, y, f"{w:.0%}", ha="center", va="center", fontsize=7, color="white")
            left += v
        ax.set_yticks(range(len(ct)), ct.index); ax.set_xlim(0, 1)
        ax.set_xlabel("share of test samples (by true class)"); ax.set_title(title)
        ax.grid(axis="y", visible=False)
    axes[0][0].legend(ncol=3, fontsize=7, loc="upper left", bbox_to_anchor=(0, -0.25))
    return save(fig, fname)


def main():
    args = parse_args(__doc__)
    banner("EXPERIMENT 3 — Semantic grounding of detections")
    df = get_data(args)
    summary, ct_plot, reports = {}, {}, []

    fws = {}
    for task in ["binary", "multiclass", "ransomware_vs_malware"]:
        s = group_split(df, task)
        fw = AuditPipeline(task, "xgboost", verbose=False).fit(s)
        res = fw.explain(s.X_test, s.X_test_raw, with_text=True)
        names = TASK_CLASS_NAMES[task]
        R = results_frame(res, s.y_test, s.meta_test)
        R["true_class"] = R.true.map(dict(enumerate(names)))
        save_csv(R, f"exp3_per_sample_{task}.csv", index=False)
        ct = pd.crosstab(R.true_class, R.rule, normalize="index").reindex(columns=RULES, fill_value=0)
        ct = ct.reindex(names)
        ct_plot[task] = ct
        mal = R[R.pred != fw.ref_index]
        comp = mal[["share_grounded", "share_confounded", "share_counter", "share_contextual"]].mean()
        tsum = dict(
            n_test=len(R), timing_ms=fw.timing,
            verdicts_by_true_class=ct.round(4).to_dict(orient="index"),
            mean_ssr_by_true_class=R.groupby("true_class").ssr.mean().round(4).to_dict(),
            malicious_preds=dict(n=len(mal), mean_ssr=mal.ssr.mean(),
                                 pct_R4=(mal.rule == "R4").mean(), pct_R5=(mal.rule == "R5").mean(),
                                 pct_R6=(mal.rule == "R6").mean(),
                                 evidence_composition=comp.round(4).to_dict()),
            grounded_ttp_counts=mal.grounded_ttps.replace("", np.nan).dropna()
                                   .str.split(";").explode().value_counts().to_dict(),
            confounded_features=sorted(fw.reasoner.confounded),
        )
        if "Ransomware" in names:
            ri = names.index("Ransomware")
            tsum["ransomware_tag_on_ransomware_preds"] = (
                R[R.pred == ri].ransomware_tag.value_counts(normalize=True).round(4).to_dict())

        # RQ3d — flags vs errors
        err = R.groupby("rule").apply(lambda g: pd.Series(dict(n=len(g), error_rate=1 - g.correct.mean())))
        tsum["error_rate_by_rule"] = err.round(4).to_dict(orient="index")
        ref = R[R.pred == fw.ref_index]
        if len(ref):
            fn = ~ref.correct
            r2 = ref.rule == "R2"
            tsum["fn_guard"] = dict(
                n_ref_preds=len(ref), n_false_negatives=int(fn.sum()),
                R2_flagged=int(r2.sum()),
                R2_precision=float((fn & r2).sum() / max(r2.sum(), 1)),
                R2_recall=float((fn & r2).sum() / max(fn.sum(), 1)),
                base_error_rate=float(fn.mean()))
            # baseline: flag the SAME number of reference predictions, taking the
            # least confident ones — a symbolic flag is useful only if it beats this
            k = int(r2.sum())
            low = pd.Series(False, index=ref.index)
            if k:
                low.loc[ref.confidence.nsmallest(k).index] = True
            two = fn.nunique() == 2
            tsum["fn_guard"].update(
                conf_baseline_precision=float((fn & low).sum() / max(k, 1)),
                conf_baseline_recall=float((fn & low).sum() / max(fn.sum(), 1)),
                auc_error_from_low_confidence=float(roc_auc_score(fn, -ref.confidence)) if two else np.nan,
                auc_error_from_malice_ratio=float(roc_auc_score(fn, ref.malice_ratio)) if two else np.nan)
        summary[task] = tsum
        fws[task] = (fw, s, R)

        # example reports: first sample of each rule
        for rule in RULES:
            idx = np.where(R.rule.values == rule)[0]
            if len(idx):
                i = idx[0]
                reports.append(f"### task={task}  true={R.true_class.iat[i]}  rule={rule}\n"
                               + res[i]["explanation"] + "\n")
        print(f"  {task}: R6 share on malicious preds = {(mal.rule == 'R6').mean():.3f}, "
              f"mean SSR = {mal.ssr.mean():.3f}")

    verdict_plot({"Multiclass (reference = benign)": ct_plot["multiclass"],
                  "Ransomware vs other malware (same sandbox)": ct_plot["ransomware_vs_malware"]},
                 "exp3_verdicts.png")
    with open(__import__("src.config", fromlist=["x"]).RESULTS_DIR / "exp3_example_reports.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(reports))

    # RQ3b — v3 vs v4 on the multiclass model
    fw, s, R = fws["multiclass"]
    V3 = v3_activations(fw, s)
    rans = V3[(V3.true == 2) & (V3.pred == 2)]
    summary["v3_vs_v4"] = dict(
        malicious_preds=len(V3),
        v3_pct_with_any_ttp=float((V3.v3_n_ttps > 0).mean()),
        v3_total_activations=int(V3.v3_activations.sum()),
        v3_valid_activation_rate=float(V3.v3_valid_activations.sum() / max(V3.v3_activations.sum(), 1)),
        v3_ransomware_confirmed_on_true_ransomware=float(rans.v3_ransomware_confirmed.mean()),
        v4_R4_on_true_ransomware=float((R[(R.true == 2) & (R.pred == 2)].rule == "R4").mean()),
        v4_any_grounded_on_true_ransomware=float((R[(R.true == 2) & (R.pred == 2)].n_grounded_ttps > 0).mean()),
    )
    save_csv(V3, "exp3_v3_activations.csv", index=False)
    print("  v3 vs v4:", {k: round(v, 4) if isinstance(v, float) else v for k, v in summary["v3_vs_v4"].items()})

    # RQ3c — sensitivity (reuse model + evidence)
    E, proba = fw.last_E, fw.predict_proba(s.X_test)
    pred = proba.argmax(1)
    ref_rows = s.X_train_raw[s.y_train.values == 0]
    sens = []
    for q in [0.5, 0.75, 0.9, 0.95]:
        th = reference_thresholds(ref_rows, q_up=q, q_dn=1 - q)
        for top_n in [5, 10, 20, 52]:
            for eit_on in [True, False]:
                rs = SymbolicReasoner(s.feature_names, s.class_names, 0, 2, top_n=top_n)
                rs.fit(th, fw.reasoner.confounded if eit_on else set())
                Rq = results_frame(rs.reason_batch(E, s.X_test_raw, pred, proba), s.y_test)
                m = Rq[Rq.pred != 0]
                sens.append(dict(q=q, top_n=top_n, eit=eit_on, mean_ssr=m.ssr.mean(),
                                 pct_R6=(m.rule == "R6").mean(), pct_R4=(m.rule == "R4").mean(),
                                 pct_any_grounded=(m.n_grounded_ttps > 0).mean()))
    sens = pd.DataFrame(sens)
    save_csv(sens.round(4), "exp3_sensitivity.csv", index=False)
    summary["sensitivity_range"] = dict(
        mean_ssr_min=sens.mean_ssr.min(), mean_ssr_max=sens.mean_ssr.max(),
        pct_R6_min=sens.pct_R6.min(), pct_R6_max=sens.pct_R6.max(),
        max_ssr_setting=sens.loc[sens.mean_ssr.idxmax()].to_dict())
    hm = sens[sens.eit].pivot(index="q", columns="top_n", values="mean_ssr")
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    im = ax.imshow(hm.values, cmap="Blues", vmin=0, vmax=max(0.2, hm.values.max()))
    ax.set_xticks(range(hm.shape[1]), hm.columns); ax.set_yticks(range(hm.shape[0]), hm.index)
    for (a, b), v in np.ndenumerate(hm.values):
        ax.text(b, a, f"{v:.3f}", ha="center", va="center", fontsize=8, color=INK2)
    ax.set_xlabel("top-N evidence features"); ax.set_ylabel("reference quantile q")
    ax.set_title("Mean semantic support (malicious predictions)"); ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=.046)
    save(fig, "exp3_sensitivity.png")

    # RQ3f — ratification: knowledge base alone vs knowledge base + environment audit
    rat = []
    for kb_name, ov in [("corrected", None), ("naive_nservices_T1489", NAIVE_KB_OVERRIDES)]:
        for eit_on in [True, False]:
            rs = SymbolicReasoner(s.feature_names, s.class_names, 0, 2, kb_overrides=ov)
            rs.fit(fw.thresholds, fw.reasoner.confounded if eit_on else set())
            Rq = results_frame(rs.reason_batch(E, s.X_test_raw, pred, proba), s.y_test)
            m = Rq[Rq.pred != 0]
            ttp = m.grounded_ttps.replace("", np.nan).dropna().str.split(";").explode().value_counts()
            rat.append(dict(kb=kb_name, environment_audit=eit_on, n=len(m), mean_ssr=m.ssr.mean(),
                            pct_any_grounded=(m.n_grounded_ttps > 0).mean(),
                            pct_R4=(m.rule == "R4").mean(), pct_R6=(m.rule == "R6").mean(),
                            pct_T1489_grounded=m.grounded_ttps.str.contains("T1489").mean(),
                            top_technique=ttp.index[0] if len(ttp) else "",
                            top_technique_share=float(ttp.iloc[0] / len(m)) if len(ttp) else 0.0))
    rat = pd.DataFrame(rat)
    save_csv(rat.round(4), "exp3_ratification.csv", index=False)
    summary["ratification"] = rat.round(4).to_dict(orient="records")
    print(rat.round(4).to_string(index=False))

    # RQ3e — model-agnostic check (MLP + permutation SHAP)
    n_sub = 150 if args.quick else 400
    rng = np.random.RandomState(0)
    idx = np.concatenate([rng.choice(np.where(s.y_test.values == c)[0], n_sub // 4, replace=False)
                          for c in range(4)])
    fw_mlp = AuditPipeline("multiclass", "mlp", verbose=False).fit(s)
    Rm = results_frame(fw_mlp.explain(s.X_test.iloc[idx], s.X_test_raw.iloc[idx]), s.y_test.iloc[idx])
    Rx = R.iloc[idx]
    summary["model_agnostic_mlp"] = dict(
        n=len(idx), mlp_accuracy_subset=float(Rm.correct.mean()),
        mlp_mal_pred_mean_ssr=float(Rm[Rm.pred != 0].ssr.mean()),
        mlp_mal_pred_pct_R6=float((Rm[Rm.pred != 0].rule == "R6").mean()),
        xgb_mal_pred_mean_ssr=float(Rx[Rx.pred != 0].ssr.mean()),
        xgb_mal_pred_pct_R6=float((Rx[Rx.pred != 0].rule == "R6").mean()),
        mlp_timing_ms=fw_mlp.timing)
    print("  MLP check:", summary["model_agnostic_mlp"])
    save_json(summary, "exp3_summary.json")


if __name__ == "__main__":
    main()
