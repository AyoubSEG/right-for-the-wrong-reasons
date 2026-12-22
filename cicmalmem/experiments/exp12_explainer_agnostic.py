# experiments/exp12_explainer_agnostic.py
# ============================================================
#  Experiment 12 — Does the verdict depend on the explainer?
#
#  The verifier reads "malice evidence" (push away from the reference
#  class). Exp3 uses TreeSHAP. Here the same model and the same samples
#  are explained by two other attribution methods, and the verifier is
#  run unchanged on each:
#    saabas   path attribution of the trees (XGBoost approx_contribs;
#             Saabas 2014) — no Shapley averaging
#    lime     local linear surrogate in the manner of LIME (Ribeiro et
#             al. 2016), implemented with scikit-learn: 1,000 Gaussian
#             perturbations around the sample (standardised space),
#             exponential kernel of width 0.75·√d, weighted ridge on the
#             malice log-odds; evidence_j = coef_j · (x_j − benign median_j)
#             (the LIME package itself is not installed here)
#  Reported per explainer, on up to 400 malicious predictions per task:
#  verdict shares (R4/R5/R6), mean SSR, share with ≥1 accepted technique,
#  verdict agreement and top-10 Jaccard with TreeSHAP.
# ============================================================

from common import parse_args, get_data, save_csv, save_json, banner
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import Ridge

from src.preprocessing import group_split
from src.pipeline.framework import AuditPipeline, results_frame

N_SAMPLES = 400
N_PERTURB = 1000


def saabas(fw, X):
    b = fw.trainer.model.get_booster()
    c = b.predict(xgb.DMatrix(X.values, feature_names=list(X.columns)), pred_contribs=True, approx_contribs=True)
    c = np.asarray(c)
    if c.ndim == 2:                       # binary: (n, f+1), margin of class 1
        return c[:, :-1] if fw.ref_index == 0 else -c[:, :-1]
    return -c[:, fw.ref_index, :-1]       # multiclass: (n, C, f+1)


def lime_like(fw, X, ref_point, seed=0):
    rng = np.random.RandomState(seed)
    d = X.shape[1]
    width = 0.75 * np.sqrt(d)
    out = np.zeros(X.shape)
    for i, x in enumerate(X.values):
        Z = x + rng.normal(0, 1, (N_PERTURB, d))
        Z[0] = x
        g = fw.explainer._malice_logodds(Z)
        w = np.exp(-((Z - x) ** 2).sum(1) / width ** 2)
        coef = Ridge(alpha=1.0).fit(Z - x, g, sample_weight=w).coef_
        out[i] = coef * (x - ref_point)
    return out


def jacc(a, b):
    return len(a & b) / len(a | b) if (a | b) else 1.0


def main():
    args = parse_args(__doc__)
    banner("EXPERIMENT 12 — Explainer-agnostic verdicts (TreeSHAP vs Saabas vs LIME-style)")
    df = get_data(args)
    n_s = 100 if args.quick else N_SAMPLES
    rows, summary = [], {}
    for task in ["multiclass", "ransomware_vs_malware"]:
        s = group_split(df, task)
        fw = AuditPipeline(task, "xgboost", verbose=False).fit(s)
        proba = fw.predict_proba(s.X_test); pred = proba.argmax(1)
        mal = np.where(pred != fw.ref_index)[0]
        idx = np.sort(np.random.RandomState(0).choice(mal, min(n_s, len(mal)), replace=False))
        X, Xr = s.X_test.iloc[idx], s.X_test_raw.iloc[idx]
        ref_point = s.X_train[s.y_train.values == fw.ref_index].median().values
        E = {"treeshap": fw.explainer.malice_evidence(X), "saabas": saabas(fw, X),
             "lime_like": lime_like(fw, X, ref_point)}
        R = {k: results_frame(fw.reasoner.reason_batch(e, Xr, pred[idx], proba[idx])) for k, e in E.items()}
        top = {k: [frozenset(r[:10]) for r in np.argsort(-e, axis=1)] for k, e in E.items()}
        for k in E:
            r = R[k]
            rows.append(dict(task=task, explainer=k, n=len(r),
                             pct_R4=(r.rule == "R4").mean(), pct_R5=(r.rule == "R5").mean(),
                             pct_R6=(r.rule == "R6").mean(), mean_ssr=r.ssr.mean(),
                             pct_any_grounded=(r.n_grounded_ttps > 0).mean(),
                             verdict_agreement_with_treeshap=(r.rule.values == R["treeshap"].rule.values).mean(),
                             top10_jaccard_with_treeshap=np.mean([jacc(a, b) for a, b in zip(top[k], top["treeshap"])])))
        print(pd.DataFrame([x for x in rows if x["task"] == task]).round(3).to_string(index=False))
    T = pd.DataFrame(rows).round(4)
    save_csv(T, "exp12_explainer_agnostic.csv", index=False)
    save_json(dict(n_samples_per_task=n_s, n_perturbations=N_PERTURB, results=T.to_dict(orient="records")),
              "exp12_summary.json")


if __name__ == "__main__":
    main()
