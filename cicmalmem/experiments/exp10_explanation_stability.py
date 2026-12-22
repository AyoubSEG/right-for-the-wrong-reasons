# experiments/exp10_explanation_stability.py
# ============================================================
#  Experiment 10 — Stability of the explanations
#
#  (a) Across re-trained models. Same binary-disjoint split, 5 XGBoost
#      models that differ only by their random seed (row and column
#      subsampling). For every test sample that ALL five models call
#      malicious, each pair of models is compared on:
#        top-k evidence features (Jaccard, k = 5 and 10)
#        verdict (same rule R4/R5/R6?)
#        accepted ATT&CK techniques (Jaccard of the grounded sets)
#  (b) Under a small input perturbation. One model, Gaussian noise of
#      σ = 0.05 and 0.10 feature standard deviations added to the test
#      rows; same three comparisons between the clean and noisy sample.
#      (Noise on integer counters is not a realistic change of a memory
#       dump: read it as a smoothness check of the explanation.)
#
#  Tasks: multiclass (reference = benign) and ransomware_vs_malware
#  (same sandbox — the only task where techniques are regularly accepted).
#
#  Reading the technique Jaccard: two empty sets count as agreement (1).
#  On the multiclass task almost every set is empty, so the figure is
#  also given for the samples where at least one model accepts a technique.
# ============================================================

from common import parse_args, get_data, save_csv, save_json, banner
from itertools import combinations
import numpy as np
import pandas as pd

from src.preprocessing import group_split
from src.pipeline.framework import AuditPipeline

SEEDS = [0, 1, 2, 3, 4]
KS = [5, 10]
SIGMAS = [0.05, 0.10]


def describe(fw, X, X_raw):
    """Per-sample explanation summary: prediction, rule, techniques, top-k features."""
    res = fw.explain(X, X_raw)
    E = fw.last_E
    order = np.argsort(-E, axis=1)                      # strongest push toward malicious first
    return dict(pred=np.array([r["pred"] for r in res]),
                rule=np.array([r["rule"] for r in res]),
                ttps=[frozenset(r["grounded_ttps"]) for r in res],
                top={k: [frozenset(row[:k]) for row in order] for k in KS})


def jacc(a, b):
    u = len(a | b)
    return 1.0 if u == 0 else len(a & b) / u


def compare(A, B, idx):
    """Mean agreement between two explanation summaries on the samples idx."""
    out = {f"top{k}_jaccard": float(np.mean([jacc(A["top"][k][i], B["top"][k][i]) for i in idx])) for k in KS}
    out["same_verdict"] = float(np.mean(A["rule"][idx] == B["rule"][idx]))
    out["technique_jaccard"] = float(np.mean([jacc(A["ttps"][i], B["ttps"][i]) for i in idx]))
    ne = [i for i in idx if A["ttps"][i] or B["ttps"][i]]
    out["n_nonempty"] = len(ne)
    out["technique_jaccard_nonempty"] = float(np.mean([jacc(A["ttps"][i], B["ttps"][i]) for i in ne])) if ne else np.nan
    return out


def main():
    args = parse_args(__doc__)
    banner("EXPERIMENT 10 — Stability of the explanations (seeds, perturbation)")
    df = get_data(args)
    seeds = SEEDS[:3] if args.quick else SEEDS
    rows_seed, rows_noise, summary = [], [], {}
    for task in ["multiclass", "ransomware_vs_malware"]:
        s = group_split(df, task)
        n_feat = len(s.feature_names)
        D, acc, fws = {}, {}, {}
        for sd in seeds:
            fw = AuditPipeline(task, "xgboost", verbose=False, seed=sd).fit(s)
            D[sd] = describe(fw, s.X_test, s.X_test_raw)
            acc[sd] = float((D[sd]["pred"] == s.y_test.values).mean())
            fws[sd] = fw
        preds = np.stack([D[sd]["pred"] for sd in seeds])
        same_pred = (preds == preds[0]).all(0)
        mal_all = np.where((preds != fws[seeds[0]].ref_index).all(0))[0]   # malicious for every model
        for a, b in combinations(seeds, 2):
            rows_seed.append(dict(task=task, seed_a=a, seed_b=b, n=len(mal_all), **compare(D[a], D[b], mal_all)))
        rules = np.stack([D[sd]["rule"][mal_all] for sd in seeds])
        P = pd.DataFrame([r for r in rows_seed if r["task"] == task])
        chance = {f"top{k}_jaccard_chance": float(np.mean([jacc(frozenset(np.random.RandomState(i).choice(n_feat, k, replace=False)),
                                                                frozenset(np.random.RandomState(10_000 + i).choice(n_feat, k, replace=False)))
                                                           for i in range(2000)])) for k in KS}
        summary[task] = dict(
            n_test=len(s.y_test), seeds=seeds, accuracy_by_seed=acc,
            same_prediction_all_seeds=float(same_pred.mean()),
            n_malicious_for_all_seeds=int(len(mal_all)),
            same_verdict_all_seeds=float((rules == rules[0]).all(0).mean()),
            # share of each verdict among each model's own malicious predictions
            verdicts_by_seed={sd: pd.Series(D[sd]["rule"][D[sd]["pred"] != fws[sd].ref_index])
                              .value_counts(normalize=True).round(4).to_dict() for sd in seeds},
            pairwise_mean={c: float(P[c].mean()) for c in P.columns[4:]},
            pairwise_std={c: float(P[c].std(ddof=1)) for c in P.columns[4:] if c != "n_nonempty"},
            **chance)
        print(f"  {task}: " + ", ".join(f"{k}={v:.3f}" for k, v in summary[task]["pairwise_mean"].items()))

        # (b) perturbation, first model
        fw, base = fws[seeds[0]], D[seeds[0]]
        mal = np.where(base["pred"] != fw.ref_index)[0]
        rng = np.random.RandomState(0)
        for sig in SIGMAS:
            Xn = s.X_test + rng.normal(0, sig, s.X_test.shape)
            Xnr = pd.DataFrame(s.scaler.inverse_transform(Xn), columns=s.feature_names)
            N = describe(fw, Xn, Xnr)
            rows_noise.append(dict(task=task, sigma=sig, n=len(mal),
                                   same_prediction=float((N["pred"][mal] == base["pred"][mal]).mean()),
                                   **compare(base, N, mal)))
        print(pd.DataFrame([r for r in rows_noise if r["task"] == task]).round(3).to_string(index=False))

    save_csv(pd.DataFrame(rows_seed).round(4), "exp10_stability_seed_pairs.csv", index=False)
    N = pd.DataFrame(rows_noise).round(4)
    save_csv(N, "exp10_stability_perturbation.csv", index=False)
    summary["perturbation"] = N.to_dict(orient="records")
    save_json(summary, "exp10_summary.json")


if __name__ == "__main__":
    main()
