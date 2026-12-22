# experiments/grounding_mlran.py
# ============================================================
#  Are MLRan detections grounded in ATT&CK, and is the grounding right?
#
#  1  Verdicts. 5-fold stratified CV over the 4,880 runs (XGBoost); exact
#     TreeSHAP contributions (XGBoost pred_contribs) toward "ransomware";
#     the value-aware verifier (src/verifier.py) on every run predicted
#     ransomware: R4 / R5 / R6 and the composition of the evidence by
#     status (grounded, counter-semantic, identity, sandbox, provenance,
#     contextual). Two models: all features, and without the identity /
#     sandbox / provenance natures.
#  2  External validation. 18 MLRan families have an ATT&CK Software
#     page (data/attack/family_software.csv). For each run of those
#     families predicted ransomware with ≥1 accepted technique:
#        precision = |accepted ∩ documented| / |accepted|   (parent IDs)
#     compared with (a) a null where family labels are permuted among
#     these runs (1,000 permutations) and (b) the model-free set of all
#     techniques evidenced by present behaviour features.
#     Per technique: is it accepted more often for runs of families whose
#     page documents it than for the other profiled families? (Fisher)
#     Note: 34 of the 37 parent techniques of the ontology appear on at
#     least one of these 19 software pages, so "documented for some
#     ransomware" is not informative; only family-specificity is tested.
#  3  Rules only, without AI. Cuckoo's own ransomware signatures
#     (appends extensions, ransom message, shadow-copy deletion, …):
#     a run is called ransomware if any fires. Recall and false-positive
#     rate over all runs.
#
#  python experiments/grounding_mlran.py [--version RFE|MI]
# ============================================================
from common import data, fit_xgb, save_csv, save_json, banner, ROOT
import argparse
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import fisher_exact
from sklearn.model_selection import StratifiedKFold

from src.verifier import BinaryVerifier, parent

SHORTCUT = {"ENV_IDENTITY", "SANDBOX_ARTIFACT", "PROVENANCE", "ENV_CONDITIONED"}
RANSOM_SIGS = ["ransomware_appends_extensions", "ransomware_extensions", "ransomware_file_moves",
               "ransomware_message", "ransomware_shadowcopy"]


def oof_verdicts(Xs, y, onto, cols, seed=0):
    """Out-of-fold predictions, TreeSHAP and verdicts for every run."""
    v = BinaryVerifier(onto.iloc[cols])
    pred = np.zeros(len(y), int)
    parts = []
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(np.zeros(len(y)), y):
        m = fit_xgb(Xs[a][:, cols], y[a], seed=seed)
        pred[b] = m.predict(Xs[b][:, cols])
        contrib = m.get_booster().predict(xgb.DMatrix(Xs[b][:, cols]), pred_contribs=True)[:, :-1]
        r = v.reason(contrib, Xs[b][:, cols])
        r.index = b
        parts.append(r)
    R = pd.concat(parts).sort_index()
    R["pred"], R["true"] = pred, y
    return R


def precision(acc_sets, fams, doc):
    vals = [len(s & doc[f]) / len(s) for s, f in zip(acc_sets, fams) if s]
    return float(np.mean(vals)) if vals else np.nan


def run(version):
    banner(f"MLRan grounding — {version} release")
    X, Xs, y, meta, onto = data(version)
    out = {}
    sets = {"all": np.arange(X.shape[1]),
            "without_identity_sandbox_provenance": np.where(~onto.kind.isin(SHORTCUT))[0]}
    fs = pd.read_csv(ROOT / "attack" / "family_software.csv")
    st = pd.read_csv(ROOT / "attack" / "software_techniques.csv")
    doc = {f: {parent(t) for t in st[st.software.isin(g.software)].technique}
           for f, g in fs.groupby("family")}
    rows_v, rows_x, per_sample, rows_t = [], [], [], []
    for sname, cols in sets.items():
        R = oof_verdicts(Xs, y, onto, cols)
        if sname == "all":
            res_all = R
        R["family"], R["vm"] = meta.family.values, meta.vm.values
        mal = R[R.pred == 1]
        comp = mal[[c for c in R.columns if c.startswith("share_")]].mean().round(4).to_dict()
        rows_v.append(dict(version=version, feature_set=sname, n_features=len(cols),
                           oof_accuracy=float((R.pred == R.true).mean()), n_ransomware_preds=len(mal),
                           pct_R4=(mal.rule == "R4").mean(), pct_R5=(mal.rule == "R5").mean(),
                           pct_R6=(mal.rule == "R6").mean(), mean_ssr=mal.ssr.mean(),
                           pct_any_technique=(mal.n_techniques > 0).mean(), **comp))
        # external validation on profiled families
        P = mal[mal.family.isin(doc) & (mal.true == 1)]
        acc = [set(parent(t) for t in s.split(";")) if s else set() for s in P.techniques]
        fam = P.family.tolist()
        obs = precision(acc, fam, doc)
        rng = np.random.RandomState(0)
        null = np.array([precision(acc, list(rng.permutation(fam)), doc) for _ in range(1000)])
        present = BinaryVerifier(onto).present_techniques(Xs[P.index.values])
        pres = [set(parent(t) for t in s.split(";")) if s else set() for s in present]
        obs_pres = precision(pres, fam, doc)
        null_pres = np.array([precision(pres, list(rng.permutation(fam)), doc) for _ in range(1000)])
        n_dec = sum(1 for s in acc if s)
        rows_x.append(dict(version=version, feature_set=sname, n_profiled_runs=len(P),
                           n_with_accepted_technique=n_dec,
                           precision_accepted=obs, null_mean=float(null.mean()),
                           p_value=float((np.sum(null >= obs) + 1) / (len(null) + 1)),
                           precision_present_model_free=obs_pres, null_mean_present=float(null_pres.mean()),
                           p_value_present=float((np.sum(null_pres >= obs_pres) + 1) / (len(null_pres) + 1)),
                           mean_n_accepted=float(np.mean([len(s) for s in acc if s])) if n_dec else np.nan,
                           mean_n_present=float(np.mean([len(s) for s in pres if s])) if any(pres) else np.nan))
        for t in sorted(set().union(*acc)) if acc else []:
            has = np.array([t in s for s in acc])
            d = np.array([t in doc[f] for f in fam])
            if d.sum() >= 10 and (~d).sum() >= 10 and len({f for f, x in zip(fam, d) if x}) >= 2                     and len({f for f, x in zip(fam, d) if not x}) >= 2:
                odds, p = fisher_exact([[int((has & d).sum()), int((~has & d).sum())],
                                        [int((has & ~d).sum()), int((~has & ~d).sum())]], alternative="greater")
                rows_t.append(dict(version=version, feature_set=sname, technique=t,
                                   runs_documented=int(d.sum()), runs_not_documented=int((~d).sum()),
                                   accepted_rate_documented=float(has[d].mean()),
                                   accepted_rate_not_documented=float(has[~d].mean()),
                                   odds_ratio=float(odds), p_one_sided=float(p)))
        for (i, r), s in zip(P.iterrows(), acc):
            per_sample.append(dict(version=version, feature_set=sname, run=int(i), family=r.family,
                                   accepted=";".join(sorted(s)),
                                   documented_hits=";".join(sorted(s & doc[r.family])), rule=r.rule))
        print(pd.DataFrame(rows_v[-1:]).round(4).T.to_string())
        print(pd.DataFrame(rows_x[-1:]).round(4).T.to_string())
    # 3 — rules only (Cuckoo ransomware signatures)
    sig_cols = [c for c in X.columns if c.startswith("SIGNATURE:") and c.split(":", 1)[1] in RANSOM_SIGS]
    if sig_cols:
        fire = X[sig_cols].to_numpy().any(1).astype(int)
        out["rules_only"] = dict(signatures=sig_cols, recall=float(fire[y == 1].mean()),
                                 fpr=float(fire[y == 0].mean()),
                                 balanced_accuracy=float((fire[y == 1].mean() + 1 - fire[y == 0].mean()) / 2),
                                 per_signature={c: dict(ransomware=float(X[c][y == 1].mean()),
                                                        goodware=float(X[c][y == 0].mean())) for c in sig_cols})
        # does the model need the ransomware behaviour? recall on runs where it was / was not observed
        R = res_all
        silent = (y == 1) & (fire == 0)
        loud = (y == 1) & (fire == 1)
        out["rules_only"].update(
            n_ransomware_behaviour_observed=int(loud.sum()), n_ransomware_silent=int(silent.sum()),
            model_recall_behaviour_observed=float((R.pred.values[loud] == 1).mean()),
            model_recall_silent=float((R.pred.values[silent] == 1).mean()),
            mean_ssr_behaviour_observed=float(R.ssr.values[loud & (R.pred.values == 1)].mean()),
            mean_ssr_silent=float(R.ssr.values[silent & (R.pred.values == 1)].mean()),
            pct_R6_silent=float((R.rule.values[silent & (R.pred.values == 1)] == "R6").mean()),
            pct_R6_behaviour_observed=float((R.rule.values[loud & (R.pred.values == 1)] == "R6").mean()))
        print("rules only:", {k: v for k, v in out["rules_only"].items() if k != "per_signature"})
    out["per_technique"] = rows_t
    print(pd.DataFrame(rows_t).round(3).to_string(index=False))
    return pd.DataFrame(rows_v), pd.DataFrame(rows_x), pd.DataFrame(per_sample), out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="MI", choices=["RFE", "MI"])
    a = ap.parse_args()
    V, Xv, S, out = run(a.version)
    t = f"_{a.version}"
    save_csv(V.round(4), f"mlran_verdicts{t}.csv", index=False)
    save_csv(Xv.round(4), f"mlran_external_validation{t}.csv", index=False)
    save_csv(S, f"mlran_external_validation_per_run{t}.csv", index=False)
    save_csv(pd.DataFrame(out.pop("per_technique")).round(4), f"mlran_external_per_technique{t}.csv", index=False)
    save_json(out, f"mlran_rules_only{t}.json")


if __name__ == "__main__":
    main()
