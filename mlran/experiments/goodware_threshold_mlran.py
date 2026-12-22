# experiments/goodware_threshold_mlran.py
# ============================================================
#  MLRan — does presence alone ground a technique?
#
#  On MLRan a present BEHAVIOUR feature mapped to a technique is
#  grounded (for a 0/1 feature the implied direction is presence),
#  with no reference threshold. On CIC-MalMem-2022 an indicator must
#  also exceed the 90th percentile of the reference class in the
#  training rows. This sensitivity analysis adds such a threshold,
#  computed on the goodware of each training fold, and looser ones:
#    - presence only (the rule of the article)
#    - rarer than the 90th percentile of goodware (the CIC-MalMem-2022
#      rule applied to a 0/1 feature: present in about < 10% of goodware)
#    - present in < 25% / < 50% of goodware
#    - more frequent in ransomware than in goodware
#  A present feature that fails the rule is COUNTER_SEMANTIC, like a
#  CIC-MalMem-2022 indicator that stays within the reference range.
#  Protocol of grounding_mlran.py: MI release, all features, 5-fold
#  stratified CV (seed 0), XGBoost, TreeSHAP, ten strongest features.
#  The accepted techniques are also compared with the ATT&CK Software
#  pages of the families (permutation null of method_audit_mlran.py).
#
#  python experiments/goodware_threshold_mlran.py
#  -> results/mlran_goodware_threshold_MI.csv, .json
# ============================================================
from common import data, fit_xgb, save_csv, save_json, banner, ROOT
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold

from src.verifier import BinaryVerifier, parent
from method_audit_mlran import page_permutation_p

RULES = {"presence": "presence only (article)",
         "q90": "rarer than the 90th percentile of goodware",
         "lt25": "present in < 25% of goodware",
         "lt50": "present in < 50% of goodware",
         "more_in_ransomware": "more frequent in ransomware than in goodware"}
# behaviour features quoted in the article as examples
EXAMPLES = ["API:NtAllocateVirtualMemory", "API:NtProtectVirtualMemory", "SIGNATURE:allocates_rwx",
            "API:NtWriteFile", "API:CreateProcessInternalW"]


class ThresholdVerifier(BinaryVerifier):
    """BinaryVerifier whose grounding also requires allowed[j] (set for each fold)."""

    def __init__(self, onto, allowed, **kw):
        super().__init__(onto, **kw)
        self.allowed = allowed

    def status(self, j, present):
        st = super().status(j, present)
        return "COUNTER_SEMANTIC" if st == "GROUNDED" and not self.allowed[j] else st


def q90_allows(k, n):
    """True when 1 exceeds the 90th percentile (linear interpolation, as pandas) of a 0/1
    column with k ones among n values."""
    pos = 0.9 * (n - 1)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, n - 1)
    v = lambda i: (i >= n - k).astype(float)
    return v(lo) + (pos - lo) * (v(hi) - v(lo)) < 1


def main(version="MI"):
    banner(f"MLRan — goodware threshold for grounding ({version} release)")
    X, Xs, y, meta, onto = data(version)
    fs = pd.read_csv(ROOT / "attack" / "family_software.csv")
    st = pd.read_csv(ROOT / "attack" / "software_techniques.csv")
    doc = {f: {parent(t) for t in st[st.software.isin(g.software)].technique} for f, g in fs.groupby("family")}
    has_t = np.array([bool(t) if isinstance(t, (list, tuple)) else not (pd.isna(t) or t == "") for t in onto.ttps])
    eligible = (onto.kind.to_numpy() == "BEHAVIOUR") & has_t

    parts = {r: [] for r in RULES}
    n_allowed = {r: [] for r in RULES}
    pred = np.zeros(len(y), int)
    for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(np.zeros(len(y)), y):
        m = fit_xgb(Xs[a], y[a], seed=0)
        pred[b] = m.predict(Xs[b])
        contrib = m.get_booster().predict(xgb.DMatrix(Xs[b]), pred_contribs=True)[:, :-1]
        g, r = a[y[a] == 0], a[y[a] == 1]
        kg = np.asarray((Xs[g] > 0).sum(axis=0)).ravel()
        kr = np.asarray((Xs[r] > 0).sum(axis=0)).ravel()
        allowed = {"presence": np.ones(X.shape[1], bool), "q90": q90_allows(kg, len(g)),
                   "lt25": kg / len(g) < 0.25, "lt50": kg / len(g) < 0.50,
                   "more_in_ransomware": kr / len(r) > kg / len(g)}
        for rule, ok in allowed.items():
            R = ThresholdVerifier(onto, ok).reason(contrib, Xs[b])
            R.index = b
            parts[rule].append(R)
            n_allowed[rule].append(int((ok & eligible).sum()))

    rows, out = [], {"n_behaviour_features": int(eligible.sum()), "rules": {}}
    for rule, label in RULES.items():
        R = pd.concat(parts[rule]).sort_index()
        R["pred"], R["true"], R["family"] = pred, y, meta.family.values
        mal = R[R.pred == 1]
        P = mal[mal.family.isin(doc) & (mal.true == 1)]
        acc = [set(parent(t) for t in s.split(";")) if s else set() for s in P.techniques]
        ext = page_permutation_p(acc, P.family.tolist(), doc, n_perm=10000)
        tech = pd.Series([t for s in acc for t in s], dtype=object).value_counts()
        row = dict(version=version, rule=rule, description=label,
                   eligible_features=float(np.mean(n_allowed[rule])), n_ransomware_preds=len(mal),
                   pct_any_technique=(mal.n_techniques > 0).mean(), pct_R4=(mal.rule == "R4").mean(),
                   pct_R5=(mal.rule == "R5").mean(), pct_R6=(mal.rule == "R6").mean(), mean_ssr=mal.ssr.mean(),
                   share_counter_semantic=mal.share_counter_semantic.mean(),
                   profiled_runs=len(P), profiled_with_technique=sum(1 for s in acc if s),
                   runs_T1055=int(tech.get("T1055", 0)), **ext)
        rows.append(row)
        out["rules"][rule] = row
    gw, rw = y == 0, y == 1
    out["examples"] = {f: dict(techniques=onto.ttps.iloc[X.columns.get_loc(f)],
                               goodware=float((Xs[gw][:, X.columns.get_loc(f)] > 0).mean()),
                               ransomware=float((Xs[rw][:, X.columns.get_loc(f)] > 0).mean()))
                       for f in EXAMPLES if f in X.columns}
    t1055 = [j for j in np.where(eligible)[0] if "T1055" in str(onto.ttps.iloc[j])]
    rate_g = np.asarray((Xs[gw][:, t1055] > 0).mean(axis=0)).ravel()
    rate_r = np.asarray((Xs[rw][:, t1055] > 0).mean(axis=0)).ravel()
    out["T1055_features"] = dict(n=len(t1055), more_frequent_in_goodware=int((rate_g > rate_r).sum()))
    T = pd.DataFrame(rows)
    print(T.drop(columns=["description"]).round(4).to_string(index=False))
    print("examples:", out["examples"])
    print("T1055 features:", out["T1055_features"])
    save_csv(T.round(4), f"mlran_goodware_threshold_{version}.csv", index=False)
    save_json(out, f"mlran_goodware_threshold_{version}.json")


if __name__ == "__main__":
    main()
