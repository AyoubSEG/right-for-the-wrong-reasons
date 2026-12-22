# experiments/method_audit_mlran.py
# ============================================================
#  Checks added by the audit of the method (24 Nov 2026), MLRan side.
#
#  1  External validation at the FAMILY level. grounding_mlran.py tests,
#     run by run (Fisher), whether a technique is accepted more often for
#     the families whose ATT&CK page documents it. "Documented" is a
#     property of the family, and runs of one family are not independent:
#     the test has 18 clusters, not 502 observations. Here the null
#     permutes the documented / not documented status AMONG FAMILIES
#     (exact: every way of choosing the k documenting families), for two
#     statistics: the difference of pooled acceptance rates (the figures
#     of the paper) and the difference of mean family rates.
#     Same correction for the precision of the accepted sets: the null
#     permutes the ATT&CK pages among the families (10,000 draws) instead
#     of the family labels among the runs.
#     Reads results/mlran_external_validation_per_run_<V>.csv: no model
#     is re-trained for this part.
#
#  2  Shared machine (2024-05-28). (a) exact 95 % interval of the share
#     of its goodware flagged (Clopper-Pearson); (b) recall on its
#     ransomware runs with and without machine-identity features, with a
#     control: ransomware of the other machines held out of the same
#     training set. 5 seeds.
#
#  3  Sensitivity of the verdicts to the number of inspected features
#     (top-N in {5, 10, 20, all}), 5-fold out-of-fold as in
#     grounding_mlran.py. The top-10 line must reproduce mlran_verdicts.
#
#  python experiments/method_audit_mlran.py [--version MI|RFE] [--skip-models]
# ============================================================
from common import data, fit_xgb, save_csv, save_json, banner, ROOT, RESULTS
import argparse
from itertools import combinations
from math import comb
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import beta, fisher_exact
from sklearn.model_selection import StratifiedKFold

from src.verifier import BinaryVerifier, parent

SHORTCUT = {"ENV_IDENTITY", "SANDBOX_ARTIFACT", "PROVENANCE", "ENV_CONDITIONED"}
_W = {"strong": 1.0, "medium": 0.6, "weak": 0.3}


def documented():
    fs = pd.read_csv(ROOT / "attack" / "family_software.csv")
    st = pd.read_csv(ROOT / "attack" / "software_techniques.csv")
    return {f: {parent(t) for t in st[st.software.isin(g.software)].technique} for f, g in fs.groupby("family")}


def sets_of(col):
    return [set(s.split(";")) if isinstance(s, str) and s else set() for s in col]


def precision(acc_sets, fams, doc):
    vals = [len(s & doc[f]) / len(s) for s, f in zip(acc_sets, fams) if s]
    return float(np.mean(vals)) if vals else np.nan


def precision_by_family(acc_sets, fams, doc):
    """Every family counts once: mean over families of the mean precision of its runs."""
    d = pd.DataFrame({"f": fams, "p": [len(s & doc[f]) / len(s) if s else np.nan for s, f in zip(acc_sets, fams)]})
    return float(d.dropna().groupby("f").p.mean().mean())


def page_permutation_p(acc, fam, doc, n_perm=10000, seed=0):
    """Null: the ATT&CK pages are permuted among the families (runs stay with their family).

    Two statistics: the mean precision over runs (families with many runs weigh
    more) and the mean over families (every family counts once). They can
    disagree when the families with many runs also have long ATT&CK pages.
    """
    fams = sorted(set(fam))
    obs, obs_f = precision(acc, fam, doc), precision_by_family(acc, fam, doc)
    rng = np.random.RandomState(seed)
    null, null_f = np.empty(n_perm), np.empty(n_perm)
    for b in range(n_perm):
        perm = dict(zip(fams, rng.permutation(fams)))
        d2 = {f: doc[perm[f]] for f in fams}
        null[b], null_f[b] = precision(acc, fam, d2), precision_by_family(acc, fam, d2)
    p = lambda o, n: float((np.sum(n >= o - 1e-12) + 1) / (n_perm + 1))
    return dict(precision_runs=obs, null_runs=float(null.mean()), p_runs=p(obs, null),
                precision_families=obs_f, null_families=float(null_f.mean()), p_families=p(obs_f, null_f))


def family_level(version):
    P = pd.read_csv(RESULTS / f"mlran_external_validation_per_run_{version}.csv")
    doc = documented()
    rows_t, rows_p, rows_f = [], [], []
    for sname, G in P.groupby("feature_set"):
        acc, fam = sets_of(G.accepted), G.family.tolist()
        fams = sorted(set(fam))
        n_f = pd.Series(fam).value_counts().reindex(fams)
        # precision of the accepted sets
        # size of the page against number of runs: the confound of the run-weighted statistic
        size = pd.Series({f: len(doc[f]) for f in fams})
        rows_p.append(dict(version=version, feature_set=sname, n_runs=len(G), n_families=len(fams),
                           **page_permutation_p(acc, fam, doc),
                           spearman_runs_vs_page_size=float(n_f.corr(size, method="spearman"))))
        for t in sorted(set().union(*acc)):
            has = np.array([t in s for s in acc])
            d_run = np.array([t in doc[f] for f in fam])
            D = [f for f in fams if t in doc[f]]
            if not (d_run.sum() >= 10 and (~d_run).sum() >= 10 and len(D) >= 2 and len(fams) - len(D) >= 2):
                continue
            a_f = pd.Series(has).groupby(pd.Series(fam)).sum().reindex(fams)
            rate_f = a_f / n_f

            def stats(Dset):
                m = np.array([f in Dset for f in fams])
                pooled = a_f[m].sum() / n_f[m].sum() - a_f[~m].sum() / n_f[~m].sum()
                return pooled, rate_f[m].mean() - rate_f[~m].mean()

            o_pool, o_mean = stats(set(D))
            ge_pool = ge_mean = total = 0
            for c in combinations(fams, len(D)):
                s_pool, s_mean = stats(set(c))
                ge_pool += s_pool >= o_pool - 1e-12
                ge_mean += s_mean >= o_mean - 1e-12
                total += 1
            assert total == comb(len(fams), len(D))
            odds, p_fisher = fisher_exact([[int((has & d_run).sum()), int((~has & d_run).sum())],
                                           [int((has & ~d_run).sum()), int((~has & ~d_run).sum())]],
                                          alternative="greater")
            m = np.array([f in D for f in fams])
            rows_t.append(dict(
                version=version, feature_set=sname, technique=t,
                families_documented=len(D), families_not_documented=len(fams) - len(D),
                runs_documented=int(d_run.sum()), runs_not_documented=int((~d_run).sum()),
                accepted_rate_documented=float(has[d_run].mean()),
                accepted_rate_not_documented=float(has[~d_run].mean()),
                mean_family_rate_documented=float(rate_f[m].mean()),
                mean_family_rate_not_documented=float(rate_f[~m].mean()),
                p_fisher_run_level=float(p_fisher),
                p_family_permutation_pooled=ge_pool / total,
                p_family_permutation_family_means=ge_mean / total,
                n_assignments=total))
            for f in fams:
                rows_f.append(dict(version=version, feature_set=sname, technique=t, family=f,
                                   documented=f in D, n_runs=int(n_f[f]), accepted_rate=float(rate_f[f])))
    T, Pp, F = pd.DataFrame(rows_t), pd.DataFrame(rows_p), pd.DataFrame(rows_f)
    save_csv(T.round(4), f"mlran_external_family_level_{version}.csv", index=False)
    save_csv(Pp.round(4), f"mlran_external_precision_family_level_{version}.csv", index=False)
    save_csv(F.round(4), f"mlran_external_family_rates_{version}.csv", index=False)
    print(T.drop(columns=["version", "n_assignments"]).round(4).to_string(index=False))
    print(Pp.round(4).to_string(index=False))
    return T, Pp, doc


def present_precision(version, Xs, onto, doc):
    """Model-free sets (every technique evidenced by a present behaviour feature), pages permuted."""
    P = pd.read_csv(RESULTS / f"mlran_external_validation_per_run_{version}.csv")
    G = P[P.feature_set == "all"]
    present = BinaryVerifier(onto).present_techniques(Xs[G.run.values])
    pres = [set(parent(t) for t in s.split(";")) if s else set() for s in present]
    return page_permutation_p(pres, G.family.tolist(), doc)


def shared_machine(version, Xs, y, meta, onto):
    shared = (meta.vm == "2024-05-28").values
    mp = (meta.source == "software_informer_most_popular").values
    k = onto.kind
    sets = {"all": np.ones(len(k), bool), "without_env_identity": (k != "ENV_IDENTITY").values,
            "without_identity_sandbox_provenance": (~k.isin(SHORTCUT)).values}
    rows = []
    for sname, mask in sets.items():
        cols = np.where(mask)[0]
        for seed in range(5):
            rng = np.random.RandomState(seed)
            ctrl_g = (~shared) & mp & (y == 0) & (rng.rand(len(y)) < 0.2)      # same draw as audit_mlran.py
            ctrl_r = (~shared) & (y == 1) & (rng.rand(len(y)) < 0.2)           # new: ransomware control
            train = (~shared) & (~ctrl_g) & (~ctrl_r)
            m = fit_xgb(Xs[train][:, cols], y[train], seed=seed)
            p = m.predict(Xs[:, cols])
            rows.append(dict(version=version, feature_set=sname, seed=seed,
                             shared_goodware_flagged=float(p[shared & (y == 0)].mean()),
                             n_shared_goodware_flagged=int(p[shared & (y == 0)].sum()),
                             n_shared_goodware=int((shared & (y == 0)).sum()),
                             control_goodware_flagged=float(p[ctrl_g].mean()),
                             shared_ransomware_recall=float(p[shared & (y == 1)].mean()),
                             n_shared_ransomware=int((shared & (y == 1)).sum()),
                             control_ransomware_recall=float(p[ctrl_r].mean()), n_control_ransomware=int(ctrl_r.sum())))
            print("   ", {a: (round(b, 4) if isinstance(b, float) else b) for a, b in rows[-1].items()
                          if a in ("feature_set", "seed", "shared_goodware_flagged", "shared_ransomware_recall",
                                   "control_ransomware_recall")})
    E = pd.DataFrame(rows)
    save_csv(E.round(4), f"mlran_shared_vm_with_ransomware_control_{version}.csv", index=False)
    S = E.groupby("feature_set")[["shared_goodware_flagged", "control_goodware_flagged",
                                  "shared_ransomware_recall", "control_ransomware_recall"]].agg(["mean", "std"]).round(4)
    print(S.to_string())
    n = int(E.n_shared_goodware.iloc[0])
    worst = int(E.n_shared_goodware_flagged.max())
    cp = lambda x: (float(beta.ppf(0.025, x, n - x + 1)) if x else 0.0, float(beta.ppf(0.975, x + 1, n - x)))
    return dict(n_shared_goodware=n, ci95_flagged_0_of_n=cp(0), worst_seed_flagged=worst,
                ci95_flagged_worst_seed=cp(worst),
                summary={f"{a}_{b}": v for (a, b), col in S.items() for v in [col.to_dict()]})


def topn_sensitivity(version, Xs, y, onto, seed=0):
    """Vectorised verifier: same definitions as src/verifier.py, any top-N."""
    rows = []
    sets = {"all": np.arange(Xs.shape[1]), "without_identity_sandbox_provenance": np.where(~onto.kind.isin(SHORTCUT))[0]}
    for sname, cols in sets.items():
        o = onto.iloc[cols]
        has_ttp = np.array([bool(t) and not (isinstance(t, float) and np.isnan(t)) for t in o.ttps])
        grounded_feat = (o.kind.to_numpy() == "BEHAVIOUR") & has_ttp
        solid = np.array([_W.get(s, 0) >= _W["medium"] for s in o.strength])
        acc = {n: [] for n in (5, 10, 20, None)}
        for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(np.zeros(len(y)), y):
            m = fit_xgb(Xs[a][:, cols], y[a], seed=seed)
            Xb = Xs[b][:, cols]
            pred = m.predict(Xb)
            E = m.get_booster().predict(xgb.DMatrix(Xb), pred_contribs=True)[:, :-1]
            present = np.asarray(Xb.todense()) > 0
            G = present & grounded_feat[None, :]
            for n in acc:
                if n is None:
                    mask = np.ones_like(G)
                else:
                    idx = np.argsort(-np.abs(E), axis=1)[:, :n]
                    mask = np.zeros_like(G)
                    np.put_along_axis(mask, idx, True, axis=1)
                pos = np.where((E > 0) & mask, E, 0.0)
                g = (pos * G).sum(1)
                tot = pos.sum(1)
                ssr = np.divide(g, tot, out=np.zeros_like(g), where=tot > 0)
                has_solid = ((pos > 0) & G & solid[None, :]).any(1)
                rule = np.where((ssr >= 0.5) & has_solid, "R4", np.where(ssr > 0, "R5", "R6"))
                acc[n].append(pd.DataFrame(dict(pred=pred, ssr=ssr, rule=rule)))
        for n, parts in acc.items():
            R = pd.concat(parts)
            mal = R[R.pred == 1]
            rows.append(dict(version=version, feature_set=sname, top_n=n or len(cols), n_ransomware_preds=len(mal),
                             pct_R4=(mal.rule == "R4").mean(), pct_R5=(mal.rule == "R5").mean(),
                             pct_R6=(mal.rule == "R6").mean(), mean_ssr=mal.ssr.mean(),
                             pct_ssr_ge_10=(mal.ssr >= 0.10).mean()))
            print("   ", {a: (round(v, 4) if isinstance(v, float) else v) for a, v in rows[-1].items()})
    S = pd.DataFrame(rows)
    save_csv(S.round(4), f"mlran_verdicts_topn_sensitivity_{version}.csv", index=False)
    return S.round(4).to_dict(orient="records")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="MI", choices=["RFE", "MI"])
    ap.add_argument("--skip-models", action="store_true", help="family-level tests only (no training)")
    a = ap.parse_args()
    out = {}
    banner(f"1 — external validation at the family level ({a.version})")
    T, Pp, doc = family_level(a.version)
    out["family_level_per_technique"] = T.round(4).to_dict(orient="records")
    out["precision_family_level"] = Pp.round(4).to_dict(orient="records")
    if not a.skip_models:
        X, Xs, y, meta, onto = data(a.version)
        out["precision_present_family_level"] = present_precision(a.version, Xs, onto, doc)
        print("  present sets:", out["precision_present_family_level"])
        banner("2 — shared machine: interval and ransomware control")
        out["shared_machine"] = shared_machine(a.version, Xs, y, meta, onto)
        banner("3 — sensitivity of the verdicts to top-N")
        out["topn_sensitivity"] = topn_sensitivity(a.version, Xs, y, onto)
    save_json(out, f"mlran_method_audit_{a.version}.json")


if __name__ == "__main__":
    main()
