# experiments/exp4_implant_control.py
# ============================================================
#  Experiment 4 — Implant SANITY CHECK of the grounding mechanism
#
#  SCOPE (do not over-claim). This is an end-to-end unit test, not an
#  external validation: the semantic implant is placed above the P99 of
#  the reference while the rule only asks for the P90, and the counter
#  implant moves in the direction the rule refuses by definition. The
#  outcome (100 % / 0 %) is therefore true by construction. It shows that
#  the pipeline does what it is specified to do and that a direction-blind
#  mapping (v3) does not. External validity is examined in exp7, where
#  grounded techniques are compared with the ATT&CK Software pages.
#
#  On the real data no model grounds its detections (exp3). Is the
#  symbolic layer simply unable to ground anything? We implant KNOWN
#  ground-truth signals into ransomware binaries (task: ransomware vs
#  other malware, same sandbox, reference = other malware):
#
#   SEMANTIC implant  (40% of ransomware binaries)
#       malfind.ninjections / protection / uniqueInjections set ABOVE
#       the reference P99 → the ATT&CK reading "more injected regions
#       = Process Injection (T1055)" is TRUE by construction.
#   COUNTER implant   (30% of ransomware binaries)
#       callbacks.ncallbacks / ngeneric set BELOW the reference P1.
#       The model will use it, but "fewer kernel callbacks" does NOT
#       mean Rootkit (T1014) — any grounding of T1014 here is FALSE.
#   NONE              (30% of ransomware binaries) — untouched.
#
#  A correct verifier grounds T1055 for SEMANTIC samples and refuses
#  T1014 for COUNTER samples; the v3 direction-blind mapping accepts both.
# ============================================================

from common import parse_args, get_data, save_csv, save_json, banner
import numpy as np
import pandas as pd

from src.preprocessing import group_split
from src.pipeline.framework import AuditPipeline, results_frame
from src.symbolic.legacy_v3 import V3_FEATURE_TO_ATTCK
from src.plotting import plt, save, SERIES

SEM = ["malfind.ninjections", "malfind.protection", "malfind.uniqueInjections"]
CNT = ["callbacks.ncallbacks", "callbacks.ngeneric"]


def implant(df, seed=0):
    rng = np.random.RandomState(seed)
    d = df.copy()
    ref = d[(d.cls != "Benign") & (d.cls != "Ransomware")]
    groups = rng.permutation(np.asarray(d.loc[d.cls == "Ransomware", "group"].unique(), dtype=object))
    n = len(groups)
    g_sem, g_cnt = set(groups[:int(.4 * n)]), set(groups[int(.4 * n):int(.7 * n)])
    d["implant"] = "none"
    d.loc[d.cls != "Ransomware", "implant"] = "n/a"
    rw = (d.cls == "Ransomware").values      # a hash can also be listed under Emotet: ransomware rows only
    m_sem, m_cnt = d.group.isin(g_sem).values & rw, d.group.isin(g_cnt).values & rw
    d.loc[m_sem, "implant"] = "semantic"; d.loc[m_cnt, "implant"] = "counter"
    for f in SEM + CNT:   # implanted values are integer counts, like the originals
        d[f] = d[f].astype(float)
    for f in SEM:
        hi = ref[f].quantile(.99)
        d.loc[m_sem, f] = np.ceil(hi + ref[f].std() * rng.uniform(.5, 1.5, m_sem.sum()))
    for f in CNT:
        lo = ref[f].quantile(.01)
        d.loc[m_cnt, f] = np.maximum(0, np.floor(lo - ref[f].std() * rng.uniform(.5, 1.5, m_cnt.sum())))
    return d


def main():
    args = parse_args(__doc__)
    banner("EXPERIMENT 4 — Implant sanity check (true by construction; see header)")
    df = get_data(args)
    rows = []
    for seed in ([0] if args.quick else [0, 1, 2]):
        d = implant(df, seed)

        s = group_split(d.drop(columns=["implant"]), "ransomware_vs_malware", seed=seed)
        # implant labels are assigned per ransomware binary → recover them via (class, group)
        grp_map = d[d.cls != "Benign"].groupby(["cls", "group"])["implant"].first()
        s.meta_test["implant"] = grp_map.loc[list(zip(s.meta_test.cls, s.meta_test.group))].values
        fw = AuditPipeline("ransomware_vs_malware", "xgboost", verbose=False).fit(s)
        res = fw.explain(s.X_test, s.X_test_raw)
        R = results_frame(res, s.y_test, s.meta_test)
        R["implant"] = s.meta_test["implant"].values
        E = fw.last_E
        fidx = {f: i for i, f in enumerate(s.feature_names)}
        for grp in ["semantic", "counter", "none"]:
            g = R[(R.implant == grp)]
            gp = g[g.pred == 1]
            ii = gp.index.values
            # Claims attributed to the IMPLANTED features only:
            #   T1055 via malfind (SEM) — true claim; T1014 via callbacks (CNT) — false claim
            v3_t1014 = v3_t1055 = v4_t1014 = v4_t1055 = 0
            for i in ii:
                top = np.argsort(-np.abs(E[i]))[:10]
                for j in top:   # v3: mapped feature in top-10 with positive SHAP, value ignored
                    f = s.feature_names[j]
                    if E[i, j] > 0 and f in SEM and "T1055" in V3_FEATURE_TO_ATTCK.get(f, []):
                        v3_t1055 += 1; break
                for j in top:
                    f = s.feature_names[j]
                    if E[i, j] > 0 and f in CNT and "T1014" in V3_FEATURE_TO_ATTCK.get(f, []):
                        v3_t1014 += 1; break
                g4 = res[i]["grounded_ttps"]
                v4_t1055 += any(f in SEM for f in g4.get("T1055", {}).get("features", []))
                v4_t1014 += any(f in CNT for f in g4.get("T1014", {}).get("features", []))
            n = max(len(gp), 1)
            rows.append(dict(
                seed=seed, implant=grp, n_test=len(g), recall=g.correct.mean(),
                mean_abs_E_semantic_feats=np.abs(E[g.index.values][:, [fidx[f] for f in SEM]]).sum(1).mean(),
                mean_abs_E_counter_feats=np.abs(E[g.index.values][:, [fidx[f] for f in CNT]]).sum(1).mean(),
                v4_T1055_grounded=v4_t1055 / n, v4_T1014_grounded=v4_t1014 / n,
                v4_any_T1014_grounded=gp.grounded_ttps.str.contains("T1014").sum() / n,
                v3_T1055_activated=v3_t1055 / n, v3_T1014_activated=v3_t1014 / n,
                pct_R4=(gp.rule == "R4").mean(), pct_R5=(gp.rule == "R5").mean(),
                pct_R6=(gp.rule == "R6").mean(), mean_ssr=gp.ssr.mean()))
        print(pd.DataFrame(rows[-3:]).round(3).to_string(index=False))
    T = pd.DataFrame(rows)
    save_csv(T.round(4), "exp4_implant_control.csv", index=False)
    agg = T.groupby("implant").mean(numeric_only=True).drop(columns="seed")
    save_csv(agg.round(4), "exp4_implant_summary.csv")

    # figure: grounding of the implanted claim, v3 vs v4
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    cats = [("semantic", "T1055", "Semantic implant\n(↑ injections → T1055: true)"),
            ("counter", "T1014", "Counter implant\n(↓ callbacks → T1014: false)"),
            ("none", "T1055", "No implant\n(T1055)")]
    x = np.arange(len(cats)); w = .36
    v3 = [agg.loc[c, f"v3_{t}_activated"] for c, t, _ in cats]
    v4 = [agg.loc[c, f"v4_{t}_grounded"] for c, t, _ in cats]
    b1 = ax.bar(x - w / 2, v3, w, color=SERIES[1], label="v3 direction-blind (activated)")
    b2 = ax.bar(x + w / 2, v4, w, color=SERIES[0], label="v4 value-aware (grounded)")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + .02, f"{b.get_height():.0%}",
                ha="center", fontsize=8)
    ax.set_xticks(x, [c[2] for c in cats], fontsize=8); ax.set_ylim(0, 1.15)
    ax.set_ylabel("share of ransomware predictions\nclaiming the technique via implanted features"); ax.legend(fontsize=8, loc="upper right")
    ax.set_title("Implant sanity check (by construction): v3 vs v4")
    save(fig, "exp4_implant_control.png")
    save_json(dict(summary=agg.round(4).to_dict(orient="index"),
                   seeds=sorted(T.seed.unique().tolist())), "exp4_summary.json")


if __name__ == "__main__":
    main()
