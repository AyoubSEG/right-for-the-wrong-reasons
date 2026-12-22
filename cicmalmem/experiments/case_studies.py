# experiments/case_studies.py
# ============================================================
#  Case studies for the paper + per-sample timing
#
#  (a) One report per ransomware family, task ransomware_vs_malware
#      (same sandbox, reference = other malware). To avoid choosing the
#      prettiest example, the sample is drawn AT RANDOM (seed 0) among
#      the correctly detected test snapshots of that family; the family's
#      verdict distribution is printed next to it so the reader can see
#      how typical it is. Plus one benign→malware report of the
#      multiclass task, drawn the same way.
#  (b) Timing: predict / SHAP / rules per sample, median of 5 runs on
#      the full multiclass test set (XGBoost) and on 200 samples (MLP).
#      Run it on an otherwise idle machine.
#
#  → results/case_studies.txt, results/case_studies_summary.json,
#    results/timing.json
# ============================================================

from common import parse_args, get_data, save_json, banner
import platform
import os
import numpy as np
import pandas as pd

from src.config import RESULTS_DIR, RANSOMWARE_FAMILIES
from src.preprocessing import group_split
from src.pipeline.framework import AuditPipeline, results_frame


def main():
    args = parse_args(__doc__)
    banner("Case studies and timing")
    df = get_data(args)
    out, summ = [], {}

    s = group_split(df, "ransomware_vs_malware")
    fw = AuditPipeline("ransomware_vs_malware", "xgboost", verbose=False).fit(s)
    res = fw.explain(s.X_test, s.X_test_raw, with_text=True)
    R = results_frame(res, s.y_test, s.meta_test)
    rng = np.random.RandomState(0)
    for fam in RANSOMWARE_FAMILIES:
        ok = np.where((R.family == fam) & (R.true == 1) & (R.pred == 1))[0]
        allf = R[(R.family == fam) & (R.true == 1)]
        if not len(ok):
            continue
        i = int(rng.choice(ok))
        dist = allf.rule.value_counts(normalize=True).round(3).to_dict()
        summ[fam] = dict(test_snapshots=len(allf), recall=float((allf.pred == 1).mean()),
                         verdicts=dist, chosen_rule=R.rule.iat[i], chosen_ssr=float(R.ssr.iat[i]),
                         chosen_group=R.group.iat[i], chosen_techniques=R.grounded_ttps.iat[i])
        out.append(f"#### {fam} — ransomware vs other malware (same sandbox)\n"
                   f"# binary {R.group.iat[i]}\n"
                   f"# family test snapshots: {len(allf)}, recall {summ[fam]['recall']:.2f}, verdicts {dist}\n"
                   + res[i]["explanation"] + "\n")

    s2 = group_split(df, "multiclass")
    fw2 = AuditPipeline("multiclass", "xgboost", verbose=False).fit(s2)
    res2 = fw2.explain(s2.X_test, s2.X_test_raw, with_text=True)
    R2 = results_frame(res2, s2.y_test, s2.meta_test)
    ok = np.where((R2.true == 2) & (R2.pred == 2))[0]
    i = int(rng.choice(ok))
    out.append(f"#### Ransomware vs benign (multiclass task) — {R2.family.iat[i]}\n# binary {R2.group.iat[i]}\n"
               + res2[i]["explanation"] + "\n")
    (RESULTS_DIR / "case_studies.txt").write_text("\n".join(out), encoding="utf-8")
    save_json(summ, "case_studies_summary.json")

    # (b) timing
    timing = {}
    t = []
    for _ in range(5):
        fw2.explain(s2.X_test, s2.X_test_raw); t.append(fw2.timing)
    timing["xgboost_multiclass"] = {k: float(np.median([x[k] for x in t])) for k in ("predict_ms", "shap_ms", "reasoning_ms")}
    timing["xgboost_multiclass"]["n_samples"] = len(s2.X_test)
    fw3 = AuditPipeline("multiclass", "mlp", verbose=False).fit(s2)
    sub = np.random.RandomState(0).choice(len(s2.X_test), 200, replace=False)
    t = []
    for _ in range(3):
        fw3.explain(s2.X_test.iloc[sub], s2.X_test_raw.iloc[sub]); t.append(fw3.timing)
    timing["mlp_multiclass"] = {k: float(np.median([x[k] for x in t])) for k in ("predict_ms", "shap_ms", "reasoning_ms")}
    timing["mlp_multiclass"]["n_samples"] = 200
    timing["machine"] = dict(platform=platform.platform(), processor=platform.processor(), cpu_count=os.cpu_count())
    print(timing)
    save_json(timing, "timing.json")


if __name__ == "__main__":
    main()
