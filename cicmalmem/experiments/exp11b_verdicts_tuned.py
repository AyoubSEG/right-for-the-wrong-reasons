# experiments/exp11b_verdicts_tuned.py
# ============================================================
#  Experiment 11b — Do the verifier's verdicts change with tuned XGBoost?
#
#  Reads the grid point chosen most often by exp11 for each task, refits
#  the model with it on the default group split, and compares the verdict
#  shares of the malicious predictions with those of the default model.
#  Needs results/exp11_summary.json.
# ============================================================

from common import parse_args, get_data, save_csv, banner
import json
import pandas as pd

import src.config as C
from src.config import RESULTS_DIR
from src.preprocessing import group_split
from src.pipeline.framework import AuditPipeline, results_frame


def main():
    args = parse_args(__doc__)
    banner("EXPERIMENT 11b — Verdicts with default vs tuned XGBoost")
    chosen = json.loads((RESULTS_DIR / "exp11_summary.json").read_text(encoding="utf-8"))["chosen"]
    df = get_data(args)
    rows = []
    for task in ["multiclass", "ransomware_vs_malware"]:
        d, n, lr = max(chosen[task].items(), key=lambda kv: kv[1])[0].split(" / ")
        tuned = dict(max_depth=int(d), n_estimators=int(n), learning_rate=float(lr))
        s = group_split(df, task)
        for name, kw in [("default", {}), ("tuned", tuned)]:
            base = dict(C.MODELS["xgboost"])
            C.MODELS["xgboost"].update(kw)
            try:
                fw = AuditPipeline(task, "xgboost", verbose=False).fit(s)
            finally:
                C.MODELS["xgboost"].clear(); C.MODELS["xgboost"].update(base)
            R = results_frame(fw.explain(s.X_test, s.X_test_raw), s.y_test)
            m = R[R.pred != fw.ref_index]
            rows.append(dict(task=task, model=name, settings=str(kw or "config.py"),
                             accuracy=R.correct.mean(), n_malicious_preds=len(m),
                             pct_R4=(m.rule == "R4").mean(), pct_R5=(m.rule == "R5").mean(),
                             pct_R6=(m.rule == "R6").mean(), mean_ssr=m.ssr.mean()))
    T = pd.DataFrame(rows).round(4)
    print(T.to_string(index=False))
    save_csv(T, "exp11_verdicts_default_vs_tuned.csv", index=False)


if __name__ == "__main__":
    main()
