# experiments/show_report.py
# ============================================================
#  Print the verifier's report for one ransomware family, exactly as in
#  results/case_studies.txt (same model, same split, same random draw),
#  without the timing part of case_studies.py.
#
#    python experiments/show_report.py                  # Shade (the report of the guide)
#    python experiments/show_report.py --family Conti   # Ako, Conti, Maze, Pysa or Shade
#    python experiments/show_report.py --all            # every correct detection of the family
#
#  Task: ransomware vs other malware (same sandbox, reference = other
#  malware), XGBoost, split by binary. The sample is drawn at random
#  (seed 0) among the correctly detected test snapshots of the family.
# ============================================================

from common import parse_args, get_data, banner  # noqa: F401  (common sets the path and UTF-8 output)
import argparse

import numpy as np

from src.config import DATASET_FILE, RANSOMWARE_FAMILIES
from src.preprocessing import load_dataset, group_split
from src.pipeline.framework import AuditPipeline, results_frame


def main():
    ap = argparse.ArgumentParser(description="One verifier report per ransomware family")
    ap.add_argument("--csv", default=str(DATASET_FILE), help="path to Obfuscated-MalMem2022.csv")
    ap.add_argument("--family", default="Shade", choices=RANSOMWARE_FAMILIES)
    ap.add_argument("--all", action="store_true", help="print every correctly detected snapshot of the family")
    args = ap.parse_args()

    banner(f"Verifier report — {args.family}, ransomware vs other malware")
    df = load_dataset(args.csv)
    s = group_split(df, "ransomware_vs_malware")
    fw = AuditPipeline("ransomware_vs_malware", "xgboost", verbose=False).fit(s)
    res = fw.explain(s.X_test, s.X_test_raw, with_text=True)
    R = results_frame(res, s.y_test, s.meta_test)

    # same random draws as case_studies.py: one draw per family, in this order
    rng = np.random.RandomState(0)
    chosen = None
    for fam in RANSOMWARE_FAMILIES:
        ok = np.where((R.family == fam) & (R.true == 1) & (R.pred == 1))[0]
        if not len(ok):
            continue
        i = int(rng.choice(ok))
        if fam == args.family:
            chosen, candidates = i, ok
            break

    fam_rows = R[(R.family == args.family) & (R.true == 1)]
    print(f"\n  {args.family}: {len(fam_rows)} test snapshots, recall {(fam_rows.pred == 1).mean():.2f}, "
          f"verdicts {fam_rows.rule.value_counts(normalize=True).round(3).to_dict()}")
    for i in (candidates if args.all else [chosen]):
        print(f"\n  binary {R.group.iat[i]}")
        print(res[i]["explanation"])


if __name__ == "__main__":
    main()
