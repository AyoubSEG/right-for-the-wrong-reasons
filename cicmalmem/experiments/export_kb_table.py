# experiments/export_kb_table.py
# ============================================================
#  The ATT&CK knowledge base of CIC-MalMem-2022 as a table, next to
#  what the data show (Table "knowledge base" of the article).
#
#  Reads  src/symbolic/attck_kb.py   the knowledge base: nature, expected
#                                     direction, techniques, strength and
#                                     rationale of each of the 55 features
#         results/exp2_eit.csv        invariance test (run exp2 first)
#  Writes results/kb_table.csv
#
#    python experiments/export_kb_table.py
# ============================================================
from common import banner, save_csv

import pandas as pd

from src.config import RESULTS_DIR
from src.symbolic.attck_kb import FEATURE_KB, ATTCK_VERSION


def main():
    banner(f"Knowledge base table ({ATTCK_VERSION})")
    t = pd.DataFrame({
        "plugin": [f.split(".")[0] for f in FEATURE_KB],
        "kind": [kb["kind"] for kb in FEATURE_KB.values()],
        "expected_direction": [kb["direction"] or "" for kb in FEATURE_KB.values()],
        "techniques": [";".join(kb["ttps"]) for kb in FEATURE_KB.values()],
        "strength": [kb["strength"] or "" for kb in FEATURE_KB.values()],
        "rationale": [kb["rationale"] for kb in FEATURE_KB.values()],
    }, index=pd.Index(list(FEATURE_KB), name="variable"))
    eit = pd.read_csv(RESULTS_DIR / "exp2_eit.csv", index_col=0)
    t = t.join(eit[["benign_median", "malware_median", "auc_malware_gt_benign", "separability",
                    "confounded", "confounded_range"]], how="left")
    auc = t.auc_malware_gt_benign
    t["observed_shift"] = (auc.gt(0.55).map({True: "up", False: ""})
                           + auc.lt(0.45).map({True: "down", False: ""})).replace("", "none")
    t.loc[auc.isna(), "observed_shift"] = "constant"
    t["inverted"] = ((t.kind == "indicator") & (((t.expected_direction == "up") & auc.le(0.45))
                                                 | ((t.expected_direction == "down") & auc.ge(0.55))))
    save_csv(t.round(4), "kb_table.csv")
    print(f"  indicators {int((t.kind == 'indicator').sum())}, inverted {int(t.inverted.sum())}")


if __name__ == "__main__":
    main()
