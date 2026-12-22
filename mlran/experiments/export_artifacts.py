# experiments/export_artifacts.py — released artefacts of the MLRan audit
#
#   results/ontology_MI.csv, results/ontology_RFE.csv
#       nature of every feature of the two releases (behaviour, static capability,
#       context, machine identity, sandbox artefact, provenance, sandbox-conditioned),
#       its ATT&CK techniques and the rule that classified it
#   results/machines_MI.csv
#       the capture machine reconstructed for every run from its identity tokens
#       (no environment label is given by the dataset)
#
#   python experiments/export_artifacts.py
import pandas as pd

from common import banner, save_csv
from src.datasets import load_mlran, vm_label
from src.ontology_mlran import build_from_names


def main():
    for version in ("MI", "RFE"):
        banner(f"MLRan {version}: ontology and machines")
        X, y, meta = load_mlran(version)
        onto = pd.DataFrame(build_from_names(X.columns))
        onto["ttps"] = onto["ttps"].map(";".join)
        save_csv(onto, f"ontology_{version}.csv", index=False)
        print(onto["kind"].value_counts().to_string())
        if version == "MI":
            m = meta[["sample_id", "authors_split", "family"]].copy()
            m.insert(1, "label", y.map({1: "ransomware", 0: "goodware"}).values)
            m["machine"] = vm_label(meta["env_group"])
            save_csv(m, "machines_MI.csv", index=False)
            print(pd.crosstab(m.machine, m.label).to_string())


if __name__ == "__main__":
    main()
