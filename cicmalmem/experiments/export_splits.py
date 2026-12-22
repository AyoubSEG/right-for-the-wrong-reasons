# experiments/export_splits.py
# ============================================================
#  Freeze the evaluation splits and the benign provenance labels
#
#  results/splits/provenance.csv
#      one line per row of the ORIGINAL CSV (raw_index = 0-based row
#      position): Category, Class, origin (real | synthetic),
#      kept (False = exact duplicate removed by load_dataset)
#  results/splits/folds_<task>_seed<s>.csv
#      raw_index, fold (0–4) of the binary-disjoint 5-fold CV used by
#      every experiment, for seeds 0, 1, 2 and the default seed 42
#  results/splits/lofo.csv
#      raw_index, family — the leave-one-family-out experiments hold out
#      every row of one family; the rest is split with the default seed
#  results/splits/README.txt
#
#  Anyone can re-use the exact folds on the original CSV, without our code.
# ============================================================
from common import parse_args, get_data, banner, ROOT
import pandas as pd

from src.config import RESULTS_DIR, TASKS, RANDOM_STATE
from src.preprocessing import benign_origin, group_kfold_indices

SEEDS = [RANDOM_STATE, 0, 1, 2]


def main():
    args = parse_args(__doc__)
    banner("Export of the frozen splits and provenance labels")
    out = RESULTS_DIR / "splits"
    out.mkdir(exist_ok=True)
    raw = pd.read_csv(args.csv)
    df = get_data(args)
    prov = pd.DataFrame({"raw_index": range(len(raw)), "Category": raw["Category"], "Class": raw["Class"],
                         "origin": benign_origin(raw)})
    prov["kept"] = prov.raw_index.isin(df.raw_index)
    prov.to_csv(out / "provenance.csv", index=False)
    print(f"  provenance: {prov.origin.value_counts().to_dict()} | kept {int(prov.kept.sum()):,}")
    for task in TASKS:
        for seed in SEEDS:
            d, _, folds = group_kfold_indices(df, task, seed=seed)
            f = pd.Series(-1, index=d.index)
            for k, (_, te) in enumerate(folds):
                f.iloc[te] = k
            assert (f >= 0).all()
            pd.DataFrame({"raw_index": d.raw_index.values, "fold": f.values}).to_csv(
                out / f"folds_{task}_seed{seed}.csv", index=False)
            # leakage check on the exported file itself
            g = d.assign(fold=f.values)
            mal = g[g.cls != "Benign"]
            assert (mal.groupby("group").fold.nunique() == 1).all()
    df[df.cls != "Benign"][["raw_index", "family"]].to_csv(out / "lofo.csv", index=False)
    (out / "README.txt").write_text(
        "Frozen splits for CIC-MalMem-2022 (Obfuscated-MalMem2022.csv, 58,596 rows).\n"
        "raw_index = 0-based row position in the original CSV (header excluded).\n"
        "provenance.csv: origin = real | synthetic. Benign rows from raw_index 1535 on are\n"
        "  interpolations (their 'average' columns are not ratios of their integer counts);\n"
        "  kept = False marks the 534 exact duplicates removed before any experiment.\n"
        "folds_<task>_seed<s>.csv: fold 0-4 of the binary-disjoint 5-fold CV; all snapshots of a\n"
        "  malware binary (its hash, whatever the family label) share one fold. Benign rows have no\n"
        "  identifier and are assigned per row.\n"
        "Tasks: binary, multiclass (Benign/Spyware/Ransomware/Trojan), ransomware_vs_malware\n"
        "  (malware rows only), ransomware_family (ransomware rows only).\n"
        "Default seed of the experiments: 42.\n", encoding="utf-8")
    print(f"  → {out.relative_to(ROOT)} ({len(list(out.glob('folds_*.csv')))} fold files)")


if __name__ == "__main__":
    main()
