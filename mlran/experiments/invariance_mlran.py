# experiments/invariance_mlran.py
# ============================================================
#  MLRan — the environment-invariance test (check C4) on 0/1 features
#
#  On CIC-MalMem-2022 a feature is CONFOUNDED when its separability
#  |2 AUC - 1| is >= 0.5 and the dispersion of the family medians,
#  IQR(family medians) / |median shift|, is <= 0.10. A 0/1 feature has
#  no useful family median, so the presence rate of each family takes
#  its place:
#    separability = |presence(ransomware) - presence(goodware)|
#                   (= |2 AUC - 1| for a 0/1 feature, ties counting 1/2)
#    dispersion   = IQR(presence rate of each family) / separability
#  Families with at least 10 runs; computed on the training runs of each
#  fold of the verdict protocol (5-fold stratified CV, seed 0), as on
#  CIC-MalMem-2022, and on all runs. Grid of both thresholds as in the
#  article; negative control: two random halves of the ransomware runs.
#
#  python experiments/invariance_mlran.py
#  -> results/mlran_invariance_MI.json, mlran_invariance_flagged_MI.csv
# ============================================================
from common import data, save_csv, save_json, banner
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

MIN_RUNS = 10
SEP, DISP = 0.5, 0.10
GRID_SEP, GRID_DISP = (0.3, 0.5, 0.7, 0.9), (0.05, 0.10, 0.20, 0.30)


def screen(B, y, fam):
    """Separability and dispersion of every feature on the runs given."""
    pr = np.asarray(B[y == 1].mean(axis=0)).ravel()
    pg = np.asarray(B[y == 0].mean(axis=0)).ravel()
    fams = [f for f, n in pd.Series(fam[y == 1]).value_counts().items() if n >= MIN_RUNS]
    F = np.vstack([np.asarray(B[(y == 1) & (fam == f)].mean(axis=0)).ravel() for f in fams])
    sep = np.abs(pr - pg)
    iqr = np.quantile(F, .75, axis=0) - np.quantile(F, .25, axis=0)
    disp = np.where(sep > 0, iqr / np.maximum(sep, 1e-12), np.inf)
    return sep, disp, pr, pg, len(fams)


def main(version="MI"):
    banner(f"MLRan — environment-invariance test on 0/1 features ({version} release)")
    X, Xs, y, meta, onto = data(version)
    B = (Xs > 0).astype(np.float32).tocsc()
    fam = meta.family.values
    kind = onto.kind.to_numpy()
    has_t = np.array([bool(t) if isinstance(t, (list, tuple)) else not (pd.isna(t) or t == "") for t in onto.ttps])
    beh = (kind == "BEHAVIOUR") & has_t

    def summary(sep, disp):
        flag = (sep >= SEP) & (disp <= DISP)
        return dict(flagged=int(flag.sum()), flagged_behaviour=int((flag & beh).sum()),
                    flagged_by_kind=pd.Series(kind[flag]).value_counts().to_dict(),
                    max_separability_behaviour=float(sep[beh].max()),
                    grid=[dict(separability=s, dispersion=d, flagged=int(((sep >= s) & (disp <= d)).sum()),
                               flagged_behaviour=int(((sep >= s) & (disp <= d) & beh).sum()))
                          for s in GRID_SEP for d in GRID_DISP]), flag

    out = dict(version=version, n_behaviour_features=int(beh.sum()), min_runs_per_family=MIN_RUNS,
               thresholds=dict(separability=SEP, dispersion=DISP))
    sep, disp, pr, pg, nf = screen(B, y, fam)
    out["all_runs"], flag = summary(sep, disp)
    out["all_runs"]["n_families"] = nf
    folds = []
    for a, _ in StratifiedKFold(5, shuffle=True, random_state=0).split(np.zeros(len(y)), y):
        s_, d_, _, _, nf_ = screen(B[a], y[a], fam[a])
        f, _ = summary(s_, d_)
        f["n_families"] = nf_
        folds.append(f)
    out["training_folds"] = folds
    out["training_folds_max"] = dict(
        flagged_behaviour=max(f["flagged_behaviour"] for f in folds),
        max_separability_behaviour=max(f["max_separability_behaviour"] for f in folds),
        loosest_flagged_behaviour=max(g["flagged_behaviour"] for f in folds for g in f["grid"]),
        flagged=[f["flagged"] for f in folds])
    rng = np.random.RandomState(0)
    r = rng.permutation(np.where(y == 1)[0])
    a, b = r[: len(r) // 2], r[len(r) // 2:]
    sep0 = np.abs(np.asarray(B[a].mean(axis=0)).ravel() - np.asarray(B[b].mean(axis=0)).ravel())
    out["negative_control_separability_ge_0_5"] = int((sep0 >= SEP).sum())
    tt = onto.ttps.apply(lambda t: ";".join(t) if isinstance(t, (list, tuple)) else ("" if pd.isna(t) else str(t)))
    D = pd.DataFrame(dict(feature=X.columns, kind=kind, techniques=tt.values, ransomware=pr, goodware=pg,
                          separability=sep, dispersion=disp))
    save_csv(D[flag].sort_values("separability", ascending=False).round(4), f"mlran_invariance_flagged_{version}.csv",
             index=False)
    print({k: v for k, v in out["all_runs"].items() if k != "grid"})
    print("training folds:", out["training_folds_max"])
    print("negative control:", out["negative_control_separability_ge_0_5"])
    save_json(out, f"mlran_invariance_{version}.json")


if __name__ == "__main__":
    main()
