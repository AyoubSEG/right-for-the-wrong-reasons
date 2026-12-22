# experiments/exp5_lofo.py
# ============================================================
#  Experiment 5 — Generalisation to UNSEEN malware families
#  (replaces the invalid "temporal concept drift" experiment: the
#   CSV is sorted by class, so a row-order split held out whole classes)
#
#  For each of the 15 malware families: remove every snapshot of that
#  family from training, train the multiclass model, and test on it.
#    detection rate  = held-out samples predicted NOT benign
#    class recall    = held-out samples predicted as their true class
#  Plus, for the 5 ransomware families, the environment-controlled
#  ransomware_vs_malware model (does it call an unseen ransomware
#  family "ransomware"?).
# ============================================================

from common import parse_args, get_data, save_csv, save_json, banner
import numpy as np
import pandas as pd

from src.config import RANSOMWARE_FAMILIES
from src.preprocessing import leave_one_family_out
from src.pipeline.framework import AuditPipeline, results_frame
from src.plotting import plt, save, SERIES


def main():
    args = parse_args(__doc__)
    banner("EXPERIMENT 5 — Leave-one-family-out generalisation")
    df = get_data(args)
    fams = df.loc[df.cls != "Benign", ["cls", "family"]].drop_duplicates().sort_values(["cls", "family"])
    if args.quick:
        fams = fams[fams.family.isin(["Conti", "Zeus", "Gator"])]
    rows = []
    for _, r in fams.iterrows():
        s, mask = leave_one_family_out(df, "multiclass", r.family)
        fw = AuditPipeline("multiclass", "xgboost", verbose=False).fit(s)
        proba = fw.predict_proba(s.X_test); pred = proba.argmax(1)
        y = s.y_test.values
        ho, rest_ben = mask, (~mask) & (y == 0)
        res = fw.explain(s.X_test[ho], s.X_test_raw[ho])
        Rh = results_frame(res, y[ho])
        row = dict(cls=r.cls, family=r.family, n_heldout=int(ho.sum()),
                   detection_rate=float((pred[ho] != 0).mean()),
                   class_recall=float((pred[ho] == y[ho]).mean()),
                   benign_fpr=float((pred[rest_ben] != 0).mean()),
                   pred_dist={n: float((pred[ho] == i).mean()) for i, n in enumerate(s.class_names)},
                   heldout_pct_R6=float((Rh[Rh.pred != 0].rule == "R6").mean()) if (Rh.pred != 0).any() else np.nan,
                   heldout_mean_ssr=float(Rh[Rh.pred != 0].ssr.mean()) if (Rh.pred != 0).any() else np.nan)
        if r.cls == "Ransomware":
            s2, m2 = leave_one_family_out(df, "ransomware_vs_malware", r.family)
            fw2 = AuditPipeline("ransomware_vs_malware", "xgboost", verbose=False).fit(s2)
            p2 = fw2.predict(s2.X_test)
            row["rvm_recall_unseen_family"] = float((p2[m2] == 1).mean())
            other = (~m2) & (s2.y_test.values == 0)
            row["rvm_false_positive_rate_other_malware"] = float((p2[other] == 1).mean())
        rows.append(row)
        print(f"    {r.cls:10s} {r.family:13s} detect={row['detection_rate']:.3f} "
              f"recall={row['class_recall']:.3f} R6={row['heldout_pct_R6']:.3f}"
              + (f" rvm_recall={row['rvm_recall_unseen_family']:.3f}" if "rvm_recall_unseen_family" in row else ""))
    T = pd.DataFrame(rows)
    save_csv(T.drop(columns="pred_dist").round(4), "exp5_lofo.csv", index=False)
    pd.DataFrame([dict(family=r["family"], **r["pred_dist"]) for r in rows]).round(4) \
      .pipe(save_csv, "exp5_lofo_prediction_distribution.csv", index=False)

    fig, ax = plt.subplots(figsize=(7.4, 3.3))
    x = np.arange(len(T)); w = .38
    ax.bar(x - w / 2, T.detection_rate, w, color=SERIES[0], label="detected as malware")
    ax.bar(x + w / 2, T.class_recall, w, color=SERIES[1], label="assigned its true class")
    ax.set_xticks(x, [f"{f}\n({c[:4]})" for f, c in zip(T.family, T.cls)], fontsize=7, rotation=0)
    ax.set_ylim(0, 1.08); ax.set_ylabel("share of held-out family")
    ax.set_title("Unseen-family generalisation (family removed from training)")
    ax.legend(fontsize=8, loc="lower left")
    save(fig, "exp5_lofo.png")

    rw = T[T.cls == "Ransomware"]
    save_json(dict(
        mean_detection_rate=T.detection_rate.mean(), min_detection_rate=T.detection_rate.min(),
        mean_class_recall=T.class_recall.mean(),
        class_recall_by_class=T.groupby("cls").class_recall.mean().to_dict(),
        ransomware_mean_class_recall=rw.class_recall.mean(),
        ransomware_rvm_recall=rw.get("rvm_recall_unseen_family", pd.Series(dtype=float)).mean(),
        mean_benign_fpr=T.benign_fpr.mean(),
        heldout_mean_pct_R6=T.heldout_pct_R6.mean()), "exp5_summary.json")


if __name__ == "__main__":
    main()
