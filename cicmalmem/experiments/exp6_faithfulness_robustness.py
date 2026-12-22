# experiments/exp6_faithfulness_robustness.py
# ============================================================
#  Experiment 6 — Faithfulness of the evidence and robustness
#
#  (a) Deletion test: replace a sample's top-k malice-evidence
#      features with the benign training median and measure the drop
#      in P(malicious) and the flip-to-benign rate, versus k RANDOM
#      features. Faithful evidence ⇒ large gap.
#  (b) Mimicry evasion: the same top-k replacement is a feature-space
#      evasion. For evaded samples (now predicted benign) does the
#      false-negative guard (R2) fire?
#  (c) Gaussian feature noise: accuracy and R2 behaviour vs σ.
#
#  (The v3 "robustness gain" compared the same model twice and was 0
#   by construction; the symbolic layer does not change predictions —
#   its possible contribution is FLAGGING, measured here.)
# ============================================================

from common import parse_args, get_data, save_csv, save_json, banner
import numpy as np
import pandas as pd

from src.preprocessing import group_split
from src.pipeline.framework import AuditPipeline, results_frame
from src.plotting import plt, save, SERIES


def main():
    args = parse_args(__doc__)
    banner("EXPERIMENT 6 — Faithfulness & robustness")
    df = get_data(args)
    s = group_split(df, "multiclass")
    fw = AuditPipeline("multiclass", "xgboost", verbose=False).fit(s)
    rng = np.random.RandomState(0)
    p0 = fw.predict_proba(s.X_test)
    mal_idx = np.where((p0.argmax(1) != 0) & (s.y_test.values != 0))[0]
    mal_idx = rng.choice(mal_idx, min(1000 if args.quick else 3000, len(mal_idx)), replace=False)
    X = s.X_test.iloc[mal_idx].reset_index(drop=True)
    E = fw.explainer.malice_evidence(X)
    ben_med_scaled = s.X_train[s.y_train.values == 0].median().values
    ben_med_raw = s.X_train_raw[s.y_train.values == 0].median().values
    base = 1 - fw.predict_proba(X)[:, 0]

    rows, evasion = [], []
    for k in [1, 2, 3, 5, 10]:
        top = np.argsort(-E, axis=1)[:, :k]
        Xt = X.values.copy(); Xr = s.X_test_raw.iloc[mal_idx].values.copy()
        for i in range(len(X)):
            Xt[i, top[i]] = ben_med_scaled[top[i]]; Xr[i, top[i]] = ben_med_raw[top[i]]
        pt = fw.predict_proba(pd.DataFrame(Xt, columns=X.columns))
        drop_top = (base - (1 - pt[:, 0])).mean(); flip_top = (pt.argmax(1) == 0).mean()
        drops, flips = [], []
        for _ in range(5):
            Xrand = X.values.copy()
            for i in range(len(X)):
                j = rng.choice(X.shape[1], k, replace=False)
                Xrand[i, j] = ben_med_scaled[j]
            pr = fw.predict_proba(pd.DataFrame(Xrand, columns=X.columns))
            drops.append((base - (1 - pr[:, 0])).mean()); flips.append((pr.argmax(1) == 0).mean())
        rows.append(dict(k=k, drop_topk=drop_top, drop_random=np.mean(drops),
                         flip_topk=flip_top, flip_random=np.mean(flips)))
        # (b) evasion → does R2 fire on samples now predicted benign?
        ev = np.where(pt.argmax(1) == 0)[0]
        if len(ev):
            Xe = pd.DataFrame(Xt[ev], columns=X.columns); Xer = pd.DataFrame(Xr[ev], columns=X.columns)
            Re = results_frame(fw.explain(Xe, Xer))
            evasion.append(dict(k=k, n_evaded=len(ev), evasion_rate=len(ev) / len(X),
                                pct_R1=(Re.rule == "R1").mean(), pct_R2=(Re.rule == "R2").mean(),
                                pct_R3=(Re.rule == "R3").mean()))
        print(f"    k={k}: drop top={drop_top:.3f} vs random={np.mean(drops):.3f} | "
              f"flip top={flip_top:.3f} vs random={np.mean(flips):.3f}")
    F = pd.DataFrame(rows); EV = pd.DataFrame(evasion)
    save_csv(F.round(4), "exp6_deletion.csv", index=False)
    save_csv(EV.round(4), "exp6_mimicry_evasion.csv", index=False)

    # (c) Gaussian noise on the full test set (scaled features have unit std)
    noise = []
    y = s.y_test.values
    for sig in [0, .1, .2, .3, .5, 1.0]:
        Xn = s.X_test + rng.normal(0, sig, s.X_test.shape) if sig else s.X_test
        Xnr = pd.DataFrame(s.scaler.inverse_transform(Xn), columns=s.feature_names)
        R = results_frame(fw.explain(Xn, Xnr), y)
        fn = R[(R.pred == 0) & (R.true != 0)]
        noise.append(dict(sigma=sig, accuracy=R.correct.mean(),
                          malware_missed=len(fn), pct_missed_flagged_R2=(fn.rule == "R2").mean() if len(fn) else np.nan,
                          benign_pct_R2=(R[(R.true == 0) & (R.pred == 0)].rule == "R2").mean()))
    N = pd.DataFrame(noise)
    save_csv(N.round(4), "exp6_noise.csv", index=False)
    print(N.round(3).to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.0))
    axes[0].plot(F.k, F.drop_topk, "o-", color=SERIES[0], label="top-k malice evidence")
    axes[0].plot(F.k, F.drop_random, "s-", color=SERIES[1], label="k random features")
    axes[0].set_xlabel("features replaced by benign median (k)")
    axes[0].set_ylabel("mean drop in P(malicious)"); axes[0].set_title("Deletion test"); axes[0].legend(fontsize=8)
    axes[1].plot(N.sigma, N.accuracy, "o-", color=SERIES[0])
    axes[1].set_xlabel("Gaussian noise σ (in feature std)"); axes[1].set_ylabel("accuracy")
    axes[1].set_title("Noise robustness (multiclass)"); axes[1].set_ylim(0, 1)
    save(fig, "exp6_faithfulness_robustness.png")
    save_json(dict(deletion=F.round(4).to_dict(orient="records"),
                   evasion=EV.round(4).to_dict(orient="records"),
                   noise=N.round(4).to_dict(orient="records")), "exp6_summary.json")


if __name__ == "__main__":
    main()
