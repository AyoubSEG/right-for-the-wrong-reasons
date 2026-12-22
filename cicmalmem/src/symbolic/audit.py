# src/symbolic/audit.py
# ============================================================
#  CIC-MalMem-2022 audit — Data-driven parts of the symbolic layer
#
#  1. Reference thresholds  — per-feature quantiles of the reference
#     population (training benign rows by default), the "normal range"
#     against which an indicator must deviate to ground a technique.
#     (Analogous to the data-driven KG thresholds of Kalutharage et
#      al. 2025, but used to *validate explanation semantics*.)
#
#  2. Environment-Invariance Test (EIT) — a behavioural indicator
#     should vary across malware families with different TTPs. If
#     every unrelated family (adware, banking trojan, ransomware)
#     shifts identically away from benign, the shift is a property of
#     the capture environment, not of behaviour. Such features are
#     marked CONFOUNDED and cannot ground techniques.
# ============================================================

import numpy as np
import pandas as pd

from src.config import (REFERENCE_QUANTILE_UP, REFERENCE_QUANTILE_DN,
                        EIT_MIN_SEPARABILITY, EIT_MAX_DISPERSION)


def reference_thresholds(X_ref_raw: pd.DataFrame,
                         q_up=REFERENCE_QUANTILE_UP,
                         q_dn=REFERENCE_QUANTILE_DN) -> dict:
    return dict(up=X_ref_raw.quantile(q_up).to_dict(),
                down=X_ref_raw.quantile(q_dn).to_dict(),
                median=X_ref_raw.median().to_dict(),
                q_up=q_up, q_dn=q_dn, n_ref=len(X_ref_raw))


def environment_invariance_test(X_raw: pd.DataFrame, meta: pd.DataFrame,
                                min_separability=EIT_MIN_SEPARABILITY,
                                max_dispersion=EIT_MAX_DISPERSION) -> pd.DataFrame:
    """Run the EIT on TRAINING data. `meta` needs columns cls, family.

    separability  = |2·AUC − 1|, AUC = P(malware value > benign value)
                    (scale-free; 0 = no shift, 1 = perfectly separated)
    dispersion    = IQR of per-family medians / |median shift|
                    (0 = the MIDDLE HALF of the families shifted identically;
                    the IQR ignores the most atypical quarter on each side)
    dispersion_range = (max − min) of per-family medians / |median shift|
                    (0 = ALL families shifted identically — strict variant)
    CONFOUNDED       ⇔ separability ≥ min_separability AND dispersion ≤ max_dispersion
    confounded_range ⇔ same test with dispersion_range (reported for sensitivity)

    LIMITS. (1) The test cannot tell a capture-environment artifact from a
    behaviour shared by every family (common packer, loader or execution
    protocol): it flags "same shift everywhere", whatever its cause.
    (2) On CIC-MalMem-2022 most benign rows are synthetic; the test uses
    medians and a rank statistic, and is run again on the real benign
    rows in exp9.
    """
    from scipy.stats import mannwhitneyu
    ben_mask = meta["cls"].values == "Benign"
    mal_mask = ~ben_mask
    if ben_mask.sum() == 0 or mal_mask.sum() == 0:
        return pd.DataFrame()
    fam_med = X_raw[mal_mask].groupby(meta["family"].values[mal_mask]).median()
    rows = []
    for f in X_raw.columns:
        b, m = X_raw.loc[ben_mask, f].values, X_raw.loc[mal_mask, f].values
        u = mannwhitneyu(m, b, alternative="two-sided").statistic
        auc = u / (len(m) * len(b))
        sep = abs(2 * auc - 1)
        delta = np.median(m) - np.median(b)
        if delta == 0:   # medians equal: use mean shift as fallback scale
            delta = m.mean() - b.mean()
        # IQR of family medians: robust to one atypical family, still
        # sensitive to genuine between-family variation (e.g. 0/1/2)
        fm = fam_med[f].values
        spread = np.quantile(fm, .75) - np.quantile(fm, .25)
        disp = spread / abs(delta) if delta != 0 else np.inf
        disp_rng = (fm.max() - fm.min()) / abs(delta) if delta != 0 else np.inf
        rows.append(dict(feature=f, benign_median=np.median(b), malware_median=np.median(m),
                         auc_malware_gt_benign=auc, separability=sep,
                         family_dispersion=disp, family_dispersion_range=disp_rng,
                         n_families=len(fam_med),
                         confounded=bool(sep >= min_separability and disp <= max_dispersion),
                         confounded_range=bool(sep >= min_separability and disp_rng <= max_dispersion)))
    return pd.DataFrame(rows).set_index("feature")


def inverted_indicators(eit: pd.DataFrame, feature_kb: dict, margin=0.05) -> pd.DataFrame:
    """Indicators whose benign→malware shift goes AGAINST the direction the
    knowledge base expects (threshold-free: it only uses the AUC).

    An 'up' indicator is inverted when AUC(malware > benign) ≤ 0.5 − margin,
    a 'down' indicator when AUC ≥ 0.5 + margin. Malware that injects LESS
    than benign software is hard to read as behaviour: a count of inverted
    indicators is direct evidence of a capture artifact.
    """
    rows = []
    for f, r in eit.iterrows():
        kb = feature_kb.get(f)
        if not kb or kb["kind"] != "indicator":
            continue
        auc = r["auc_malware_gt_benign"]
        inv = auc <= 0.5 - margin if kb["direction"] == "up" else auc >= 0.5 + margin
        rows.append(dict(feature=f, expected=kb["direction"], ttps=";".join(kb["ttps"]),
                         benign_median=r["benign_median"], malware_median=r["malware_median"],
                         auc_malware_gt_benign=auc, inverted=bool(inv)))
    return pd.DataFrame(rows).set_index("feature")
