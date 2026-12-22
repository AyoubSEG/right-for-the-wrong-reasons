# src/verifier.py
# ============================================================
#  Value-aware ATT&CK verifier for binary (presence/absence) features.
#  Same definitions as the verifier of CIC-MalMem-2022; for a 0/1
#  feature the "direction the technique implies" is presence.
#
#  For each of the top-N features by |E| with E > 0 (E = TreeSHAP push
#  toward the ransomware class):
#    GROUNDED          BEHAVIOUR feature, present, mapped to ≥1 technique
#    COUNTER_SEMANTIC  BEHAVIOUR / STATIC_CAPABILITY feature that is ABSENT
#                      (the model uses the absence of an action as evidence)
#    CAPABILITY        STATIC_CAPABILITY feature, present (a string, not an action)
#    IDENTITY / SANDBOX / PROVENANCE   features of those natures
#    CONTEXTUAL        CONTEXTUAL / ENV_CONDITIONED features
#  SSR = Σ E⁺(GROUNDED) / Σ E⁺
#  R4 GROUNDED          SSR ≥ 0.5 and ≥1 grounded technique of strength ≥ medium
#  R5 PARTIALLY_GROUNDED SSR > 0
#  R6 UNGROUNDED        SSR = 0
# ============================================================
import numpy as np
import pandas as pd

STATUSES = ["GROUNDED", "COUNTER_SEMANTIC", "CAPABILITY", "IDENTITY", "SANDBOX", "PROVENANCE", "CONTEXTUAL"]
_KIND_STATUS = {"ENV_IDENTITY": "IDENTITY", "SANDBOX_ARTIFACT": "SANDBOX", "PROVENANCE": "PROVENANCE",
                "CONTEXTUAL": "CONTEXTUAL", "ENV_CONDITIONED": "CONTEXTUAL"}
_W = {"strong": 1.0, "medium": 0.6, "weak": 0.3}


def parent(t):
    return t.split(".")[0]


class BinaryVerifier:
    def __init__(self, onto: pd.DataFrame, top_n=10, grounded_ssr=0.5):
        self.kind = onto.kind.to_numpy()
        self.ttps = [list(t) if isinstance(t, (list, tuple)) else ([] if pd.isna(t) or t == "" else str(t).split(";"))
                     for t in onto.ttps]
        self.strength = onto.strength.to_numpy()
        self.top_n, self.grounded_ssr = top_n, grounded_ssr

    def status(self, j, present):
        k = self.kind[j]
        if k == "BEHAVIOUR":
            if not present:
                return "COUNTER_SEMANTIC"
            return "GROUNDED" if self.ttps[j] else "CONTEXTUAL"
        if k == "STATIC_CAPABILITY":
            return "CAPABILITY" if present else "COUNTER_SEMANTIC"
        return _KIND_STATUS.get(k, "CONTEXTUAL")

    def reason(self, E, Xbin):
        """E: (n, f) evidence toward ransomware; Xbin: (n, f) 0/1 (dense or sparse rows)."""
        out = []
        top = np.argsort(-np.abs(E), axis=1)[:, :self.top_n]
        for i in range(E.shape[0]):
            row = Xbin[i]
            row = np.asarray(row.todense()).ravel() if hasattr(row, "todense") else np.asarray(row).ravel()
            mass = dict.fromkeys(STATUSES, 0.0)
            techs, best = set(), 0.0
            for j in top[i]:
                e = float(E[i, j])
                if e <= 0:
                    continue
                st = self.status(j, row[j] > 0)
                mass[st] += e
                if st == "GROUNDED":
                    techs.update(self.ttps[j])
                    best = max(best, _W.get(self.strength[j], 0))
            pos = sum(mass.values())
            ssr = mass["GROUNDED"] / pos if pos > 0 else 0.0
            rule = ("R4" if ssr >= self.grounded_ssr and best >= _W["medium"] else "R5" if ssr > 0 else "R6")
            out.append(dict(rule=rule, ssr=ssr, n_techniques=len(techs), techniques=";".join(sorted(techs)),
                            **{f"share_{k.lower()}": (v / pos if pos > 0 else 0.0) for k, v in mass.items()}))
        return pd.DataFrame(out)

    def present_techniques(self, Xbin):
        """Model-free: every technique evidenced by a PRESENT behaviour feature."""
        beh = np.array([k == "BEHAVIOUR" and bool(t) for k, t in zip(self.kind, self.ttps)])
        cols = np.where(beh)[0]
        sub = Xbin[:, cols]
        sub = sub.tocsr() if hasattr(sub, "tocsr") else sub
        res = []
        for i in range(sub.shape[0]):
            r = sub[i]
            idx = r.indices if hasattr(r, "indices") else np.where(np.asarray(r).ravel() > 0)[0]
            s = set()
            for j in idx:
                s.update(self.ttps[cols[j]])
            res.append(";".join(sorted(s)))
        return res
