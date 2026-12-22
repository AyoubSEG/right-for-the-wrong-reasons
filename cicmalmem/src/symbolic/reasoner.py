# src/symbolic/reasoner.py
# ============================================================
#  CIC-MalMem-2022 audit — Symbolic verification engine
#
#  For every sample the engine receives the malice evidence E (SHAP
#  push away from the reference class), the raw feature values and
#  the model prediction, and decides whether the prediction is
#  supported by ATT&CK-consistent behavioural evidence.
#
#  Evidence status of a top-N feature with E > 0:
#    GROUNDED         indicator feature, value deviates in the KB
#                     direction beyond the reference quantile, and the
#                     feature passed the environment-invariance test
#    CONFOUNDED       as GROUNDED, but the feature failed the EIT
#                     (capture-environment artifact)
#    COUNTER_SEMANTIC indicator feature whose value does NOT deviate
#                     in the KB direction (e.g. the model relies on a
#                     LOW file-handle count — that is not encryption)
#    CONTEXTUAL       system-state feature with no technique semantics
#
#  malice ratio  ρ   = Σ E⁺ / Σ |E|             over the top-N features
#  semantic support SSR = Σ E⁺(GROUNDED) / Σ E⁺
#
#  Rules (first match wins)
#    prediction = reference class (benign)
#      R1 REF_CONSISTENT     ρ < BENIGN_GATE
#      R2 REVIEW_POSSIBLE_FN ρ ≥ FN_GUARD_RATIO, or a grounded technique
#                            of strength ≥ medium is present
#      R3 REF_LOW_CONFIDENCE otherwise
#    prediction = non-reference class (malicious)
#      R4 GROUNDED           SSR ≥ GROUNDED_SSR and ≥1 grounded
#                            technique of strength ≥ medium
#      R5 PARTIALLY_GROUNDED SSR > 0
#      R6 UNGROUNDED         SSR = 0  (statistical-only detection:
#                            no ATT&CK-consistent evidence)
#    Ransomware tag (prediction = Ransomware); k = min(#grounded
#    ransomware-core techniques, #distinct features grounding them)
#      CORROBORATED   k ≥ RANSOMWARE_TTP_K
#      WEAK           1 … K-1
#      NOT_CORROBORATED 0
# ============================================================

from collections import defaultdict
import numpy as np
import pandas as pd

from src.config import (TOP_N_EVIDENCE, BENIGN_GATE, FN_GUARD_RATIO,
                        GROUNDED_SSR, RANSOMWARE_TTP_K, STRENGTH_WEIGHT)
from src.symbolic.attck_kb import (FEATURE_KB, TECHNIQUES, TTP_TO_CIA,
                                   RANSOMWARE_CORE_TTPS,
                                   RANSOMWARE_FAMILY_PROFILES,
                                   observable_techniques, ATTCK_VERSION)

GROUNDED, CONFOUNDED, COUNTER, CONTEXTUAL = ("GROUNDED", "CONFOUNDED",
                                             "COUNTER_SEMANTIC", "CONTEXTUAL")

RULE_LABELS = {
    "R1": "REF_CONSISTENT", "R2": "REVIEW_POSSIBLE_FN", "R3": "REF_LOW_CONFIDENCE",
    "R4": "GROUNDED", "R5": "PARTIALLY_GROUNDED", "R6": "UNGROUNDED",
}


class SymbolicReasoner:
    def __init__(self, feature_names, class_names, ref_index=0,
                 ransomware_index=None, top_n=TOP_N_EVIDENCE,
                 benign_gate=BENIGN_GATE, fn_guard=FN_GUARD_RATIO,
                 grounded_ssr=GROUNDED_SSR, ransomware_k=RANSOMWARE_TTP_K,
                 kg=None, kb_overrides=None):
        self.kb_overrides = dict(kb_overrides or {})   # analysis only (exp3 ratification)
        self.features = list(feature_names)
        self.class_names = list(class_names)
        self.ref_index = ref_index
        self.ransomware_index = ransomware_index
        self.top_n = top_n
        self.benign_gate, self.fn_guard = benign_gate, fn_guard
        self.grounded_ssr, self.ransomware_k = grounded_ssr, ransomware_k
        self.kg = kg
        self.thresholds = None
        self.confounded = set()
        self._kb = {f: self._lookup(f) for f in self.features}
        self.observable = {t for kb in self._kb.values() if kb["kind"] == "indicator"
                           for t in kb["ttps"]}

    # ── knowledge access (in-memory KB or RDF graph) ─────────
    def _lookup(self, f):
        kb = dict(FEATURE_KB.get(f, dict(kind="contextual", direction=None, ttps=[],
                                         strength=None, rationale="Not in KB.")))
        if f in self.kb_overrides:
            return dict(self.kb_overrides[f])
        if self.kg is not None:
            kb["ttps"] = [r["ttp_id"] for r in self.kg.query_ttps_for_feature(f)]
        return kb

    def fit(self, thresholds: dict, confounded=()):
        self.thresholds = thresholds
        self.confounded = set(confounded)
        return self

    # ── per-feature evidence status ──────────────────────────
    def _status(self, f, value):
        kb = self._kb[f]
        if kb["kind"] != "indicator" or not kb["ttps"]:
            return CONTEXTUAL
        if kb["direction"] == "up":
            deviates = value > self.thresholds["up"][f]
        else:
            deviates = value < self.thresholds["down"][f]
        if not deviates:
            return COUNTER
        return CONFOUNDED if f in self.confounded else GROUNDED

    # ── batch entry point ────────────────────────────────────
    def reason_batch(self, E, X_raw, y_pred, proba, with_text=False):
        assert self.thresholds is not None, "call fit() first"
        E = np.asarray(E); Xv = np.asarray(X_raw, dtype=float)
        order = np.argsort(-np.abs(E), axis=1)[:, :self.top_n]
        return [self._reason_one(E[i], Xv[i], order[i], int(y_pred[i]),
                                 np.asarray(proba[i]), with_text)
                for i in range(len(E))]

    def _reason_one(self, e, x, top, pred, proba, with_text):
        evidence = []
        pos_mass = neg_mass = 0.0
        mass = defaultdict(float)
        ttp_w, ttp_feats = defaultdict(float), defaultdict(list)
        for j in top:
            f, ej, v = self.features[j], float(e[j]), float(x[j])
            if ej > 0:
                st = self._status(f, v)
                pos_mass += ej; mass[st] += ej
                if st == GROUNDED:
                    w = STRENGTH_WEIGHT[self._kb[f]["strength"]]
                    for t in self._kb[f]["ttps"]:
                        ttp_w[t] += ej * w; ttp_feats[t].append(f)
            else:
                st = "REF_SUPPORT"; neg_mass += -ej
            evidence.append(dict(feature=f, value=v, malice_shap=ej, status=st,
                                 ttps=self._kb[f]["ttps"], direction=self._kb[f]["direction"],
                                 reference=(self.thresholds["up"][f] if self._kb[f]["direction"] != "down"
                                            else self.thresholds["down"][f])))
        total = pos_mass + neg_mass
        rho = pos_mass / total if total > 0 else 0.0
        ssr = mass[GROUNDED] / pos_mass if pos_mass > 0 else 0.0
        shares = {k: (mass[k] / pos_mass if pos_mass > 0 else 0.0)
                  for k in (GROUNDED, CONFOUNDED, COUNTER, CONTEXTUAL)}

        # grounded techniques, strongest mapping per technique
        grounded = {}
        mx = max(ttp_w.values(), default=0.0)
        for t, w in sorted(ttp_w.items(), key=lambda kv: -kv[1]):
            best = max((self._kb[f]["strength"] for f in ttp_feats[t]),
                       key=lambda s: STRENGTH_WEIGHT[s])
            grounded[t] = dict(name=TECHNIQUES.get(t, {}).get("name", t),
                               tactics=TECHNIQUES.get(t, {}).get("tactics", []),
                               weight=w / mx if mx > 0 else 0.0, strength=best,
                               features=ttp_feats[t],
                               ransomware_core=t in RANSOMWARE_CORE_TTPS)
        has_solid = any(STRENGTH_WEIGHT[g["strength"]] >= STRENGTH_WEIGHT["medium"]
                        for g in grounded.values())

        # rules
        if pred == self.ref_index:
            if rho < self.benign_gate:
                rule = "R1"
            elif rho >= self.fn_guard or has_solid:
                rule = "R2"
            else:
                rule = "R3"
        else:
            if ssr >= self.grounded_ssr and has_solid:
                rule = "R4"
            elif ssr > 0:
                rule = "R5"
            else:
                rule = "R6"

        rtag = None
        if self.ransomware_index is not None and pred == self.ransomware_index:
            # independent corroboration: one feature mapped to two techniques
            # (e.g. malfind → T1055 + T1620) is ONE piece of evidence
            core = [t for t, g in grounded.items() if g["ransomware_core"]]
            core_feats = {f for t in core for f in grounded[t]["features"]}
            k = min(len(core), len(core_feats))
            rtag = ("CORROBORATED" if k >= self.ransomware_k else
                    "WEAK" if k > 0 else "NOT_CORROBORATED")

        cia = defaultdict(float)
        for t, g in grounded.items():
            for c in TTP_TO_CIA.get(t, []):
                cia[c] += g["weight"]
        cm = max(cia.values(), default=0.0)
        cia = {c: round(v / cm, 3) for c, v in sorted(cia.items(), key=lambda kv: -kv[1])} if cm else {}

        out = dict(pred=pred, pred_class=self.class_names[pred],
                   confidence=float(proba[pred]),
                   malice_ratio=rho, ssr=ssr, evidence_shares=shares,
                   rule=rule, verdict=RULE_LABELS[rule], ransomware_tag=rtag,
                   grounded_ttps=grounded, cia=cia,
                   family_consistency=self._family_consistency(grounded) if rtag else None,
                   evidence=evidence)
        if with_text:
            out["explanation"] = self.render(out)
        return out

    def _family_consistency(self, grounded):
        g = set(grounded)
        if not g:
            return dict(status="INSUFFICIENT_GROUNDED_EVIDENCE", scores={})
        scores = {}
        for fam, prof in RANSOMWARE_FAMILY_PROFILES.items():
            obs = [t for t in prof if t in self.observable]
            scores[fam] = round(len(g & set(obs)) / len(obs), 3) if obs else 0.0
        return dict(status="CONSISTENCY_ONLY (identification infeasible)",
                    scores=dict(sorted(scores.items(), key=lambda kv: -kv[1])))

    # ── human-readable report ────────────────────────────────
    def render(self, r):
        L = ["=" * 72,
             "  Value-aware ATT&CK verifier — report",
             f"  Knowledge: {ATTCK_VERSION}",
             "=" * 72,
             f"  Model prediction : {r['pred_class']}  (p = {r['confidence']:.3f})",
             f"  Symbolic verdict : {r['rule']} {r['verdict']}",
             f"  Malice ratio ρ   : {r['malice_ratio']:.2f}   "
             f"Semantic support SSR : {r['ssr']:.2f}"]
        if r["ransomware_tag"]:
            L.append(f"  Ransomware label : {r['ransomware_tag']}")
        L += ["", "  Top evidence (malice SHAP > 0 pushes toward malicious):"]
        for ev in r["evidence"]:
            arrow = {"up": ">", "down": "<"}.get(ev["direction"], " ")
            ref = (f"ref{arrow}{ev['reference']:.3g}" if ev["direction"] else "")
            ttps = ",".join(ev["ttps"]) if ev["ttps"] else "—"
            L.append(f"   {ev['feature']:<34s} {ev['value']:>10.4g}  {ev['malice_shap']:+.3f}  "
                     f"{ev['status']:<16s} {ttps:<18s} {ref}")
        L += ["", "  Grounded ATT&CK techniques:"]
        if r["grounded_ttps"]:
            for t, g in r["grounded_ttps"].items():
                L.append(f"   {t:<10s} {g['name']:<52s} w={g['weight']:.2f} [{g['strength']}] "
                         f"via {', '.join(g['features'])}")
        else:
            L.append("   none — no top feature deviates in the direction its technique implies")
        unobs = [t for t in RANSOMWARE_CORE_TTPS if t not in self.observable]
        L.append(f"  Not assessable from these features: {', '.join(unobs)}")
        if r["cia"]:
            L.append("  CIA impact (grounded only): " +
                     ", ".join(f"{k}={v:.2f}" for k, v in r["cia"].items()))
        else:
            L.append("  CIA impact: not assessable (no grounded technique)")
        s = r["evidence_shares"]
        L += ["", "  Composition of malicious evidence: "
              f"grounded {s[GROUNDED]:.0%} | confounded {s[CONFOUNDED]:.0%} | "
              f"counter-semantic {s[COUNTER]:.0%} | contextual {s[CONTEXTUAL]:.0%}",
              "  Interpretation: " + _interpret(r), "=" * 72]
        return "\n".join(L)


def _interpret(r):
    return {
        "R1": "prediction is consistent with the reference (benign) profile.",
        "R2": "predicted benign, but substantial malicious evidence remains — analyst review (possible false negative).",
        "R3": "predicted benign with mixed evidence — low confidence.",
        "R4": "detection is supported by ATT&CK-consistent behavioural evidence.",
        "R5": "detection is only partly supported by ATT&CK-consistent evidence.",
        "R6": "statistical-only detection: the model's evidence has no ATT&CK-consistent "
              "behavioural reading (contextual / counter-semantic / confounded features).",
    }[r["rule"]]
