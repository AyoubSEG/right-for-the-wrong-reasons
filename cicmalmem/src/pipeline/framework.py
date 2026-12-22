# src/pipeline/framework.py
# ============================================================
#  CIC-MalMem-2022 audit — model, explainer and verifier
#
#   learning component  →  malice SHAP  →  symbolic verification
#   (XGBoost | MLP | …)     (explainer)     (value-aware ATT&CK rules)
# ============================================================

import time
import numpy as np
import pandas as pd

from src.config import TASK_BENIGN_INDEX, CLASS_NAMES_MULTICLASS
from src.neural.trainer import NeuralTrainer
from src.neural.explainer import MaliceExplainer
from src.neural.evaluator import detection_metrics
from src.symbolic.audit import reference_thresholds, environment_invariance_test
from src.symbolic.reasoner import SymbolicReasoner


class AuditPipeline:
    def __init__(self, task="multiclass", model_name="xgboost", use_kg=False,
                 verbose=True, seed=None, **reasoner_kwargs):
        if TASK_BENIGN_INDEX.get(task) is None:
            raise ValueError(f"Task {task!r} has no reference class; the symbolic "
                             "layer needs one (use binary / multiclass / ransomware_vs_malware).")
        self.task, self.model_name, self.use_kg = task, model_name, use_kg
        self.verbose = verbose
        self.seed = seed            # model seed (None → src/config.py); used by exp10
        self.ref_index = TASK_BENIGN_INDEX[task]
        self.reasoner_kwargs = reasoner_kwargs
        self.timing = {}

    def fit(self, split, ref_quantile_up=None, ref_quantile_dn=None, run_eit=True):
        self.class_names = split.class_names
        self.feature_names = split.feature_names
        n_classes = len(self.class_names)

        self.trainer = NeuralTrainer(self.model_name, n_classes, verbose=self.verbose, seed=self.seed)
        self.trainer.build().train(split.X_train, split.y_train)

        self.explainer = MaliceExplainer(self.trainer.model, self.model_name,
                                         self.feature_names, n_classes, self.ref_index)
        self.explainer.fit(split.X_train)

        ref_rows = split.X_train_raw[split.y_train.values == self.ref_index]
        kw = {}
        if ref_quantile_up is not None: kw["q_up"] = ref_quantile_up
        if ref_quantile_dn is not None: kw["q_dn"] = ref_quantile_dn
        self.thresholds = reference_thresholds(ref_rows, **kw)

        # EIT only makes sense when the reference is BENIGN (benign/malware
        # were captured in different environments); in ransomware_vs_malware
        # both sides share the malware sandbox.
        self.eit = (environment_invariance_test(split.X_train_raw, split.meta_train)
                    if run_eit and self.task in ("binary", "multiclass") else pd.DataFrame())
        confounded = (self.eit.index[self.eit["confounded"]].tolist()
                      if len(self.eit) else [])

        self.kg = None   # the RDF knowledge graph of earlier versions is not part of the release

        rans_idx = (self.class_names.index("Ransomware")
                    if "Ransomware" in self.class_names else None)
        self.reasoner = SymbolicReasoner(self.feature_names, self.class_names,
                                         ref_index=self.ref_index,
                                         ransomware_index=rans_idx, kg=self.kg,
                                         **self.reasoner_kwargs)
        self.reasoner.fit(self.thresholds, confounded)
        return self

    # ── inference ────────────────────────────────────────────
    def predict(self, X):
        return self.trainer.predict(X)

    def predict_proba(self, X):
        return self.trainer.predict_proba(X)

    def explain(self, X, X_raw, with_text=False):
        t0 = time.time(); proba = self.predict_proba(X); pred = proba.argmax(1)
        t1 = time.time(); E = self.explainer.malice_evidence(X)
        t2 = time.time(); res = self.reasoner.reason_batch(E, X_raw, pred, proba, with_text)
        t3 = time.time()
        n = max(len(X), 1)
        self.timing = dict(predict_ms=(t1 - t0) / n * 1e3, shap_ms=(t2 - t1) / n * 1e3,
                           reasoning_ms=(t3 - t2) / n * 1e3, n=len(X))
        self.last_E = E
        return res

    def evaluate(self, X, y):
        proba = self.predict_proba(X)
        return detection_metrics(y, proba.argmax(1), proba, len(self.class_names))


def results_frame(results, y_true=None, meta=None) -> pd.DataFrame:
    """Flatten reasoning results to one row per sample."""
    rows = []
    for i, r in enumerate(results):
        s = r["evidence_shares"]
        rows.append(dict(pred=r["pred"], pred_class=r["pred_class"], confidence=r["confidence"],
                         rule=r["rule"], verdict=r["verdict"], ransomware_tag=r["ransomware_tag"],
                         malice_ratio=r["malice_ratio"], ssr=r["ssr"],
                         share_grounded=s["GROUNDED"], share_confounded=s["CONFOUNDED"],
                         share_counter=s["COUNTER_SEMANTIC"], share_contextual=s["CONTEXTUAL"],
                         n_grounded_ttps=len(r["grounded_ttps"]),
                         grounded_ttps=";".join(r["grounded_ttps"])))
    df = pd.DataFrame(rows)
    if y_true is not None:
        df["true"] = np.asarray(y_true)
        df["correct"] = df["true"] == df["pred"]
    if meta is not None:
        for c in ("cls", "family", "group"):
            df[c] = meta[c].values
    return df
