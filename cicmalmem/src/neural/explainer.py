# src/neural/explainer.py
# ============================================================
#  CIC-MalMem-2022 audit — SHAP "malice evidence"
#
#  v4 explains ONE class-agnostic quantity for every sample:
#      the model's push AWAY FROM the reference (benign) class.
#  E[i, f] > 0  → feature f moves sample i toward "malicious"
#  E[i, f] < 0  → feature f moves sample i toward "benign"
#
#  multiclass tree model : E = -SHAP(benign-class margin)
#  binary tree model     : E =  SHAP(positive-class margin)
#  any other model       : E =  SHAP of g(x) = log((1-p_ref)/p_ref)
#                          via a model-agnostic PermutationExplainer
#
#  (v3 explained the *predicted* class, whose sign meaning changes
#   with the prediction and is not "maliciousness" for e.g. Spyware
#   vs Ransomware; for binary benign predictions it was inverted.)
# ============================================================

import numpy as np
import pandas as pd
import shap


class MaliceExplainer:
    def __init__(self, model, model_name, feature_names, n_classes, ref_index=0):
        self.model = model
        self.model_name = model_name
        self.feature_names = list(feature_names)
        self.n_classes = n_classes
        self.ref_index = ref_index
        self.explainer = None
        self.background = None

    def fit(self, X_background: pd.DataFrame, n_background=100, seed=42):
        if self.model_name in ("xgboost", "random_forest"):
            self.explainer = shap.TreeExplainer(self.model)
        else:
            bg = X_background.sample(min(n_background, len(X_background)), random_state=seed)
            self.background = bg
            masker = shap.maskers.Independent(bg, max_samples=len(bg))
            self.explainer = shap.PermutationExplainer(self._malice_logodds, masker,
                                                       seed=seed)
        return self

    def _malice_logodds(self, X):
        p = self.model.predict_proba(np.asarray(X))[:, self.ref_index]
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.log((1 - p) / p)

    def raw_shap(self, X):
        """Full TreeSHAP output (tree models only): (n,f) or (n,f,C)."""
        return np.asarray(self.explainer.shap_values(X))

    def malice_evidence(self, X: pd.DataFrame) -> np.ndarray:
        """Return E with shape (n_samples, n_features)."""
        if self.model_name in ("xgboost", "random_forest"):
            sv = self.raw_shap(X)
            if sv.ndim == 2:                       # binary XGBoost: margin of class 1
                E = sv if self.ref_index == 0 else -sv
            elif self.n_classes == 2:              # binary RF: (n,f,2) probabilities
                E = sv[:, :, 1 - self.ref_index]
            else:                                  # multiclass: push away from reference
                E = -sv[:, :, self.ref_index]
            return np.asarray(E, dtype=float)
        expl = self.explainer(X, max_evals=2 * X.shape[1] + 1 + 200, silent=True)
        return np.asarray(expl.values, dtype=float)

    def global_importance(self, E) -> pd.Series:
        return pd.Series(np.abs(E).mean(0), index=self.feature_names).sort_values(ascending=False)
