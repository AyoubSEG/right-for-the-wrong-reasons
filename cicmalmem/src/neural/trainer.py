# src/neural/trainer.py
# ============================================================
#  CIC-MalMem-2022 audit — Learning component
#
#  Model-agnostic wrapper. XGBoost is the default (exact TreeSHAP);
#  an MLP is provided as a genuinely *neural* variant so the
#  "neuro-symbolic" claim does not rest on a tree ensemble only.
# ============================================================

import time
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

from src.config import MODELS, MODELS_DIR, RANDOM_STATE, SVM_MAX_TRAIN


class NeuralTrainer:
    SUPPORTED = ["xgboost", "random_forest", "mlp", "logreg", "svm", "majority"]
    TREE_MODELS = ("xgboost", "random_forest")

    def __init__(self, model_name="xgboost", n_classes=4, verbose=True, seed=None):
        if model_name not in self.SUPPORTED:
            raise ValueError(f"model_name must be one of {self.SUPPORTED}")
        self.model_name = model_name
        self.n_classes = n_classes
        self.verbose = verbose
        self.seed = seed            # None → the seed of src/config.py
        self.model = None
        self.train_time = None

    def build(self):
        p = dict(MODELS.get(self.model_name, {}))
        if self.seed is not None and "random_state" in p:
            p["random_state"] = self.seed
        if self.model_name == "xgboost":
            if self.n_classes == 2:
                p.update(objective="binary:logistic", eval_metric="logloss")
            else:
                p.update(objective="multi:softprob", num_class=self.n_classes,
                         eval_metric="mlogloss")
            self.model = xgb.XGBClassifier(**p)
        elif self.model_name == "random_forest":
            self.model = RandomForestClassifier(**p)
        elif self.model_name == "mlp":
            self.model = MLPClassifier(**p)
        elif self.model_name == "logreg":
            self.model = LogisticRegression(**p)
        elif self.model_name == "svm":
            self.model = SVC(**p)
        elif self.model_name == "majority":
            self.model = DummyClassifier(strategy="most_frequent")
        return self

    def train(self, X, y):
        if self.model is None:
            self.build()
        if self.model_name == "svm" and len(X) > SVM_MAX_TRAIN:
            # Stratified subsample (documented in the paper)
            idx, _ = _strat_subsample(y, SVM_MAX_TRAIN)
            X, y = X.iloc[idx], y.iloc[idx]
        t0 = time.time()
        self.model.fit(X, y)
        self.train_time = time.time() - t0
        if self.verbose:
            print(f"  Trained {self.model_name} on {len(X):,} rows in {self.train_time:.1f}s")
        return self

    def predict(self, X):
        return np.asarray(self.model.predict(X)).astype(int)

    def predict_proba(self, X):
        return self.model.predict_proba(X)

    def save(self, name=None):
        path = MODELS_DIR / (name or f"{self.model_name}.joblib")
        joblib.dump(self.model, path)
        return path


def _strat_subsample(y, n):
    rng = np.random.RandomState(RANDOM_STATE)
    y = np.asarray(y)
    idx = []
    for c in np.unique(y):
        ci = np.where(y == c)[0]
        k = max(1, int(round(n * len(ci) / len(y))))
        idx.extend(rng.choice(ci, min(k, len(ci)), replace=False))
    return np.array(sorted(idx)), None
