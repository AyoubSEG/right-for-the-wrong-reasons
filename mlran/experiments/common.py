# experiments/common.py — shared helpers for the MLRan audit
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
import scipy.sparse as sp
import xgboost as xgb
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from src.datasets import load_mlran, vm_label
from src.ontology_mlran import build_from_names

RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
XGB = dict(n_estimators=200, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
           objective="binary:logistic", eval_metric="logloss", n_jobs=-1, tree_method="hist")


def data(version):
    """X (DataFrame 0/1), sparse matrix, y, meta (+vm), ontology (indexed like X columns)."""
    X, y, meta = load_mlran(version)
    meta["vm"] = vm_label(meta.env_group)
    onto = pd.DataFrame(build_from_names(X.columns))
    onto.index = X.columns
    Xs = sp.csr_matrix(X.to_numpy(np.float32))
    return X, Xs, y.to_numpy(), meta, onto


def fit_xgb(Xs, y, seed=0, **kw):
    p = dict(XGB, random_state=seed); p.update(kw)
    return xgb.XGBClassifier(**p).fit(Xs, y)


def metrics(y, pred):
    return dict(accuracy=accuracy_score(y, pred), balanced_accuracy=balanced_accuracy_score(y, pred),
                f1=f1_score(y, pred, zero_division=0),
                fpr=float((pred[y == 0] == 1).mean()) if (y == 0).any() else np.nan,
                recall=float((pred[y == 1] == 1).mean()) if (y == 1).any() else np.nan)


def save_csv(df, name, **kw):
    df.to_csv(RESULTS / name, **kw)
    print(f"  → results/{name}")


def save_json(obj, name):
    def d(o):
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, (np.floating,)): return float(o)
        if isinstance(o, (np.bool_,)): return bool(o)
        if isinstance(o, (set, tuple)): return list(o)
        raise TypeError(type(o))
    (RESULTS / name).write_text(json.dumps(obj, indent=2, default=d), encoding="utf-8")
    print(f"  → results/{name}")


def banner(t):
    print("\n" + "=" * 70 + f"\n  {t}\n" + "=" * 70)
