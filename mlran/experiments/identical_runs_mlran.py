# experiments/identical_runs_mlran.py
# ============================================================
#  MLRan, authors' split: score without the test runs whose feature vector
#  also occurs in the training set (added 9 Dec 2026, revision point R7-4).
#
#  audit_mlran.py counts these runs (115 with the MI release); this script
#  measures what they change. Same model as audit_mlran.py (fit_xgb).
#
#    python experiments/identical_runs_mlran.py
# ============================================================

import numpy as np
import pandas as pd

from common import data, fit_xgb, metrics, save_json


def run(version="MI"):
    X, Xs, y, meta, onto = data(version)
    tr = (meta.authors_split == "train").values
    te = ~tr
    vec = pd.util.hash_pandas_object(X, index=False).to_numpy()
    in_train = np.isin(vec, vec[tr])
    ident = te & in_train
    # does an identical training vector carry the same label?
    lab = pd.Series(y[tr], index=vec[tr]).groupby(level=0).agg(lambda s: set(s))
    same_label = int(sum(y[i] in lab.get(vec[i], set()) for i in np.where(ident)[0]))
    m = fit_xgb(Xs[tr], y[tr])
    p = m.predict(Xs[te])
    keep = ~ident[te]
    out = dict(version=version, n_test=int(te.sum()), n_identical=int(ident.sum()),
               share_identical=float(ident.sum() / te.sum()),
               identical_ransomware=int((y[ident] == 1).sum()), identical_goodware=int((y[ident] == 0).sum()),
               identical_with_same_label_in_train=same_label,
               all_test=metrics(y[te], p), without_identical=metrics(y[te][keep], p[keep]),
               identical_only=metrics(y[te][~keep], p[~keep]))
    print(out)
    return out


if __name__ == "__main__":
    save_json(run("MI"), "mlran_identical_runs_MI.json")
