# src/datasets.py — loaders for the datasets used in the study
#
# MLRan (Onwuegbuche et al., JNCA 2026, doi:10.1016/j.jnca.2026.104475;
# Zenodo record 23403681, GitHub faithfulco/mlran, MIT licence).
# Two releases are read:
#   "MI"   24,162 features kept by mutual-information filtering (Zenodo)
#   "RFE"     483 features kept by recursive feature elimination (GitHub/Zenodo)
# Both share the authors' train/test split (3,905 / 975 runs).
# Data folder: data/MLRan at the root of the repository (see data/README.md).
# All features are 0/1.
from pathlib import Path
import json

import numpy as np
import pandas as pd

from src.identity import identity_tokens, sid_machine_part, uuid_v1_time

ROOT = Path(__file__).resolve().parent.parent
MLRAN = ROOT.parent / "data" / "MLRan"            # the MLRan release from Zenodo (see data/README.md)
CACHE = ROOT / "data" / "cache"

FILES = {"MI": ("MLRan_X_train_MI_01.csv", "MLRan_X_test_MI_01.csv", "MI_selected_feature_names_dic.json"),
         "RFE": ("MLRan_X_train_RFE.csv", "MLRan_X_test_RFE.csv", "RFE_selected_feature_names_dic.json")}
META_COLS = ("sample_id", "sample_type", "family_label", "type_label")


def _read_matrix(version, data_dir):
    """(feature matrix uint8, ids, sample_type, authors_split); cached as .npz."""
    CACHE.mkdir(parents=True, exist_ok=True)
    cache = CACHE / f"mlran_{version}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        return z["X"], z["cols"].tolist(), z["sample_id"], z["sample_type"], z["split"].tolist()
    tr_f, te_f, _ = FILES[version]
    parts = []
    for f, tag in ((tr_f, "train"), (te_f, "test")):
        hdr = pd.read_csv(data_dir / f, nrows=0).columns.tolist()
        dtypes = {c: (np.int64 if c in META_COLS else np.uint8) for c in hdr}
        d = pd.read_csv(data_dir / f, dtype=dtypes, engine="c")
        parts.append((d, tag))
    cols = [c for c in parts[0][0].columns if c not in META_COLS]
    X = np.vstack([d[cols].to_numpy(np.uint8) for d, _ in parts])
    sid = np.concatenate([d.sample_id.to_numpy() for d, _ in parts])
    st = np.concatenate([d.sample_type.to_numpy() for d, _ in parts])
    split = sum(([tag] * len(d) for d, tag in parts), [])
    np.savez_compressed(cache, X=X, cols=np.array(cols), sample_id=sid, sample_type=st, split=np.array(split))
    return X, cols, sid, st, split


def load_mlran(version="RFE", data_dir=MLRAN, with_env=True):
    """MLRan feature release.

    Returns X (DataFrame of 0/1 uint8, columns = feature names), y (1 =
    ransomware), meta (sample_id, family, ransomware_type, year, source,
    extension, authors_split in {'train','test'}, env_group).
    """
    data_dir = Path(data_dir)
    Xv, cols, sid, st, split = _read_matrix(version, data_dir)
    names = json.loads((data_dir / FILES[version][2]).read_text(encoding="utf-8"))
    # Feature names are truncated in the release, so a few repeat: suffix
    # "#<column id>" on repeated names to keep every column addressable.
    raw = [names[c] for c in cols]
    seen = pd.Series(raw).duplicated(keep=False).values
    X = pd.DataFrame(Xv, columns=[f"{n}#{c}" if d else n for n, c, d in zip(raw, cols, seen)])
    y = pd.Series(st.astype(int), name="label")
    md = pd.read_csv(data_dir / "mlran_dataset_metadata.csv").set_index("sample_id")
    md = md.reindex(sid)
    meta = pd.DataFrame(dict(
        sample_id=sid,
        family=np.where(y.values == 1, md.ransomware_family.fillna("unknown").astype(str), "goodware"),
        ransomware_type=md.ransomware_type.values,
        year=md.first_submission_date_year.values,
        source=md.source.values,
        extension=md.extension.astype(str).str.lower().values,
        authors_split=split))
    if with_env:
        meta["env_group"] = infer_env_groups(X).values
    return X, y, meta


def identity_columns(X):
    return [c for c in X.columns if identity_tokens(c)]


def infer_env_groups(X):
    """Assign each run to the capture machine whose identity tokens it touches.

    Only SIDs and version-1 UUIDs are used. Tokens are grouped by the machine part of the SID or by the creation
    day + clock sequence of the v1 volume UUID; tokens that co-occur in at
    least 5 runs are merged (one VM exposes its SID and its volume GUIDs).
    Runs touching no token are 'unobserved'; runs touching two machines
    are 'mixed'.
    """
    tok_cols = {}
    for c in identity_columns(X):
        for t in identity_tokens(c):
            # Only machine-specific tokens build the clusters. MAC addresses and
            # host names are left out: e.g. 0a:00:27:00:00:00 is the VirtualBox
            # host-only adapter, identical for every VM of one host.
            if t.startswith("S-1-5-21"):
                key = sid_machine_part(t)
            elif t.startswith("{"):
                key = uuid_v1_time(t).strftime("%Y-%m-%d") + "/" + t.split("-")[3]
            else:
                continue
            tok_cols.setdefault(key, []).append(c)
    present = pd.DataFrame({k: (X[cols] > 0).any(axis=1) for k, cols in tok_cols.items()})
    links = {k: {k} for k in present.columns}
    for a in present.columns:
        for b in present.columns:
            if a < b and (present[a] & present[b]).sum() >= 5:
                merged = links[a] | links[b]
                for k in merged:
                    links[k] = merged
    clusters = {k: "VM:" + "+".join(sorted(v)) for k, v in links.items()}
    P = present.to_numpy()
    keys = list(present.columns)
    groups = []
    for row in P:
        hit = sorted({clusters[keys[j]] for j in np.where(row)[0]})
        groups.append(hit[0] if len(hit) == 1 else ("mixed" if hit else "unobserved"))
    return pd.Series(groups, index=X.index, name="env_group")


def vm_label(env_group):
    """Short label: the creation date of the VM's volume GUID, or the group name."""
    s = pd.Series(env_group)
    return s.str.extract(r"VM:(\d{4}-\d{2}-\d{2})")[0].fillna(s).values
