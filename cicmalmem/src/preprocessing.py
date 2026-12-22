# src/preprocessing.py
# ============================================================
#  CIC-MalMem-2022 audit — Data loading and evaluation protocols
#  Dataset: CIC-MalMem-2022 (Obfuscated-MalMem2022.csv)
#
#  Category strings look like  "Ransomware-Maze-<sha256>-3.raw":
#     class   = Ransomware      (Benign / Spyware / Ransomware / Trojan)
#     family  = Maze            (15 malware families)
#     binary  = <sha256>        (one malware sample; the hash ALONE is the group key,
#               because 19 binaries are listed under two families, Emotet and another
#               (366 rows): until 1 Dec 2026 the key was category-family-hash, which
#               could put the dumps of these binaries on both sides of a split)
#     n       = snapshot index  (~10 memory dumps per binary)
#
#  PROTOCOL NOTE. Random row splits put snapshots of the SAME binary
#  in train and test (leakage). All experiments use binary-disjoint
#  (group) splits.
#
#  BENIGN SIDE. Benign rows carry no identifier, and ~95 % of them are
#  synthetic interpolations of ~1,535 real captures (see benign_origin).
#  A group split is therefore leak-free on the MALWARE side only: a
#  synthetic benign test row can sit between two benign training rows.
#  experiments/exp9_benign_provenance.py repeats the key measurements
#  with the real benign rows only. The old "temporal" split was removed: the CSV is
#  sorted by class, so a row-order split is a class hold-out, not time.
# ============================================================

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import (GroupShuffleSplit, GroupKFold,
                                     StratifiedKFold, train_test_split)
from sklearn.preprocessing import StandardScaler

from src.config import (DATASET_FILE, MULTICLASS_MAP, RANSOMWARE_FAMILIES,
                        TASK_CLASS_NAMES, TEST_SIZE, RANDOM_STATE, N_FOLDS)

META_COLS = ["Category", "Class", "cls", "family", "group", "origin", "raw_index"]

# Ratio identities that every genuine VolMemLyzer row satisfies: an "average"
# column is a ratio of two integer counts. All 29,298 malware rows satisfy
# them; only the first ~1,535 benign rows of the CSV do. The other ~27,760
# benign rows are interpolations (consistent with the SMOTE oversampling of
# the benign class reported for this dataset): their count columns were
# rounded, their average columns were not.
def ratio_consistent(df: pd.DataFrame) -> np.ndarray:
    """True for rows whose average columns are exact ratios of their counts."""
    def near_int(x, tol):
        x = np.asarray(x, dtype=float)
        return np.abs(x - np.round(x)) < tol
    with np.errstate(divide="ignore", invalid="ignore"):
        ok = (near_int(df["handles.nhandles"] / df["handles.avg_handles_per_proc"], 1e-3)
              & near_int(df["dlllist.ndlls"] / df["dlllist.avg_dlls_per_proc"], 1e-3)
              & near_int(df["pslist.avg_threads"] * df["pslist.nproc"], 1e-2)
              & near_int(df["pslist.avg_handlers"] * df["pslist.nproc"], 1e-2))
    return np.asarray(ok)


def benign_origin(df_raw: pd.DataFrame) -> np.ndarray:
    """Label every row 'real' or 'synthetic' (file order must be untouched).

    Benign rows before the first ratio-inconsistent benign row are real
    captures; benign rows from that point on are synthetic (a few of them
    pass the identities by chance, which is why position decides).
    Malware rows are always 'real'.
    """
    origin = np.full(len(df_raw), "real", dtype=object)
    ben = np.where((df_raw["Class"] == "Benign").values)[0]
    ok = ratio_consistent(df_raw.iloc[ben])
    if not ok.all():
        origin[ben[int(np.argmin(ok)):]] = "synthetic"
    return origin


def load_dataset(csv_path=DATASET_FILE, verbose=True) -> pd.DataFrame:
    """Load the CSV, derive class / family / binary-group columns, clean."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {csv_path}\n"
            "Download CIC-MalMem-2022 from https://www.unb.ca/cic/datasets/malmem-2022.html "
            "and place Obfuscated-MalMem2022.csv in data/ (or pass --csv).")
    df = pd.read_csv(csv_path)
    n0 = len(df)
    df["origin"] = benign_origin(df)          # before any row is dropped
    raw_cols = [c for c in df.columns if c != "origin"]
    df["raw_index"] = np.arange(n0)           # row position in the original CSV
    df = df.drop_duplicates(subset=raw_cols).reset_index(drop=True)

    parts = df["Category"].str.split("-")
    df["cls"] = parts.str[0]
    df["family"] = np.where(df["cls"] == "Benign", "Benign", parts.str[1])
    # Binary identity = the hash alone (19 hashes are listed under two families);
    # benign rows carry no identifier → one group per row
    df["group"] = np.where(df["cls"] == "Benign",
                           "benign_" + df.index.astype(str),
                           parts.str[2])

    feats = [c for c in df.columns if c not in META_COLS]
    df[feats] = df[feats].replace([np.inf, -np.inf], np.nan)
    if df[feats].isna().any().any():
        df[feats] = df[feats].fillna(df[feats].median())
    zero_var = [c for c in feats if df[c].nunique() <= 1]
    df = df.drop(columns=zero_var)

    if verbose:
        print(f"  Loaded {n0:,} rows → {len(df):,} after removing {n0 - len(df):,} exact duplicates")
        print(f"  Dropped zero-variance columns: {zero_var}")
        print(f"  Malware binaries: {df.loc[df.cls != 'Benign', 'group'].nunique():,} | "
              f"features: {len(feature_columns(df))}")
        ben = df[df.cls == "Benign"]
        print(f"  Benign rows: {len(ben):,} — real captures {int((ben.origin == 'real').sum()):,}, "
              f"synthetic (interpolated) {int((ben.origin == 'synthetic').sum()):,}")
    df.attrs["dropped_zero_variance"] = zero_var
    return df


def feature_columns(df):
    return [c for c in df.columns if c not in META_COLS]


def real_only(df: pd.DataFrame) -> pd.DataFrame:
    """Drop the synthetic benign rows (keeps every malware row)."""
    return df[df["origin"] == "real"].reset_index(drop=True)


def make_task(df: pd.DataFrame, task: str):
    """Return (frame restricted to the task's rows, integer labels)."""
    if task == "binary":
        d = df
        y = (d["cls"] != "Benign").astype(int)
    elif task == "multiclass":
        d = df
        y = d["cls"].map(MULTICLASS_MAP).astype(int)
    elif task == "ransomware_vs_malware":
        d = df[df["cls"] != "Benign"]
        y = (d["cls"] == "Ransomware").astype(int)
    elif task == "ransomware_family":
        d = df[df["cls"] == "Ransomware"]
        y = d["family"].map({f: i for i, f in enumerate(RANSOMWARE_FAMILIES)}).astype(int)
    else:
        raise ValueError(f"Unknown task {task!r}; choose from {list(TASK_CLASS_NAMES)}")
    d = d.reset_index(drop=True)
    return d, pd.Series(y.values, name="label")


class Split:
    """Container for one train/test split (scaled + raw + metadata)."""

    def __init__(self, d, y, tr, te, task):
        feats = feature_columns(d)
        self.task = task
        self.feature_names = feats
        self.class_names = TASK_CLASS_NAMES[task]
        self.scaler = StandardScaler().fit(d.loc[tr, feats])
        self.X_train_raw = d.loc[tr, feats].reset_index(drop=True)
        self.X_test_raw = d.loc[te, feats].reset_index(drop=True)
        self.X_train = pd.DataFrame(self.scaler.transform(self.X_train_raw), columns=feats)
        self.X_test = pd.DataFrame(self.scaler.transform(self.X_test_raw), columns=feats)
        self.y_train = y.iloc[tr].reset_index(drop=True)
        self.y_test = y.iloc[te].reset_index(drop=True)
        mcols = [c for c in ["Category", "cls", "family", "group", "origin"] if c in d.columns]
        self.meta_train = d.loc[tr, mcols].reset_index(drop=True)
        self.meta_test = d.loc[te, mcols].reset_index(drop=True)

    def check_disjoint(self):
        overlap = set(self.meta_train["group"]) & set(self.meta_test["group"])
        assert not overlap, f"LEAKAGE: {len(overlap)} binaries in both train and test"
        return True

    def summary(self):
        tr = self.y_train.value_counts().sort_index()
        te = self.y_test.value_counts().sort_index()
        rows = [f"    {self.class_names[i]:14s} train={tr.get(i, 0):>6,}  test={te.get(i, 0):>6,}"
                for i in range(len(self.class_names))]
        return "\n".join(rows)


def group_split(df, task, test_size=TEST_SIZE, seed=RANDOM_STATE) -> Split:
    """Binary-disjoint train/test split (primary protocol)."""
    d, y = make_task(df, task)
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    tr, te = next(gss.split(d, y, groups=d["group"]))
    s = Split(d, y, tr, te, task)
    s.check_disjoint()
    return s


def group_kfold_indices(df, task, n_splits=N_FOLDS, seed=RANDOM_STATE):
    """(task frame, labels, [(train idx, test idx), ...]) of the binary-disjoint folds.

    Single source of the fold assignment: group_kfold() and the exported
    split files (experiments/export_splits.py) both use it.
    """
    d, y = make_task(df, task)
    # Shuffle group order so folds are not alphabetical by family
    rng = np.random.RandomState(seed)
    uniq = d["group"].unique()
    perm = dict(zip(uniq, rng.permutation(len(uniq))))
    g = d["group"].map(perm).values
    return d, y, list(GroupKFold(n_splits=n_splits).split(d, y, groups=g))


def group_kfold(df, task, n_splits=N_FOLDS, seed=RANDOM_STATE):
    """Yield binary-disjoint folds (shuffled GroupKFold)."""
    d, y, folds = group_kfold_indices(df, task, n_splits, seed)
    for tr, te in folds:
        s = Split(d, y, tr, te, task)
        s.check_disjoint()
        yield s


def leaky_random_kfold(df, task, n_splits=N_FOLDS, seed=RANDOM_STATE):
    """Stratified random K-fold IGNORING binary identity.

    Used ONLY to quantify the inflation caused by snapshot leakage —
    this is the protocol most published CIC-MalMem-2022 results use.
    """
    d, y = make_task(df, task)
    for tr, te in StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(d, y):
        yield Split(d, y, tr, te, task)


def leave_one_family_out(df, task, family, test_size=TEST_SIZE, seed=RANDOM_STATE):
    """Train without ANY sample of `family`; test on that family + a
    binary-disjoint test portion of the remaining data.

    Returns (split, mask_heldout) where mask_heldout marks test rows
    belonging to the held-out family.
    """
    d, y = make_task(df, task)
    held = (d["family"] == family).values
    # a binary listed under two families leaves the training set when either is held out
    shared = d["group"].isin(set(d.loc[held, "group"])).values
    rest = np.where(~held & ~shared)[0]
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    tr_r, te_r = next(gss.split(d.iloc[rest], y.iloc[rest], groups=d["group"].iloc[rest]))
    tr = rest[tr_r]
    te = np.concatenate([rest[te_r], np.where(held)[0]])
    s = Split(d, y, tr, te, task)
    s.check_disjoint()
    mask = (s.meta_test["family"] == family).values
    return s, mask
