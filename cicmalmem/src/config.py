# src/config.py
# ============================================================
#  CIC-MalMem-2022 audit — Central configuration
#  Dataset: CIC-MalMem-2022 (Obfuscated-MalMem2022.csv)
#
#  The ATT&CK knowledge base (feature semantics, techniques,
#  CIA mapping, family profiles) lives in src/symbolic/attck_kb.py
# ============================================================

from pathlib import Path

# ── Paths ────────────────────────────────────────────────────
ROOT_DIR    = Path(__file__).resolve().parent.parent
DATA_DIR    = ROOT_DIR.parent / "data"           # repository-level data folder
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = ROOT_DIR / "figures"
MODELS_DIR  = RESULTS_DIR / "models"

for _d in (RESULTS_DIR, FIGURES_DIR, MODELS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

DATASET_FILE = DATA_DIR / "Obfuscated-MalMem2022.csv"

# ── Labels ───────────────────────────────────────────────────
CLASS_NAMES_BINARY     = ["Benign", "Malware"]
CLASS_NAMES_MULTICLASS = ["Benign", "Spyware", "Ransomware", "Trojan"]
MULTICLASS_MAP         = {n: i for i, n in enumerate(CLASS_NAMES_MULTICLASS)}

RANSOMWARE_FAMILIES = ["Ako", "Conti", "Maze", "Pysa", "Shade"]

# Supported tasks
#   binary                 Benign (0) vs Malware (1)
#   multiclass             Benign / Spyware / Ransomware / Trojan
#   ransomware_vs_malware  Other malware (0) vs Ransomware (1)
#                          → environment-controlled task: all malware
#                            was captured in the same sandbox, so the
#                            benign/malware capture artifact cannot help.
#   ransomware_family      Ako / Conti / Maze / Pysa / Shade (ransomware only)
TASKS = ["binary", "multiclass", "ransomware_vs_malware", "ransomware_family"]

TASK_CLASS_NAMES = {
    "binary"               : CLASS_NAMES_BINARY,
    "multiclass"           : CLASS_NAMES_MULTICLASS,
    "ransomware_vs_malware": ["OtherMalware", "Ransomware"],
    "ransomware_family"    : RANSOMWARE_FAMILIES,
}

# Index of the "benign" reference class per task (None = no benign class)
TASK_BENIGN_INDEX = {
    "binary"               : 0,
    "multiclass"           : 0,
    "ransomware_vs_malware": 0,   # reference = other malware (same environment)
    "ransomware_family"    : None,
}

# ── Evaluation protocol ──────────────────────────────────────
# Primary protocol: binary-disjoint (group) split — every memory
# snapshot of one malware binary goes entirely to train OR test.
TEST_SIZE    = 0.20
RANDOM_STATE = 42
N_FOLDS      = 5

# ── Learning component ───────────────────────────────────────
MODELS = {
    "xgboost": dict(n_estimators=200, max_depth=6, learning_rate=0.1,
                    subsample=0.8, colsample_bytree=0.8,
                    random_state=RANDOM_STATE, n_jobs=-1),
    "random_forest": dict(n_estimators=200, max_depth=None,
                          random_state=RANDOM_STATE, n_jobs=-1),
    "mlp": dict(hidden_layer_sizes=(128, 64), activation="relu",
                alpha=1e-4, learning_rate_init=1e-3, max_iter=200,
                early_stopping=True, random_state=RANDOM_STATE),
    "logreg": dict(max_iter=2000, random_state=RANDOM_STATE),
    "svm": dict(kernel="rbf", probability=True, random_state=RANDOM_STATE),
}
SVM_MAX_TRAIN = 5_000    # RBF-SVM is O(n^2): trained on a stratified subsample (documented)

# ── Symbolic layer (v4: sign- AND value-aware grounding) ─────
TOP_N_EVIDENCE        = 10    # top features (by |malice SHAP|) inspected per sample
REFERENCE_QUANTILE_UP = 0.90  # "elevated" = above this quantile of the reference population
REFERENCE_QUANTILE_DN = 0.10  # "depressed" = below this quantile (direction='down' indicators)

BENIGN_GATE      = 0.25  # malice ratio below this → prediction is benign-consistent
FN_GUARD_RATIO   = 0.50  # benign prediction with malice ratio ≥ this → review (possible FN)
GROUNDED_SSR     = 0.50  # semantic-support ratio for a GROUNDED malicious verdict
RANSOMWARE_TTP_K = 2     # grounded ransomware-core techniques for the ransomware tag

STRENGTH_WEIGHT = {"strong": 1.0, "medium": 0.6, "weak": 0.3}

# Environment-invariance test (EIT) — flags features whose benign→malware
# shift is identical across unrelated malware families (capture artifact)
EIT_MIN_SEPARABILITY = 0.50  # |2·AUC − 1| between benign and malware ≥ this
EIT_MAX_DISPERSION   = 0.10  # IQR(family medians) / |median shift| ≤ this
