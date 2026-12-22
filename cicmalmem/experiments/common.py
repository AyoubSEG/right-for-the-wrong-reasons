# experiments/common.py — shared helpers for all experiments
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
# Windows consoles and redirected output may not be UTF-8 (█, ρ, ≥ in the logs)
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd

from src.config import DATASET_FILE, RESULTS_DIR
from src.preprocessing import load_dataset


def parse_args(desc):
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--csv", default=str(DATASET_FILE), help="path to Obfuscated-MalMem2022.csv")
    ap.add_argument("--quick", action="store_true", help="smaller/faster run for testing")
    return ap.parse_args()


def get_data(args):
    return load_dataset(args.csv)


def save_json(obj, name):
    path = RESULTS_DIR / name
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_default)
    print(f"  → {path.relative_to(ROOT)}")
    return path


def save_csv(df, name, **kw):
    path = RESULTS_DIR / name
    df.to_csv(path, **kw)
    print(f"  → {path.relative_to(ROOT)}")
    return path


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (set, tuple)):
        return list(o)
    raise TypeError(type(o))


def banner(title):
    print("\n" + "█" * 70 + f"\n  {title}\n" + "█" * 70)
    return time.time()
