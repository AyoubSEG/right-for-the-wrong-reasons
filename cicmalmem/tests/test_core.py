# tests/test_core.py — fast correctness tests (python -m pytest -q)
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pytest

from src.config import DATASET_FILE
from src.symbolic.attck_kb import FEATURE_KB, TECHNIQUES, TTP_TO_CIA
from src.symbolic.reasoner import SymbolicReasoner

FEATS = ["malfind.ninjections", "handles.nfile", "pslist.nproc", "svcscan.nactive",
         "callbacks.ncallbacks"]
TH = dict(up={f: 10.0 for f in FEATS}, down={f: 5.0 for f in FEATS},
          median={f: 7.0 for f in FEATS}, q_up=.9, q_dn=.1, n_ref=100)


def make(confounded=()):
    r = SymbolicReasoner(FEATS, ["Benign", "Spyware", "Ransomware", "Trojan"],
                         ref_index=0, ransomware_index=2, top_n=5)
    return r.fit(TH, confounded)


def one(r, e, x, pred, proba=None):
    proba = proba if proba is not None else np.eye(4)[pred] * .9 + .025
    return r.reason_batch(np.array([e]), pd.DataFrame([x], columns=FEATS), [pred], [proba])[0]


# ── knowledge base integrity ─────────────────────────────────
def test_kb_techniques_known_and_cia_defined():
    for f, kb in FEATURE_KB.items():
        assert kb["kind"] in ("indicator", "contextual"), f
        for t in kb["ttps"]:
            assert t in TECHNIQUES, (f, t)
            assert t in TTP_TO_CIA, t
        if kb["kind"] == "indicator":
            assert kb["direction"] in ("up", "down") and kb["strength"] in ("strong", "medium", "weak")


def test_kb_covers_all_55_dataset_features():
    assert len(FEATURE_KB) == 55


# ── reasoner semantics ───────────────────────────────────────
def test_elevated_indicator_is_grounded():
    r = one(make(), [3, 0, 0, 0, 0], [50, 1, 1, 9, 1], pred=2)   # injections 50 > ref 10
    assert r["rule"] == "R4" and "T1055" in r["grounded_ttps"] and r["ssr"] == 1.0


def test_depressed_value_is_counter_semantic_not_grounded():
    r = one(make(), [3, 0, 0, 0, 0], [1, 1, 1, 9, 1], pred=2)    # injections 1 < ref 10
    assert r["rule"] == "R6" and not r["grounded_ttps"]
    assert r["evidence"][0]["status"] == "COUNTER_SEMANTIC"


def test_down_indicator_and_confounding():
    e, x = [0, 0, 0, 3, 0], [1, 1, 1, 2, 1]                       # running services 2 < ref_down 5
    assert "T1489" in one(make(), e, x, pred=2)["grounded_ttps"]
    rc = one(make(confounded={"svcscan.nactive"}), e, x, pred=2)
    assert rc["rule"] == "R6" and rc["evidence"][0]["status"] == "CONFOUNDED"


def test_registered_service_count_is_contextual_unless_naive_override():
    """svcscan.nservices must not ground T1489 (stopping is not unregistering)."""
    from src.symbolic.attck_kb import NAIVE_KB_OVERRIDES
    feats = ["svcscan.nservices", "pslist.nproc"]
    th = dict(up={f: 10.0 for f in feats}, down={f: 5.0 for f in feats})
    args = (np.array([[3.0, 0.0]]), pd.DataFrame([[2, 1]], columns=feats), [1], [np.array([.1, .9])])
    r = SymbolicReasoner(feats, ["Benign", "Malware"], top_n=2).fit(th).reason_batch(*args)[0]
    assert r["rule"] == "R6" and r["evidence"][0]["status"] == "CONTEXTUAL"
    rn = SymbolicReasoner(feats, ["Benign", "Malware"], top_n=2,
                          kb_overrides=NAIVE_KB_OVERRIDES).fit(th).reason_batch(*args)[0]
    assert "T1489" in rn["grounded_ttps"]


def test_family_profiles_are_sourced():
    from src.symbolic.attck_kb import RANSOMWARE_FAMILY_PROFILES, FAMILY_PROFILE_SOURCE
    assert set(RANSOMWARE_FAMILY_PROFILES) == set(FAMILY_PROFILE_SOURCE)
    for prof in RANSOMWARE_FAMILY_PROFILES.values():
        assert all(t in TECHNIQUES for t in prof)


def test_contextual_feature_never_grounds():
    r = one(make(), [0, 0, 3, 0, 0], [1, 1, 999, 9, 1], pred=1)
    assert r["rule"] == "R6" and r["evidence"][0]["status"] == "CONTEXTUAL"


def test_benign_rules():
    assert one(make(), [-3, -1, -1, 0, 0], [1, 1, 1, 9, 1], pred=0)["rule"] == "R1"
    assert one(make(), [3, 1, 1, 0, 0], [1, 1, 1, 9, 1], pred=0)["rule"] == "R2"


def test_ransomware_tag():
    r = one(make(), [3, 0, 0, 0, 0], [50, 1, 1, 9, 1], pred=2)
    assert r["ransomware_tag"] == "WEAK"            # T1055 only (k=2 needed)
    r = one(make(), [3, 2, 0, 0, 0], [50, 99, 1, 9, 1], pred=2)
    assert r["ransomware_tag"] == "CORROBORATED"    # T1055 + T1486/T1083


# ── data protocol (needs the CSV) ────────────────────────────
needs_data = pytest.mark.skipif(not Path(DATASET_FILE).exists(), reason="dataset not in data/")


@needs_data
def test_group_split_is_binary_disjoint_and_lofo_excludes_family():
    from src.preprocessing import load_dataset, group_split, leave_one_family_out
    df = load_dataset(DATASET_FILE, verbose=False)
    s = group_split(df, "multiclass")
    assert s.check_disjoint()
    s2, mask = leave_one_family_out(df, "multiclass", "Conti")
    assert "Conti" not in set(s2.meta_train.family) and mask.sum() > 0


@needs_data
def test_benign_provenance():
    """Every malware row is ratio-consistent; most benign rows are synthetic."""
    from src.preprocessing import load_dataset, ratio_consistent, real_only
    df = load_dataset(DATASET_FILE, verbose=False)
    mal, ben = df[df.cls != "Benign"], df[df.cls == "Benign"]
    assert ratio_consistent(mal).all() and (mal.origin == "real").all()
    real = ben[ben.origin == "real"]
    assert ratio_consistent(real).all() and 1000 < len(real) < 3000
    assert ratio_consistent(ben[ben.origin == "synthetic"]).mean() < 0.02
    assert (real_only(df).origin == "real").all()


@needs_data
def test_malice_evidence_sign_consistent_between_tasks():
    """Binary and multiclass models must agree on which side is 'malicious'."""
    from src.preprocessing import load_dataset, group_split
    from src.pipeline.framework import AuditPipeline
    df = load_dataset(DATASET_FILE, verbose=False)
    for task in ("binary", "multiclass"):
        s = group_split(df, task)
        fw = AuditPipeline(task, "xgboost", verbose=False).fit(s)
        idx = np.r_[np.where(s.y_test.values == 0)[0][:200], np.where(s.y_test.values != 0)[0][:200]]
        E = fw.explainer.malice_evidence(s.X_test.iloc[idx]).sum(1)
        assert E[:200].mean() < 0 < E[200:].mean(), task
