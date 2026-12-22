# tests/test_ontology.py — python -m pytest -q tests/
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pytest

from src.ontology_mlran import classify, all_technique_ids, build_from_names
from src.verifier import BinaryVerifier
from src.identity import identity_tokens, uuid_v1_time

TECH = ROOT / "attack" / "techniques.csv"


@pytest.mark.skipif(not TECH.exists(), reason="run experiments/attack_extract.py first")
def test_every_technique_exists_in_attack_v20():
    T = pd.read_csv(TECH).set_index("technique")
    for t in all_technique_ids():
        assert t in T.index, t
        assert not T.loc[t, "revoked"] and not T.loc[t, "deprecated"], t


def test_classify_natures():
    assert classify("REG:OPENED:HKEY_USERS\\S-1-5-21-349486357-1417008628-870289929-500\\Software")["kind"] == "ENV_IDENTITY"
    assert classify("FILE:EXISTS:c:\\python27\\dlls\\_ctypes.pyd")["kind"] == "SANDBOX_ARTIFACT"
    assert classify("FILE:EXISTS:c:\\agent.py")["kind"] == "SANDBOX_ARTIFACT"
    assert classify("SYSTEM:MUTEX:global\\_msiexecute")["kind"] == "PROVENANCE"
    assert classify("SIGNATURE:ransomware_shadowcopy")["ttps"] == ["T1490"]
    assert classify("SIGNATURE:antisandbox_cuckoo_files")["kind"] == "BEHAVIOUR"   # evasion is behaviour
    assert classify("REG:WRITTEN:HKEY_CURRENT_USER\\Software\\Microsoft\\Windows\\CurrentVersion\\Run\\x")["ttps"] == ["T1547.001"]
    assert classify("REG:READ:HKEY_LOCAL_MACHINE\\SOFTWARE\\Microsoft\\x")["kind"] == "CONTEXTUAL"
    assert classify("DIRECTORY:ENUMERATED:c:\\users\\*")["ttps"] == ["T1083"]


def test_names_with_hash_keep_their_nature():
    # "#" inside a real name must not cut it; only the "#<column id>" suffix of repeated names is removed
    names = ["FILE:RECREATED:\\??\\storage#volume#{748d58ea-7f9a-11ef-945b-806e6f6e6963}#0000000000100000#{53f5630d-b6bf-11d0-94f2-00a0c91efb8b}",
             "FILE:RECREATED:\\??\\ide#cdromvbox_cd-rom_____#5&106af171&0&1.0.0#{53f5630d-b6bf-11d0-94f2-00a0c91efb8b}",
             "FILE:EXISTS:c:\\agent.py#2185001"]
    kinds = [r["kind"] for r in build_from_names(names)]
    assert kinds == ["ENV_IDENTITY", "SANDBOX_ARTIFACT", "SANDBOX_ARTIFACT"]


def test_old_guids_are_not_identity():
    # Windows 7 RTM image GUID (2009) is a Microsoft constant, not a machine identity
    assert identity_tokens("SYSTEM:GUID:{56fdf344-fd6d-11d0-958a-006097c9a090}") == []
    assert uuid_v1_time("{56fdf344-fd6d-11d0-958a-006097c9a090}").year < 2012


def test_verifier_presence_semantics():
    names = ["API:WriteProcessMemory", "SYSTEM:DLL_LOADED:imm32.dll", "FILE:EXISTS:c:\\agent.py"]
    onto = pd.DataFrame(build_from_names(names))
    v = BinaryVerifier(onto, top_n=3)
    E = np.array([[2.0, 1.0, 1.0], [2.0, 1.0, 1.0]])
    X = np.array([[1, 1, 1], [0, 1, 1]])
    r = v.reason(E, X)
    assert r.rule[0] == "R4" and r.techniques[0] == "T1055" and abs(r.ssr[0] - 0.5) < 1e-9
    assert r.rule[1] == "R6" and r.share_counter_semantic[1] == 0.5 and r.share_sandbox[1] == 0.25
