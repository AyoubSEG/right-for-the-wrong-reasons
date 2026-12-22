# experiments/attack_extract.py
# ============================================================
#  Extract the parts of MITRE ATT&CK Enterprise used by the study from
#  the official STIX bundle (github.com/mitre-attack/attack-stix-data,
#  enterprise-attack/enterprise-attack.json), so the project does not
#  depend on the 55 MB file:
#
#    data/attack/techniques.csv            id, name, tactics, revoked/deprecated
#    data/attack/software_techniques.csv   software id, name, technique id
#    data/attack/family_software.csv       MLRan family → ATT&CK software
#    data/attack/VERSION.txt
#
#  python experiments/attack_extract.py <path to enterprise-attack.json>
# ============================================================
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "attack"

# MLRan family → ATT&CK software, matched on name/aliases and checked by hand
# (substring matches such as locker→AvosLocker, mira→MirageFox, sage→MESSAGETAP
# were rejected). LockBit maps to both LockBit 2.0 and 3.0 (union).
FAMILY_SOFTWARE = {
    "akira": ["S1129"], "avoslocker": ["S1053"], "blackbasta": ["S1070"], "blackcat": ["S1068"],
    "clop": ["S0611"], "conti": ["S0575"], "deathransom": ["S0616"], "egregor": ["S0554"],
    "lockbit": ["S1199", "S1202"], "lockergoga": ["S0372"], "maze": ["S0449"], "play": ["S1162"],
    "revil": ["S0496"], "royal": ["S1073"], "ryuk": ["S0446"], "samsam": ["S0370"],
    "wannacry": ["S0366"], "wastedlocker": ["S0612"],
}


def ext_id(o):
    for r in o.get("external_references", []):
        if r.get("source_name") == "mitre-attack":
            return r.get("external_id")
    return None


def main(path):
    b = json.loads(Path(path).read_text(encoding="utf-8"))
    objs = b["objects"]
    version = next(o.get("x_mitre_version") for o in objs if o["type"] == "x-mitre-collection")
    by_id = {o["id"]: o for o in objs}
    tech = [dict(technique=ext_id(o), name=o["name"],
                 tactics=";".join(p["phase_name"] for p in o.get("kill_chain_phases", [])),
                 revoked=bool(o.get("revoked")), deprecated=bool(o.get("x_mitre_deprecated")))
            for o in objs if o["type"] == "attack-pattern"]
    T = pd.DataFrame(tech).sort_values("technique")
    rows = []
    for r in objs:
        if r["type"] != "relationship" or r.get("relationship_type") != "uses" or r.get("revoked"):
            continue
        s, t = by_id.get(r["source_ref"]), by_id.get(r["target_ref"])
        if not s or not t or s["type"] not in ("malware", "tool") or t["type"] != "attack-pattern":
            continue
        if t.get("revoked") or t.get("x_mitre_deprecated"):
            continue
        rows.append(dict(software=ext_id(s), software_name=s["name"], technique=ext_id(t)))
    S = pd.DataFrame(rows).drop_duplicates().sort_values(["software", "technique"])
    OUT.mkdir(parents=True, exist_ok=True)
    T.to_csv(OUT / "techniques.csv", index=False)
    S.to_csv(OUT / "software_techniques.csv", index=False)
    names = S.drop_duplicates("software").set_index("software").software_name
    F = pd.DataFrame([dict(family=f, software=s, software_name=names.get(s, "?"),
                           n_techniques=int((S.software == s).sum()))
                      for f, ss in FAMILY_SOFTWARE.items() for s in ss])
    F.to_csv(OUT / "family_software.csv", index=False)
    (OUT / "VERSION.txt").write_text(f"ATT&CK Enterprise {version} (attack-stix-data, enterprise-attack.json)\n",
                                     encoding="utf-8")
    print(f"ATT&CK {version}: {len(T)} techniques, {S.software.nunique()} software with techniques")
    print(F.to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
