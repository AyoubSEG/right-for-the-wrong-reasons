# src/report_parse.py
# ============================================================
#  Parse the text reports written by experiments/case_studies.py
#  (results/case_studies.txt) into dictionaries, for the figure of
#  example reports and the supplementary tables (9 Dec 2026).
# ============================================================
import re
from pathlib import Path

STATUS_LABEL = {"GROUNDED": "grounded", "COUNTER_SEMANTIC": "counter-semantic", "CONTEXTUAL": "context",
                "CONFOUNDED": "confounded", "REF_SUPPORT": "towards reference"}
VERDICT_LABEL = {"R4": "R4 grounded", "R5": "R5 partially grounded", "R6": "R6 no ATT&CK-consistent evidence"}

_FEAT = re.compile(r"^\s{3}(\S+)\s+(\S+)\s+([+-]\d+\.\d+)\s+([A-Z_]+)\s+(\S+)\s*(ref([<>])(\S+))?\s*$")
_TECH = re.compile(r"^\s{3}(T\d{4}(?:\.\d{3})?)\s+(.+?)\s+w=\S+\s+\[(\w+)\]\s+via\s+(.+?)\s*$")


def parse_reports(path):
    text = Path(path).read_text(encoding="utf-8")
    out = []
    for block in re.split(r"(?m)^#### ", text)[1:]:
        lines = block.split("\n")
        head = lines[0].strip()
        r = dict(title=head, family=head.split(" — ")[0].strip() if " — " in head else head,
                 task=head.split(" — ")[1].strip() if " — " in head else "", features=[], techniques=[])
        mode = None
        for l in lines[1:]:
            m = re.search(r"Model prediction\s*:\s*(\w+)\s*\(p = ([\d.]+)\)", l)
            if m:
                r["prediction"], r["p"] = m.group(1), float(m.group(2))
            m = re.search(r"Symbolic verdict\s*:\s*(R\d)", l)
            if m:
                r["verdict"] = m.group(1)
            m = re.search(r"Malice ratio .*?:\s*([\d.]+)\s+Semantic support SSR\s*:\s*([\d.]+)", l)
            if m:
                r["rho"], r["ssr"] = float(m.group(1)), float(m.group(2))
            if "Top evidence" in l:
                mode = "feat"
                continue
            if "Grounded ATT&CK techniques" in l:
                mode = "tech"
                continue
            if l.strip().startswith(("Not assessable", "CIA impact", "Composition", "Interpretation", "====")):
                if l.strip().startswith("Composition"):
                    r["composition"] = l.split(":", 1)[1].strip()
                mode = None
                continue
            if mode == "feat":
                m = _FEAT.match(l)
                if m:
                    r["features"].append(dict(feature=m.group(1), value=m.group(2), e=float(m.group(3)),
                                              status=m.group(4), techniques=m.group(5).replace("—", ""),
                                              ref=(m.group(7), m.group(8)) if m.group(6) else None))
            elif mode == "tech":
                m = _TECH.match(l)
                if m:
                    r["techniques"].append(dict(id=m.group(1), name=m.group(2).strip(), strength=m.group(3),
                                                via=m.group(4).strip()))
        out.append(r)
    return out
