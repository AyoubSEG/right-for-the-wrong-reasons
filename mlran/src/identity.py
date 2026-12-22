# src/identity.py
# ============================================================
#  Environment-identity tokens in behavioural reports
#
#  A capture environment leaves identifiers that say WHICH machine
#  ran the sample, not WHAT the sample did:
#    * machine / domain account SIDs   S-1-5-21-<a>-<b>-<c>-<rid>
#    * time-based (version-1) UUIDs    e.g. volume GUIDs under
#      MountPoints2, NetBT adapter GUIDs — they embed their creation
#      time and a node id, so they differ between VM builds
#    * host / user names, MAC addresses (patterns below)
#  Well-known COM CLSIDs and Windows class GUIDs are random (v4) or
#  fixed by Microsoft and are NOT identity tokens.
# ============================================================

import re
from datetime import datetime, timedelta, timezone

SID_RE = re.compile(r"S-1-5-21-\d+-\d+-\d+(?:-\d+)?", re.I)
UUID_RE = re.compile(r"\{?([0-9a-f]{8})-([0-9a-f]{4})-([0-9a-f]{4})-([0-9a-f]{4})-([0-9a-f]{12})\}?", re.I)
MAC_RE = re.compile(r"\b(?:[0-9a-f]{2}[:-]){5}[0-9a-f]{2}\b", re.I)
HOST_RE = re.compile(r"\b(?:DESKTOP|WIN|LAPTOP)-[A-Z0-9]{6,}\b")

_GREGORIAN_EPOCH = datetime(1582, 10, 15, tzinfo=timezone.utc)


def uuid_v1_time(text):
    """Creation time of the first version-1 UUID in `text`, else None."""
    for m in UUID_RE.finditer(text):
        tl, tm, th, _, _ = m.groups()
        if th[0] != "1":                       # version nibble
            continue
        ticks = (int(th[1:], 16) << 48) | (int(tm, 16) << 32) | int(tl, 16)
        return _GREGORIAN_EPOCH + timedelta(microseconds=ticks / 10)
    return None


MIN_IDENTITY_YEAR = 2012   # v1 UUIDs older than this are Microsoft-baked constants
                           # (device-class GUIDs, CLSIDs, the Windows 7 RTM image)


def identity_tokens(feature_name, min_year=MIN_IDENTITY_YEAR):
    """Return the list of identity tokens found in a feature name."""
    toks = [m.group(0).upper() for m in SID_RE.finditer(feature_name)]
    for m in UUID_RE.finditer(feature_name):
        if m.group(3)[0] != "1":               # v1 = machine-generated, time-based
            continue
        t = uuid_v1_time(m.group(0))
        if t is not None and t.year >= min_year:
            toks.append("{" + "-".join(m.groups()).lower() + "}")
    toks += [m.group(0).lower() for m in MAC_RE.finditer(feature_name)]
    toks += [m.group(0) for m in HOST_RE.finditer(feature_name)]
    return toks


def sid_machine_part(sid):
    """Machine/domain identifier of a SID (drops the trailing RID)."""
    parts = sid.split("-")
    return "-".join(parts[:7]) if len(parts) >= 7 else sid
