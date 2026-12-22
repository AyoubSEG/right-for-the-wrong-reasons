# src/symbolic/attck_kb.py
# ============================================================
#  CIC-MalMem-2022 audit — MITRE ATT&CK knowledge base
#
#  Every Volatility feature of CIC-MalMem-2022 is described by:
#    kind       'indicator'  → can evidence an ATT&CK technique
#               'contextual' → system-state / size measure, no
#                              technique semantics on its own
#    direction  'up'   → technique implies ELEVATED values
#               'down' → technique implies DEPRESSED values
#    ttps       ATT&CK technique IDs the indicator can evidence
#    strength   'strong' | 'medium' | 'weak'  (mapping confidence)
#    rationale  why the mapping holds (for the paper's KB table)
#
#  A technique is GROUNDED for a sample only if the feature both
#  (a) pushes the model away from benign (malice SHAP > 0) and
#  (b) its value deviates in `direction` beyond the reference
#      population quantile (see reasoner). Direction-blind mapping
#      (v3) produced semantically invalid explanations.
#
#  Technique IDs, names and tactics checked one by one on
#  attack.mitre.org on 2026-11-12 (site content ATT&CK v20.1): all 15
#  techniques below exist, none is deprecated or revoked, and the names
#  and tactics match. Since v19, TA0005 "Defense Evasion" is split into
#  "Stealth" and "Defense Impairment". Pin v20.1 in the paper.
# ============================================================

ATTCK_VERSION = "ATT&CK v20.1 (attack.mitre.org, checked 2026-11-12)"

TECHNIQUES = {
    "T1055"    : dict(name="Process Injection",
                      tactics=["Stealth", "Privilege Escalation"], verified=True),
    "T1620"    : dict(name="Reflective Code Loading",
                      tactics=["Stealth"], verified=True),
    "T1014"    : dict(name="Rootkit",
                      tactics=["Stealth"], verified=True),
    "T1480.002": dict(name="Execution Guardrails: Mutual Exclusion",
                      tactics=["Stealth"], verified=True),
    "T1112"    : dict(name="Modify Registry",
                      tactics=["Defense Impairment", "Persistence"], verified=True),
    "T1547.001": dict(name="Boot or Logon Autostart: Registry Run Keys / Startup Folder",
                      tactics=["Persistence", "Privilege Escalation"], verified=True),
    "T1547.006": dict(name="Boot or Logon Autostart: Kernel Modules and Extensions",
                      tactics=["Persistence", "Privilege Escalation"], verified=True),
    "T1543.003": dict(name="Create or Modify System Process: Windows Service",
                      tactics=["Persistence", "Privilege Escalation"], verified=True),
    "T1134.004": dict(name="Access Token Manipulation: Parent PID Spoofing",
                      tactics=["Stealth", "Privilege Escalation"], verified=True),
    "T1083"    : dict(name="File and Directory Discovery",
                      tactics=["Discovery"], verified=True),
    "T1486"    : dict(name="Data Encrypted for Impact",
                      tactics=["Impact"], verified=True),
    "T1489"    : dict(name="Service Stop",
                      tactics=["Impact"], verified=True),
    "T1071"    : dict(name="Application Layer Protocol",
                      tactics=["Command and Control"], verified=True),
    "T1490"    : dict(name="Inhibit System Recovery",
                      tactics=["Impact"], verified=True),
    "T1041"    : dict(name="Exfiltration Over C2 Channel",
                      tactics=["Exfiltration"], verified=True),
}


def _ind(ttps, strength, rationale, direction="up"):
    return dict(kind="indicator", direction=direction, ttps=list(ttps),
                strength=strength, rationale=rationale)


def _ctx(rationale):
    return dict(kind="contextual", direction=None, ttps=[], strength=None,
                rationale=rationale)


FEATURE_KB = {
    # ── pslist ───────────────────────────────────────────────
    "pslist.nproc"        : _ctx("Process count: system-size measure."),
    "pslist.nppid"        : _ind(["T1134.004"], "weak",
                                 "Unusually many distinct parent PIDs may reflect re-parented (spoofed) processes."),
    "pslist.avg_threads"  : _ctx("Average threads per process: workload measure."),
    "pslist.nprocs64bit"  : _ctx("64-bit process count (constant in this dataset)."),
    "pslist.avg_handlers" : _ctx("Average handles per process: workload measure."),
    # ── dlllist ──────────────────────────────────────────────
    "dlllist.ndlls"             : _ctx("Loaded DLL count: system-size measure."),
    "dlllist.avg_dlls_per_proc" : _ctx("DLLs per process: workload measure."),
    # ── handles ──────────────────────────────────────────────
    "handles.nhandles"            : _ctx("Total handle count: system-size measure."),
    "handles.avg_handles_per_proc": _ctx("Handles per process: workload measure."),
    "handles.nport"     : _ind(["T1071"], "weak",
                               "Port handles may reflect network/C2 activity (constant here → unobservable)."),
    "handles.nfile"     : _ind(["T1486", "T1083"], "weak",
                               "Mass file handles are consistent with bulk file access (encryption, discovery)."),
    "handles.nevent"    : _ctx("Event objects: generic synchronisation, workload measure."),
    "handles.ndesktop"  : _ctx("Desktop objects: session/UI measure."),
    "handles.nkey"      : _ind(["T1112", "T1547.001"], "weak",
                               "Many open registry keys are consistent with registry tampering / Run-key persistence."),
    "handles.nthread"   : _ind(["T1055"], "weak",
                               "Thread handles (incl. to foreign processes) are used by thread-hijacking injection."),
    "handles.ndirectory": _ind(["T1083"], "weak",
                               "Directory handles are consistent with file-system traversal."),
    "handles.nsemaphore": _ctx("Semaphores: generic synchronisation, workload measure."),
    "handles.ntimer"    : _ctx("Timers: generic, workload measure."),
    "handles.nsection"  : _ind(["T1055"], "weak",
                               "Section objects are used by mapping-based injection / hollowing."),
    "handles.nmutant"   : _ind(["T1480.002"], "weak",
                               "Mutexes are used by malware to avoid re-infection (ATT&CK T1480.002)."),
    # ── ldrmodules (DLLs unlinked from PEB lists) ────────────
    "ldrmodules.not_in_load"    : _ind(["T1055", "T1620"], "medium",
                                       "Modules missing from the PEB load list indicate injected/hidden code."),
    "ldrmodules.not_in_init"    : _ind(["T1055", "T1620"], "medium",
                                       "Modules missing from the PEB init list indicate injected/hidden code."),
    "ldrmodules.not_in_mem"     : _ind(["T1055", "T1620"], "medium",
                                       "Modules missing from the PEB memory list indicate injected/hidden code."),
    "ldrmodules.not_in_load_avg": _ind(["T1055", "T1620"], "medium", "Per-process rate of unlinked modules."),
    "ldrmodules.not_in_init_avg": _ind(["T1055", "T1620"], "medium", "Per-process rate of unlinked modules."),
    "ldrmodules.not_in_mem_avg" : _ind(["T1055", "T1620"], "medium", "Per-process rate of unlinked modules."),
    # ── malfind (injected / RWX memory) ──────────────────────
    "malfind.ninjections"     : _ind(["T1055", "T1620"], "strong",
                                     "Private executable regions flagged by malfind are the canonical injection artifact."),
    "malfind.commitCharge"    : _ind(["T1055"], "medium",
                                     "Committed size of suspicious regions."),
    "malfind.protection"      : _ind(["T1055", "T1620"], "strong",
                                     "PAGE_EXECUTE_READWRITE private memory is a strong injection indicator."),
    "malfind.uniqueInjections": _ind(["T1055"], "strong",
                                     "Distinct injected regions per process."),
    # ── psxview (cross-view: hidden processes) ───────────────
    **{f"psxview.not_in_{v}": _ind(["T1014"], "medium",
                                   f"Process absent from the {v} view but present elsewhere: DKOM-style hiding.")
       for v in ["pslist", "eprocess_pool", "ethread_pool", "pspcid_list",
                 "csrss_handles", "session", "deskthrd"]},
    **{f"psxview.not_in_{v}_false_avg": _ind(["T1014"], "weak",
                                             f"Per-process rate of {v}-view inconsistencies (noisier: exited processes).")
       for v in ["pslist", "eprocess_pool", "ethread_pool", "pspcid_list",
                 "csrss_handles", "session", "deskthrd"]},
    # ── modules (kernel modules) ─────────────────────────────
    "modules.nmodules": _ind(["T1547.006", "T1014"], "weak",
                             "Extra kernel modules are consistent with driver-based persistence/rootkits."),
    # ── svcscan (services) ───────────────────────────────────
    # CORRECTED (review of 2026-11): svcscan counts REGISTERED services. Stopping
    # a service (T1489) does not unregister it, so a lower count cannot evidence
    # Service Stop. The earlier "↓ nservices → T1489" entry is kept in
    # NAIVE_KB_OVERRIDES for the ratification analysis of exp3 only.
    "svcscan.nservices"   : _ctx("Registered-service count: installation/configuration measure. "
                                 "T1489 (v20.1) describes stopping or disabling services; neither "
                                 "removes a service record. Only deletion would lower this count, "
                                 "and the drop is identical in all 15 families, adware included."),
    "svcscan.kernel_drivers": _ind(["T1543.003", "T1014"], "weak",
                                   "Extra kernel-driver services are consistent with driver installation."),
    "svcscan.fs_drivers"    : _ind(["T1543.003"], "weak",
                                   "Extra file-system drivers (e.g., filter drivers)."),
    "svcscan.process_services": _ind(["T1543.003"], "weak",
                                     "Extra own-process services are consistent with service persistence."),
    "svcscan.shared_process_services": _ind(["T1543.003"], "weak",
                                            "Extra shared-process (svchost) services."),
    "svcscan.interactive_process_services": _ctx("Interactive services (constant in this dataset)."),
    "svcscan.nactive"     : _ind(["T1489"], "weak",
                                 "Fewer RUNNING services is consistent with Service Stop (ransomware). "
                                 "Semantically valid, yet on this dataset ~94 % of malware rows sit below "
                                 "the benign P10: without an environment audit this entry alone would "
                                 "ground T1489 for almost every sample.",
                                 direction="down"),
    # ── callbacks (kernel notification callbacks) ────────────
    "callbacks.ncallbacks" : _ind(["T1014"], "weak", "Kernel callbacks are a rootkit hooking mechanism."),
    "callbacks.nanonymous" : _ind(["T1014"], "strong",
                                  "Callbacks from no known module are a classic rootkit artifact."),
    "callbacks.ngeneric"   : _ind(["T1014"], "weak", "Generic kernel callbacks."),
}

# Techniques defining ransomware behaviour (ATT&CK procedure examples of
# Conti, Maze, LockBit, ...). `observable` = some feature of this
# dataset can evidence it.
RANSOMWARE_CORE_TTPS = ["T1486", "T1489", "T1490", "T1055", "T1112",
                        "T1547.001", "T1543.003", "T1480.002", "T1083",
                        "T1014", "T1620", "T1041", "T1071"]


def observable_techniques(feature_names):
    """Techniques that at least one *available* indicator feature can evidence."""
    out = set()
    for f in feature_names:
        kb = FEATURE_KB.get(f)
        if kb and kb["kind"] == "indicator":
            out.update(kb["ttps"])
    return out


TTP_TO_CIA = {
    "T1055"    : ["Confidentiality", "Integrity"],
    "T1620"    : ["Integrity"],
    "T1014"    : ["Confidentiality", "Integrity"],
    "T1480.002": [],
    "T1112"    : ["Integrity"],
    "T1547.001": ["Integrity", "Availability"],
    "T1547.006": ["Integrity", "Availability"],
    "T1543.003": ["Integrity", "Availability"],
    "T1134.004": ["Integrity"],
    "T1083"    : ["Confidentiality"],
    "T1486"    : ["Integrity", "Availability"],
    "T1489"    : ["Availability"],
    "T1071"    : ["Confidentiality"],
    "T1490"    : ["Availability"],
    "T1041"    : ["Confidentiality"],
}

# Entry used by v4 before the 2026-11 correction. It is NOT part of the KB.
# exp3 applies it on purpose to measure how a plausible-looking but wrong
# mapping, without an environment audit, "ratifies" the capture artifact.
NAIVE_KB_OVERRIDES = {
    "svcscan.nservices": _ind(["T1489"], "weak",
                              "(wrong) Fewer registered services read as Service Stop.",
                              direction="down"),
}

# Family technique profiles, taken from the ATT&CK Software pages
# (attack.mitre.org, site content v20.1, accessed 2026-11-12). Only the
# techniques present in TECHNIQUES are kept; sub-techniques are folded into
# their parent when the KB works at parent level (T1055.001 → T1055).
#   Conti S0575: T1486, T1490, T1489, T1055.001, T1083 (+ techniques outside this KB)
#   Maze  S0449: T1486, T1490, T1489, T1055.001, T1547.001, T1071.001
#   Pysa  S0583: T1486, T1490, T1489, T1112
# Ako and Shade (Troldesh) have NO ATT&CK Software page: they get no profile
# and are excluded from the consistency ranking (exp7).
FAMILY_PROFILE_SOURCE = {
    "Conti": "https://attack.mitre.org/software/S0575/",
    "Maze" : "https://attack.mitre.org/software/S0449/",
    "Pysa" : "https://attack.mitre.org/software/S0583/",
}
RANSOMWARE_FAMILY_PROFILES = {
    "Conti": ["T1486", "T1490", "T1489", "T1055", "T1083"],
    "Maze" : ["T1486", "T1490", "T1489", "T1055", "T1547.001", "T1071"],
    "Pysa" : ["T1486", "T1490", "T1489", "T1112"],
}
