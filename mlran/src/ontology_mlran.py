# src/ontology_mlran.py
# ============================================================
#  Semantic feature ontology for MLRan (both releases: 483 RFE and
#  24,162 MI features). Version 2, 13 Nov 2026.
#
#  kind
#    BEHAVIOUR          dynamic action that can evidence an ATT&CK technique
#                       (API call, Cuckoo signature, file / registry write,
#                       directory traversal, command line)
#    STATIC_CAPABILITY  string or static property suggesting a capability
#    CONTEXTUAL         generic OS / runtime / GUI activity, no technique
#    ENV_IDENTITY       identifier of the capture machine (SID, dated
#                       v1 UUID, per-machine network-interface GUID)
#    SANDBOX_ARTIFACT   object of the analysis infrastructure itself: the
#                       Cuckoo agent and its Python 2.7 install (c:\agent.py,
#                       c:\python27\…), the VirtualBox CD-ROM. The action may
#                       be real (e.g. a traversal of C:\), but the feature
#                       exists only because of this sandbox's file layout.
#    PROVENANCE         property of HOW the sample was obtained/packaged:
#                       installer frameworks (MSI, InstallShield, NSIS, Inno),
#                       restore points created by msiexec, authenticode, resource
#                       language. Goodware are installers from one download site.
#    ENV_CONDITIONED    outcome that depends on the sandbox setup (DNS,
#                       unreachable hosts)
#
#  The 483 RFE features were classified by hand in v1; v2 adds rules for
#  the 24,162 MI features. These are RULES over feature-name patterns, not
#  a per-feature annotation: the counts per kind are what the audit uses.
#  Technique IDs are checked against ATT&CK v20.1 (tests/test_ontology.py).
#  Rules are applied in order; the first match wins.
# ============================================================

import json
import re
from pathlib import Path

from src.identity import identity_tokens

KINDS = ["BEHAVIOUR", "STATIC_CAPABILITY", "CONTEXTUAL", "ENV_IDENTITY",
         "SANDBOX_ARTIFACT", "PROVENANCE", "ENV_CONDITIONED"]
GROUNDABLE = {"BEHAVIOUR"}          # kinds that can ground a technique


def _e(kind, ttps=(), strength=None, source="curated", note=""):
    return dict(kind=kind, ttps=list(ttps), strength=strength, source=source, note=note)


API = {
    # injection / memory manipulation
    "WriteProcessMemory": _e("BEHAVIOUR", ["T1055"], "strong"),
    "NtSetContextThread": _e("BEHAVIOUR", ["T1055.003"], "strong"),
    "NtGetContextThread": _e("BEHAVIOUR", ["T1055.003"], "medium"),
    "NtReadVirtualMemory": _e("BEHAVIOUR", ["T1055"], "weak"),
    "NtAllocateVirtualMemory": _e("BEHAVIOUR", ["T1055"], "weak"),
    "NtProtectVirtualMemory": _e("BEHAVIOUR", ["T1055"], "weak"),
    "NtOpenProcess": _e("BEHAVIOUR", ["T1055"], "weak"),
    # discovery
    "CreateToolhelp32Snapshot": _e("BEHAVIOUR", ["T1057"], "medium"),
    "Process32FirstW": _e("BEHAVIOUR", ["T1057"], "medium"),
    "Process32NextW": _e("BEHAVIOUR", ["T1057"], "medium"),
    "NtQueryDirectoryFile": _e("BEHAVIOUR", ["T1083"], "medium"),
    "GetFileAttributesExW": _e("BEHAVIOUR", ["T1083"], "weak"),
    "GetFileInformationByHandle": _e("BEHAVIOUR", ["T1083"], "weak"),
    "GetFileInformationByHandleEx": _e("BEHAVIOUR", ["T1083"], "weak"),
    "SHGetFolderPathW": _e("BEHAVIOUR", ["T1083"], "weak"),
    "SHGetSpecialFolderLocation": _e("BEHAVIOUR", ["T1083"], "weak"),
    "GetVolumePathNamesForVolumeNameW": _e("BEHAVIOUR", ["T1083"], "medium", note="drive enumeration"),
    "GetVolumeNameForVolumeMountPointW": _e("BEHAVIOUR", ["T1083"], "weak"),
    "GetVolumePathNameW": _e("BEHAVIOUR", ["T1083"], "weak"),
    "NetShareEnum": _e("BEHAVIOUR", ["T1135"], "medium"),
    "GetComputerNameW": _e("BEHAVIOUR", ["T1082"], "weak"),
    "GetComputerNameA": _e("BEHAVIOUR", ["T1082"], "weak"),
    "GetNativeSystemInfo": _e("BEHAVIOUR", ["T1082"], "weak"),
    "GlobalMemoryStatus": _e("BEHAVIOUR", ["T1082"], "weak"),
    "GlobalMemoryStatusEx": _e("BEHAVIOUR", ["T1082"], "weak"),
    "GetDiskFreeSpaceExW": _e("BEHAVIOUR", ["T1082"], "weak"),
    "GetDiskFreeSpaceW": _e("BEHAVIOUR", ["T1082"], "weak"),
    "NetGetJoinInformation": _e("BEHAVIOUR", ["T1082"], "weak"),
    "GetUserNameW": _e("BEHAVIOUR", ["T1033"], "weak"),
    "GetUserNameA": _e("BEHAVIOUR", ["T1033"], "weak"),
    "GetUserNameExW": _e("BEHAVIOUR", ["T1033"], "weak"),
    "LookupAccountSidW": _e("BEHAVIOUR", ["T1033"], "weak"),
    "GetAdaptersInfo": _e("BEHAVIOUR", ["T1016"], "weak"),
    "RegEnumValueW": _e("BEHAVIOUR", ["T1012"], "weak"),
    "RegEnumKeyExW": _e("BEHAVIOUR", ["T1012"], "weak"),
    "RegEnumKeyExA": _e("BEHAVIOUR", ["T1012"], "weak"),
    "RegEnumKeyW": _e("BEHAVIOUR", ["T1012"], "weak"),
    "RegQueryInfoKeyW": _e("BEHAVIOUR", ["T1012"], "weak"),
    "FindWindowW": _e("BEHAVIOUR", ["T1010"], "weak"),
    "FindWindowExW": _e("BEHAVIOUR", ["T1010"], "weak"),
    "FindWindowExA": _e("BEHAVIOUR", ["T1010"], "weak"),
    "EnumWindows": _e("BEHAVIOUR", ["T1010"], "weak"),
    "OpenSCManagerW": _e("BEHAVIOUR", ["T1007", "T1489"], "weak"),
    "OpenServiceW": _e("BEHAVIOUR", ["T1007", "T1489"], "weak"),
    # registry modification
    "RegSetValueExW": _e("BEHAVIOUR", ["T1112"], "medium"),
    "RegSetValueExA": _e("BEHAVIOUR", ["T1112"], "medium"),
    "NtSetValueKey": _e("BEHAVIOUR", ["T1112"], "medium"),
    "RegCreateKeyExW": _e("BEHAVIOUR", ["T1112"], "weak"),
    "RegCreateKeyExA": _e("BEHAVIOUR", ["T1112"], "weak"),
    "NtCreateKey": _e("BEHAVIOUR", ["T1112"], "weak"),
    "RegDeleteKeyW": _e("BEHAVIOUR", ["T1112"], "weak"),
    "RegDeleteKeyA": _e("BEHAVIOUR", ["T1112"], "weak"),
    "RegDeleteValueW": _e("BEHAVIOUR", ["T1112"], "weak"),
    "RegDeleteValueA": _e("BEHAVIOUR", ["T1112"], "weak"),
    "NtDeleteKey": _e("BEHAVIOUR", ["T1112"], "weak"),
    # encryption and impact-related file activity
    "CryptEncrypt": _e("BEHAVIOUR", ["T1486"], "medium"),
    "CryptGenKey": _e("BEHAVIOUR", ["T1486"], "weak"),
    "NtWriteFile": _e("BEHAVIOUR", ["T1486"], "weak", note="any write; ransomware writes ciphertext"),
    "SetEndOfFile": _e("BEHAVIOUR", ["T1486"], "weak"),
    "NtSetInformationFile": _e("BEHAVIOUR", ["T1486", "T1070.004"], "weak", note="rename / delete"),
    "DeleteFileW": _e("BEHAVIOUR", ["T1070.004"], "weak"),
    "RemoveDirectoryA": _e("BEHAVIOUR", ["T1070.004"], "weak"),
    "RemoveDirectoryW": _e("BEHAVIOUR", ["T1070.004"], "weak"),
    "SetFileTime": _e("BEHAVIOUR", ["T1070.006"], "medium"),
    # evasion / execution
    "NtDelayExecution": _e("BEHAVIOUR", ["T1497.003"], "weak"),
    "GetCursorPos": _e("BEHAVIOUR", ["T1497.002"], "weak"),
    "GetForegroundWindow": _e("BEHAVIOUR", ["T1497.002"], "weak"),
    "IsDebuggerPresent": _e("BEHAVIOUR", ["T1622"], "medium"),
    "RtlAddVectoredExceptionHandler": _e("BEHAVIOUR", ["T1622"], "weak"),
    "RtlAddVectoredContinueHandler": _e("BEHAVIOUR", ["T1622"], "weak"),
    "SetWindowsHookExW": _e("BEHAVIOUR", ["T1056.001"], "weak"),
    "GetKeyState": _e("BEHAVIOUR", ["T1056.001"], "weak"),
    "CreateProcessInternalW": _e("BEHAVIOUR", ["T1106"], "weak"),
    "LdrGetProcedureAddress": _e("BEHAVIOUR", ["T1106"], "weak"),
    "FindResourceExW": _e("BEHAVIOUR", ["T1027.009"], "weak"),
    "FindResourceExA": _e("BEHAVIOUR", ["T1027.009"], "weak"),
    "FindResourceA": _e("BEHAVIOUR", ["T1027.009"], "weak"),
    "FindResourceW": _e("BEHAVIOUR", ["T1027.009"], "weak"),
    "LoadResource": _e("BEHAVIOUR", ["T1027.009"], "weak"),
    "RtlDecompressBuffer": _e("BEHAVIOUR", ["T1140"], "weak"),
    "LookupPrivilegeValueW": _e("BEHAVIOUR", ["T1134"], "weak"),
    # network
    "URLDownloadToFileW": _e("BEHAVIOUR", ["T1105"], "medium"),
    "InternetGetConnectedState": _e("BEHAVIOUR", ["T1016.001"], "weak"),
    "WSAStartup": _e("BEHAVIOUR", ["T1071"], "weak"),
    "ioctlsocket": _e("BEHAVIOUR", ["T1071"], "weak"),
    "send": _e("BEHAVIOUR", ["T1071"], "weak"),
    "GetAddrInfoW": _e("BEHAVIOUR", ["T1071"], "weak"),
}

SIGNATURE = {
    "allocates_execute_remote_process": _e("BEHAVIOUR", ["T1055"], "strong"),
    "injection_modifies_memory": _e("BEHAVIOUR", ["T1055"], "strong"),
    "injection_write_memory": _e("BEHAVIOUR", ["T1055"], "strong"),
    "injection_write_memory_exe": _e("BEHAVIOUR", ["T1055"], "strong"),
    "injection_ntsetcontextthread": _e("BEHAVIOUR", ["T1055.003"], "strong"),
    "injection_runpe": _e("BEHAVIOUR", ["T1055.012"], "strong"),
    "injection_process_search": _e("BEHAVIOUR", ["T1057"], "medium", "cuckoo"),
    "allocates_rwx": _e("BEHAVIOUR", ["T1055"], "medium"),
    "antiemu_wine": _e("BEHAVIOUR", ["T1497.001"], "medium"),
    "antisandbox_cuckoo_files": _e("BEHAVIOUR", ["T1497.001"], "medium"),
    "antisandbox_foregroundwindows": _e("BEHAVIOUR", ["T1497.002"], "medium"),
    "antivm_disk_size": _e("BEHAVIOUR", ["T1497.001"], "medium"),
    "antivm_memory_available": _e("BEHAVIOUR", ["T1497.001"], "medium"),
    "antivm_queries_computername": _e("BEHAVIOUR", ["T1497.001"], "weak"),
    "checks_debugger": _e("BEHAVIOUR", ["T1622"], "medium"),
    "creates_shortcut": _e("BEHAVIOUR", ["T1547.009"], "weak", note="installers create shortcuts too"),
    "disables_security": _e("BEHAVIOUR", ["T1685"], "medium", note="Disable or Modify Tools (v20 ID)"),
    "infostealer_keylogger": _e("BEHAVIOUR", ["T1056.001"], "medium"),
    "memdump_tor_urls": _e("BEHAVIOUR", ["T1090.003"], "weak"),
    "network_http": _e("BEHAVIOUR", ["T1071.001"], "medium"),
    "network_icmp": _e("BEHAVIOUR", ["T1095"], "weak"),
    "nolookup_communication": _e("BEHAVIOUR", ["T1071"], "weak", note="contacts an IP without DNS"),
    "persistence_autorun": _e("BEHAVIOUR", ["T1547.001", "T1053"], "strong", "cuckoo"),
    "privilege_luid_check": _e("BEHAVIOUR", ["T1134"], "weak"),
    "queries_programs": _e("BEHAVIOUR", ["T1518"], "weak"),
    "ransomware_appends_extensions": _e("BEHAVIOUR", ["T1486"], "strong"),
    "ransomware_extensions": _e("BEHAVIOUR", ["T1486"], "strong"),
    "ransomware_file_moves": _e("BEHAVIOUR", ["T1486"], "medium"),
    "ransomware_message": _e("BEHAVIOUR", ["T1486"], "strong", note="ransom note"),
    "ransomware_shadowcopy": _e("BEHAVIOUR", ["T1490"], "strong"),
    "recon_fingerprint": _e("BEHAVIOUR", ["T1082"], "medium"),
    "stealth_hidden_extension": _e("BEHAVIOUR", ["T1564.001", "T1112"], "medium"),
    "stealth_hiddenfile": _e("BEHAVIOUR", ["T1564.001"], "medium"),
    "stealth_window": _e("BEHAVIOUR", ["T1564.003"], "medium"),
    "suspicious_command_tools": _e("BEHAVIOUR", ["T1059.003"], "weak"),
    "exe_appdata": _e("BEHAVIOUR", ["T1129"], "weak", "cuckoo"),
    "packer_entropy": _e("STATIC_CAPABILITY", ["T1027.002"], "medium", "cuckoo"),
    "dead_host": _e("ENV_CONDITIONED", note="connection to a host the sandbox cannot reach"),
    "has_authenticode": _e("PROVENANCE", note="signed binary (distribution channel)"),
    "origin_langid": _e("PROVENANCE", note="resource language of the build"),
    "console_output": _e("CONTEXTUAL"),
    "creates_exe": _e("CONTEXTUAL", note="installers drop executables too"),
    "js_iframe": _e("CONTEXTUAL"),
    "memdump_urls": _e("CONTEXTUAL"),
    "process_needed": _e("CONTEXTUAL"),
    "suspicious_process": _e("CONTEXTUAL"),
}

STRING_CAPABILITY = {
    "cryptencrypt": ["T1486"], "createencryptor": ["T1486"], "cryptdecrypt": ["T1140"],
    "cmd.exe": ["T1059.003"], "shellexecutea": ["T1106"],
    "deletefilea": ["T1070.004"], "removedirectorya": ["T1070.004"], "removedirectoryw": ["T1070.004"],
    "regdeletekeyexw": ["T1112"], "regdeletevaluea": ["T1112"], "regsetvalueexa": ["T1112"],
    "enumprocesses": ["T1057"], "readprocessmemory": ["T1055"], "virtualallocex": ["T1055"],
    "findfirstfilea": ["T1083"], "findfirstfileexa": ["T1083"], "findfirstfileexw": ["T1083"],
    "getlogicaldrives": ["T1083"], "getfiles": ["T1083"],
    "getcomputernamew": ["T1082"], "getsysteminfo": ["T1082"],
    "openmutexw": ["T1480.002"], "setservicestatus": ["T1543.003"], "setfiletime": ["T1070.006"],
    "setendoffile": ["T1486"], "setfilepointerex": ["T1486"],
    "vssadmin": ["T1490"], "delete shadows": ["T1490"], "bcdedit": ["T1490"], "wbadmin": ["T1490"],
    ".aspack": ["T1027.002"],
}

SANDBOX_RE = re.compile(r"c:\\python27|c:\\agent\.py|\\analyzer\\|cuckoo|cdromvbox|vboxguest|vboxservice", re.I)
PROVENANCE_RE = re.compile(
    r"msiexec|_msiexecute|\\_msi[0-9a-f]+\._is|installshield|nullsoft|\bnsis\b|nsis\.sf\.net|inno setup|"
    r"jr\.inno\.setup|restartmanager\\session|\\systemrestore\\|srcreaterp|\.msi$|\.mst$", re.I)
PROVENANCE_DROP = re.compile(r"^DROP:EXTENSION:(msi|mst|_is|inx|hdr|cab)$|^DROP:TYPE:.*(installshield|installer)", re.I)
WPAD_IFACE = re.compile(r"\\Wpad\\\{[0-9a-f-]{36}\}", re.I)
DIR_ENUM = re.compile(r"^DIRECTORY:ENUMERATED:")
CMD_PROC = re.compile(r"Command Processor\\", re.I)
DROP_IMAGE = re.compile(r"^DROP:EXTENSION:(bmp|png|jpg)$")
RUN_KEY = re.compile(r"\\CurrentVersion\\Run(Once)?(\\|$)", re.I)
HIDE_KEY = re.compile(r"\\Explorer\\Advanced\\(Hidden|HideFileExt)$|/v hidden|/v hidefileext", re.I)
UAC_KEY = re.compile(r"\\Policies\\System\\EnableLUA$|enablelua", re.I)
SERVICE_KEY = re.compile(r"\\ControlSet00\d\\services\\|\\CurrentControlSet\\services\\", re.I)
NOTE_FILE = re.compile(r"(readme|read_me|decrypt|how_to|howto|restore_files|recover_files|help_decrypt|ransom|!!!)[^\\]*\.(txt|html?|hta|url|bmp)$", re.I)
USER_DATA = re.compile(r"\\users\\[^\\]+\\(documents|desktop|pictures|music|videos|downloads|favorites|contacts)\\", re.I)


def classify(name):
    """Return the ontology entry for one MLRan feature name."""
    cat, _, rest = name.partition(":")
    if identity_tokens(name) or WPAD_IFACE.search(name):
        return _e("ENV_IDENTITY", note="machine SID / dated volume GUID / interface GUID of the capture VM")
    if cat == "SIGNATURE":
        return SIGNATURE.get(rest, _e("CONTEXTUAL"))
    if SANDBOX_RE.search(name):
        return _e("SANDBOX_ARTIFACT", note="object of the analysis infrastructure (Cuckoo agent, Python 2.7, VirtualBox)")
    if PROVENANCE_RE.search(name) or PROVENANCE_DROP.match(name):
        return _e("PROVENANCE", note="installer framework / packaging")
    if cat == "API":
        return API.get(rest, _e("CONTEXTUAL"))
    if cat == "STRING":
        key = rest.strip().lower()
        for k, t in STRING_CAPABILITY.items():
            if key == k or (len(k) > 6 and k in key):
                return _e("STATIC_CAPABILITY", t, "weak")
        return _e("CONTEXTUAL", note="static string")
    if DIR_ENUM.match(name):
        return _e("BEHAVIOUR", ["T1083"], "medium", note="directory traversal")
    if cat == "REG":
        action = rest.split(":", 1)[0]
        if CMD_PROC.search(name):
            return _e("BEHAVIOUR", ["T1059.003"], "weak", note="cmd.exe started")
        if action in ("WRITTEN", "DELETED"):
            if RUN_KEY.search(name):
                return _e("BEHAVIOUR", ["T1547.001"], "strong")
            if HIDE_KEY.search(name):
                return _e("BEHAVIOUR", ["T1564.001", "T1112"], "medium")
            if UAC_KEY.search(name):
                return _e("BEHAVIOUR", ["T1548.002", "T1112"], "medium")
            if SERVICE_KEY.search(name):
                return _e("BEHAVIOUR", ["T1543.003", "T1112"], "weak")
            return _e("BEHAVIOUR", ["T1112"], "weak")
        return _e("CONTEXTUAL", note="registry read/open")
    if cat == "SYSTEM":
        if rest.startswith("COMMAND_LINE"):
            if HIDE_KEY.search(name):
                return _e("BEHAVIOUR", ["T1564.001", "T1112"], "medium")
            if UAC_KEY.search(name):
                return _e("BEHAVIOUR", ["T1548.002", "T1112"], "medium")
            if re.search(r"vssadmin|shadowcopy|bcdedit|wbadmin", name, re.I):
                return _e("BEHAVIOUR", ["T1490"], "strong")
        return _e("CONTEXTUAL")
    if cat == "FILE":
        action = rest.split(":", 1)[0]
        if action in ("WRITTEN", "CREATED", "RECREATED") and NOTE_FILE.search(name):
            return _e("BEHAVIOUR", ["T1486"], "medium", note="ransom-note-like file")
        if action in ("WRITTEN", "RECREATED") and USER_DATA.search(name):
            return _e("BEHAVIOUR", ["T1486"], "weak", note="user data file modified")
        if action == "DELETED":
            return _e("BEHAVIOUR", ["T1070.004"], "weak")
        if "pipe\\wkssvc" in name:
            return _e("BEHAVIOUR", ["T1016"], "weak", note="workstation-service pipe")
        return _e("CONTEXTUAL")
    if DROP_IMAGE.match(name):
        return _e("BEHAVIOUR", ["T1491.001"], "weak", note="image dropped (ransom wallpaper?)")
    if cat == "NETWORK":
        return _e("ENV_CONDITIONED", note="DNS resolution depends on the sandbox network")
    return _e("CONTEXTUAL")


def build_from_names(names):
    """List of ontology rows for an iterable of feature names.

    load_mlran adds "#<column id>" to repeated names; only that trailing suffix
    is removed. Cutting at the first "#" (before 8 Dec 2026) truncated three MI
    names that contain "#" (storage#volume#{...}, ide#cdromvbox...), so two
    identity features and one sandbox artefact were counted as context.
    """
    return [dict(name=n, category=n.split(":")[0], **classify(re.sub(r"#\d+$", "", n))) for n in names]


def build(names_path):
    """Map {column id: name} → DataFrame-ready list of ontology rows."""
    names = json.loads(Path(names_path).read_text(encoding="utf-8"))
    rows = []
    for col, name in names.items():
        rows.append(dict(column=col, name=name, category=name.split(":")[0], **classify(name)))
    return rows


def all_technique_ids():
    out = set()
    for d in (API, SIGNATURE):
        for e in d.values():
            out.update(e["ttps"])
    for t in STRING_CAPABILITY.values():
        out.update(t)
    out.update(["T1083", "T1059.003", "T1547.001", "T1564.001", "T1112", "T1548.002", "T1543.003",
                "T1490", "T1486", "T1070.004", "T1016", "T1491.001"])
    return out
