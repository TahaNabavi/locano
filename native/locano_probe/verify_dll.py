#!/usr/bin/env python3
"""Verify a built locano_probe proxy DLL.

Checks:
  1. Valid PE file with x64 (AMD64) machine type.
  2. The two intercepted exports exist by name and ordinal (148, 160) and are
     implemented locally (not forwarded).
  3. The public locano_probe_* API exports exist.
  4. Forwarded exports from locano_probe.def are present in the DLL and point
     to ggml-base-orig.dll (export forwarding intact), and none are missing.
  5. Companion ggml-base-orig.def (when present) matches the proxy forwarders.
  6. ggml-base-orig.dll is not statically imported (forwarder import library
     must be link-time only).

This proves the proxy DLL is structurally correct. It does NOT prove the proxy
works at runtime (that requires loading it next to ggml-base-orig.dll).

Usage:
    python verify_dll.py <locano_probe.dll> [locano_probe.def]

Exit code 0 on success, 1 on failure. Requires pefile.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

try:
    import pefile
except ImportError:
    print("ERROR: pefile not installed. Run: pip install pefile")
    sys.exit(1)

IMAGE_FILE_MACHINE_AMD64 = 0x8664
IMPORTED_DLL = "ggml-base-orig"
IMPORT_DEF_NAME = f"{IMPORTED_DLL}.def"

REQUIRED_ORDINALS = {
    148: "ggml_backend_sched_set_eval_callback",
    160: "ggml_backend_tensor_get",
}

REQUIRED_PUBLIC_API = {
    "locano_probe_init",
    "locano_probe_shutdown",
    "locano_probe_is_active",
    "locano_probe_get_version",
    "locano_probe_configure_capture",
    "locano_probe_get_capture_status",
    "locano_probe_get_state",
    "locano_probe_get_diagnostics",
}

# MSVC EXPORTS syntax: entryname=other_module.exported_name [@ordinal]
DEF_LINE_RE = re.compile(
    r"^\s*(\S+)\s*=\s*([A-Za-z0-9_.\-]+)\.(\S+)\s+@(\d+)\s*$"
)
# Reject the GNU-style order that MSVC link.exe rejects with LNK1118.
DEF_BAD_ORDER_RE = re.compile(r"^\s*\S+\s+@\d+\s*=")


def parse_forwarded_from_def(def_path: Path) -> dict[int, tuple[str, str]]:
    """Return {ordinal: (name, forward_target)} for forwarded lines in .def."""
    forwarded: dict[int, tuple[str, str]] = {}
    for raw in def_path.read_text(encoding="utf-8").splitlines():
        if DEF_BAD_ORDER_RE.match(raw):
            raise ValueError(f"GNU-style 'name @ord = target' line is invalid for MSVC: {raw.strip()!r}")
        m = DEF_LINE_RE.match(raw)
        if not m:
            continue
        name, dll, target, ordinal = m.groups()
        if dll != IMPORTED_DLL:
            continue
        forwarded[int(ordinal)] = (name, f"{dll}.{target}")
    return forwarded


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2

    dll_path = Path(sys.argv[1])
    def_path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).with_name("locano_probe.def")

    errors: list[str] = []

    if not dll_path.exists():
        print(f"ERROR: DLL not found: {dll_path}")
        return 1

    pe = pefile.PE(str(dll_path))
    try:
        machine = pe.FILE_HEADER.Machine
        print(f"DLL: {dll_path}")
        print(f"Machine: 0x{machine:04X} (expected 0x{IMAGE_FILE_MACHINE_AMD64:04X} = x64)")
        if machine != IMAGE_FILE_MACHINE_AMD64:
            errors.append(f"DLL is not x64 (machine=0x{machine:04X})")

        if not hasattr(pe, "DIRECTORY_ENTRY_EXPORT"):
            errors.append("DLL has no export directory")
            exports = []
        else:
            exports = pe.DIRECTORY_ENTRY_EXPORT.symbols

        by_ordinal = {exp.ordinal: exp for exp in exports}
        by_name = {}
        for exp in exports:
            if exp.name:
                by_name[exp.name.decode("utf-8", errors="replace")] = exp

        print(f"Total exports: {len(exports)}")

        # 2. Intercepted exports: present, correct ordinal, NOT forwarded.
        for ordinal, name in REQUIRED_ORDINALS.items():
            exp = by_ordinal.get(ordinal)
            if exp is None:
                errors.append(f"Missing export at ordinal {ordinal} ({name})")
                continue
            exp_name = exp.name.decode("utf-8", errors="replace") if exp.name else ""
            if exp_name != name:
                errors.append(
                    f"Ordinal {ordinal} is '{exp_name or '<unnamed>'}', expected '{name}'"
                )
            if getattr(exp, "forwarder", None):
                fwd = exp.forwarder.decode("utf-8", errors="replace")
                errors.append(f"{name} (ord {ordinal}) is forwarded to {fwd}; must be local")
            else:
                print(f"OK: ord={ordinal} {name} implemented locally (RVA 0x{exp.address:X})")

        # 3. Public C API.
        for name in sorted(REQUIRED_PUBLIC_API):
            if name not in by_name:
                errors.append(f"Missing public API export: {name}")
        if all(n in by_name for n in REQUIRED_PUBLIC_API):
            print(f"OK: all {len(REQUIRED_PUBLIC_API)} locano_probe_* API exports present")

        # 4. Forwarding integrity against the checked-in .def.
        if not def_path.exists():
            errors.append(f".def file not found: {def_path}")
            expected_fwd = {}
        else:
            expected_fwd = parse_forwarded_from_def(def_path)
            print(f".def forwarded entries: {len(expected_fwd)}")

        # 5. Companion import-library .def consistency (when present).
        import_def_path = def_path.with_name(IMPORT_DEF_NAME)
        if import_def_path.exists():
            try:
                sys.path.insert(0, str(Path(__file__).resolve().parent))
                import build_proxy_def as bpd

                pair_errors = bpd.validate_def_pair(
                    def_path.read_text(encoding="utf-8"),
                    import_def_path.read_text(encoding="utf-8"),
                )
                if pair_errors:
                    for err in pair_errors[:10]:
                        errors.append(f"import .def: {err}")
                else:
                    print(f"OK: {import_def_path.name} defines all forwarded targets")
            except Exception as exc:
                errors.append(f"Failed to validate {import_def_path.name}: {exc}")

        # 6. The target DLL must be loaded dynamically, not statically imported.
        imports: list[str] = []
        if hasattr(pe, "DIRECTORY_ENTRY_IMPORT"):
            for entry in pe.DIRECTORY_ENTRY_IMPORT:
                imports.append(entry.dll.decode("utf-8", errors="replace"))
        print("Imported DLLs: " + (", ".join(sorted(imports)) or "<none>"))
        if any(name.lower() in (IMPORTED_DLL, IMPORTED_DLL + ".dll") for name in imports):
            errors.append(
                f"DLL statically imports {IMPORTED_DLL}.dll; forwarder import library must be link-time only"
            )

        missing = 0
        bad_target = 0
        bad_ordinal = 0
        for ordinal, (name, target) in expected_fwd.items():
            exp = by_ordinal.get(ordinal)
            if exp is None:
                missing += 1
                if missing <= 10:
                    errors.append(f"Forwarded export missing from DLL: ord={ordinal} {name}")
                continue
            exp_name = exp.name.decode("utf-8", errors="replace") if exp.name else ""
            if exp_name != name:
                bad_ordinal += 1
                if bad_ordinal <= 10:
                    errors.append(
                        f"Ordinal {ordinal} name mismatch: DLL has '{exp_name}', .def expects '{name}'"
                    )
            fwd = getattr(exp, "forwarder", None)
            if not fwd:
                bad_target += 1
                if bad_target <= 10:
                    errors.append(f"{name} (ord {ordinal}) is not forwarded (expected {target})")
                continue
            fwd_str = fwd.decode("utf-8", errors="replace")
            if fwd_str != target:
                bad_target += 1
                if bad_target <= 10:
                    errors.append(
                        f"{name} (ord {ordinal}) forwards to '{fwd_str}', expected '{target}'"
                    )

        if missing:
            errors.append(f"{missing} forwarded export(s) missing from DLL")
        if bad_ordinal:
            errors.append(f"{bad_ordinal} forwarded export(s) with wrong ordinal/name")
        if bad_target:
            errors.append(f"{bad_target} export(s) not forwarded to {IMPORTED_DLL}.dll")

        if expected_fwd and not (missing or bad_ordinal or bad_target):
            print(f"OK: all {len(expected_fwd)} forwarded exports present and point to {IMPORTED_DLL}.dll")

        forwarded_in_dll = sum(1 for exp in exports if getattr(exp, "forwarder", None))
        print(f"Forwarded exports in DLL: {forwarded_in_dll}")

    finally:
        pe.close()

    if errors:
        print("\nVERIFICATION FAILED:")
        for err in errors:
            print(f"  - {err}")
        return 1

    print("\nVERIFICATION PASSED: x64 architecture, intercepted/local exports, and forwarding intact.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
