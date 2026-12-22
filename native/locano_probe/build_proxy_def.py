#!/usr/bin/env python3
"""
Generate the module definition files for the locano_probe proxy DLL.

Reads exports from the original ggml-base.dll and generates:

  1. locano_probe.def (the proxy's own .def)
       - 2 manually implemented/intercepted exports
       - all other exports forwarded to ggml-base-orig.dll

  2. ggml-base-orig.def (import-library definition for the target module)
       Used to build ggml-base-orig.lib at configure/build time. MSVC's
       link.exe only accepts `name = other_module.name` forwarders when it can
       find an import library for `other_module`; otherwise it reports LNK2001
       for every forwarded name. The generated import library is used only
       for link-time forwarder validation and does not create a static
       import dependency on ggml-base-orig.dll.

MSVC .DEF export syntax (see Microsoft "EXPORTS" reference):

    entryname[=internal_name|other_module.exported_name] [@ordinal [NONAME]] [PRIVATE] [DATA]

Note the ordinal comes AFTER the "=target" clause:
    name = ggml-base-orig.name @ordinal
NOT (GNU dlltool style, rejected by MSVC link.exe with LNK1118):
    name @ordinal = ggml-base-orig.name @ordinal

Usage:
    python build_proxy_def.py [path/to/ggml-base.dll] [output.def] [import_output.def]

If import_output.def is omitted it defaults to ggml-base-orig.def next to
output.def. If no DLL path is given, defaults to C:/AI/llama.cpp/ggml-base.dll.
If the DLL is not found, writes a minimal proxy .def with only the intercepted
functions and an empty import .def (forwarding is unavailable until a real
runtime DLL is provided).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

try:
    import pefile
except ImportError:
    pefile = None


# Functions we intercept manually (not forwarded)
INTERCEPTED = {
    "ggml_backend_sched_set_eval_callback",
    "ggml_backend_tensor_get",
}

# Ordinals we intercept (as a backup check)
INTERCEPTED_ORDINALS = {148, 160}

# Target module for forwarded exports (loader appends .dll).
FORWARD_MODULE = "ggml-base-orig"
IMPORT_DEF_NAME = f"{FORWARD_MODULE}.def"

# MSVC EXPORTS grammar used by this generator:
#   manual:    name @ordinal
#   forwarded: name = ggml-base-orig.name @ordinal
#   ordinal-only forwarder: alias = ggml-base-orig.#ordinal @ordinal
MANUAL_RE = re.compile(r"^(?P<name>\S+) @(?P<ordinal>\d+)$")
FORWARD_RE = re.compile(
    r"^(?P<name>\S+) = (?P<module>[A-Za-z0-9_.\-]+)\.(?P<target>\S+) @(?P<ordinal>\d+)$"
)

# Import-library .def lines (used with lib.exe /DEF:... /OUT:...lib):
#   LIBRARY ggml-base-orig
#   EXPORTS
#       name @ordinal
#       ordinal_N @N NONAME
LIBRARY_RE = re.compile(r"^LIBRARY\s+(?P<module>[A-Za-z0-9_.\-]+)$")
IMPORT_ENTRY_RE = re.compile(
    r"^(?P<name>\S+)(?:\s+@(?P<ordinal>\d+))?(?:\s+NONAME)?$"
)


def validate_def_text(text: str) -> list[str]:
    """Validate proxy .def content against the MSVC EXPORTS grammar.

    Returns a list of error strings (empty when valid).
    """
    errors: list[str] = []
    names: dict[str, int] = {}
    ordinals: dict[int, str] = {}
    in_exports = False
    forwarded = 0
    manual = 0

    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith(";"):
            continue
        if line == "EXPORTS":
            in_exports = True
            continue
        if not in_exports:
            errors.append(f"{lineno}: statement outside EXPORTS: {line!r}")
            continue

        m = FORWARD_RE.match(line)
        if m:
            forwarded += 1
        else:
            m = MANUAL_RE.match(line)
            if m:
                manual += 1
            else:
                errors.append(f"{lineno}: invalid MSVC .DEF export syntax: {line!r}")
                continue

        name = m.group("name")
        ordinal = int(m.group("ordinal"))
        if name in names:
            errors.append(f"{lineno}: duplicate export name {name!r} (first at line {names[name]})")
        names[name] = lineno
        if ordinal in ordinals:
            errors.append(
                f"{lineno}: duplicate ordinal @{ordinal} for {name!r} "
                f"(first used by {ordinals[ordinal]!r})"
            )
        ordinals[ordinal] = name

    if not in_exports:
        errors.append("missing EXPORTS section")
    if forwarded + manual == 0:
        errors.append("no exports generated")

    return errors


def validate_import_def_text(text: str) -> list[str]:
    """Validate the target-module .def used to create the link-time import library."""
    errors: list[str] = []
    library_seen = False
    in_exports = False
    names: dict[str, int] = {}
    ordinals: dict[int, str] = {}
    count = 0

    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith(";"):
            continue
        m = LIBRARY_RE.match(line)
        if m and not in_exports and not library_seen:
            if m.group("module") != FORWARD_MODULE:
                errors.append(
                    f"{lineno}: LIBRARY is {m.group('module')!r}, expected {FORWARD_MODULE!r}"
                )
            library_seen = True
            continue
        if line == "EXPORTS":
            in_exports = True
            continue
        if not in_exports:
            errors.append(f"{lineno}: statement outside EXPORTS: {line!r}")
            continue

        m = IMPORT_ENTRY_RE.match(line)
        if not m:
            errors.append(f"{lineno}: invalid MSVC import .DEF export syntax: {line!r}")
            continue
        name = m.group("name")
        ordinal_s = m.group("ordinal")
        if name in names:
            errors.append(f"{lineno}: duplicate export name {name!r} (first at line {names[name]})")
        names[name] = lineno
        if ordinal_s is not None:
            ordinal = int(ordinal_s)
            if ordinal in ordinals:
                errors.append(
                    f"{lineno}: duplicate ordinal @{ordinal} for {name!r} "
                    f"(first used by {ordinals[ordinal]!r})"
                )
            ordinals[ordinal] = name
        count += 1

    if not library_seen:
        errors.append(f"missing LIBRARY {FORWARD_MODULE} statement")
    if not in_exports:
        errors.append("missing EXPORTS section")
    if count == 0:
        # Allowed only for the minimal fallback proxy .def (no forwarders).
        pass

    return errors


def _parse_import_entries(text: str) -> dict[int, tuple[str, bool]]:
    """Return {ordinal: (name, noname)} for import .def export lines (ordinal required)."""
    entries: dict[int, tuple[str, bool]] = {}
    in_exports = False
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith(";"):
            continue
        if line == "EXPORTS":
            in_exports = True
            continue
        if not in_exports:
            continue
        m = IMPORT_ENTRY_RE.match(line)
        if not m or m.group("ordinal") is None:
            continue
        entries[int(m.group("ordinal"))] = (
            m.group("name"),
            line.endswith(" NONAME"),
        )
    return entries


def validate_def_pair(proxy_text: str, import_text: str) -> list[str]:
    """Validate both generated .def files and their consistency."""
    errors = validate_def_text(proxy_text) + validate_import_def_text(import_text)
    if errors:
        return errors

    fwd: dict[int, tuple[str, str]] = {}
    for raw in proxy_text.splitlines():
        m = FORWARD_RE.match(raw.strip())
        if m:
            fwd[int(m.group("ordinal"))] = (m.group("name"), m.group("target"))

    imp = _parse_import_entries(import_text)
    expected_imp = 0
    for ordinal, (name, target) in fwd.items():
        expected_imp += 1
        entry = imp.get(ordinal)
        if entry is None:
            errors.append(
                f"import .def missing forwarded target @{ordinal} ({name} -> {FORWARD_MODULE}.{target})"
            )
            continue
        imp_name, noname = entry
        if target.startswith("#"):
            if not noname or imp_name != f"ordinal_{ordinal}":
                errors.append(
                    f"import .def entry @{ordinal} should be ordinal_{ordinal} @{ordinal} NONAME"
                )
        else:
            if imp_name != target or noname:
                errors.append(
                    f"import .def entry @{ordinal} is {imp_name!r}, expected target {target!r}"
                )
    if len(imp) != expected_imp:
        errors.append(
            f"import .def has {len(imp)} exports but proxy .def forwards {expected_imp} exports"
        )
    return errors


def _write_validated(output_path: Path, text: str, validator, label: str) -> int:
    errors = validator(text)
    if errors:
        print(f"ERROR: generated {label} failed validation ({len(errors)} error(s)):")
        for err in errors[:20]:
            print(f"  - {err}")
        return 1
    output_path.write_text(text, encoding="utf-8")
    return 0


def write_def(output_path: Path, lines: list[str]) -> int:
    return _write_validated(
        output_path, "\n".join(lines) + "\n", validate_def_text, "proxy .def"
    )


def write_import_def(output_path: Path, lines: list[str]) -> int:
    return _write_validated(
        output_path, "\n".join(lines) + "\n", validate_import_def_text, "import .def"
    )


def generate_def(
    ggml_base_path: Path,
    output_path: Path,
    import_output_path: Path | None = None,
) -> int:
    """Generate proxy .def and target-module import .def. Returns 0 on success, 1 on failure."""
    if import_output_path is None:
        import_output_path = output_path.with_name(IMPORT_DEF_NAME)

    proxy_lines: list[str] = []
    proxy_lines.append("; locano_probe.def")
    proxy_lines.append("; Generated by build_proxy_def.py")
    proxy_lines.append("; Forwarding all exports to ggml-base-orig.dll")
    proxy_lines.append(f"; Intercepting: {', '.join(sorted(INTERCEPTED))}")
    proxy_lines.append("")
    proxy_lines.append("EXPORTS")

    import_lines: list[str] = []
    import_lines.append(f"; {IMPORT_DEF_NAME}")
    import_lines.append("; Generated by build_proxy_def.py")
    import_lines.append(f"; Link-time import-library definition for {FORWARD_MODULE}.dll")
    import_lines.append("; Required by MSVC link.exe to validate forwarded exports")
    import_lines.append(f"LIBRARY {FORWARD_MODULE}")
    import_lines.append("")
    import_lines.append("EXPORTS")

    if pefile is None or not ggml_base_path.exists():
        reason = "pefile not installed" if pefile is None else f"{ggml_base_path} not found"
        print(f"WARNING: {reason}; writing minimal .def")
        proxy_lines.append("    ggml_backend_sched_set_eval_callback @148")
        proxy_lines.append("    ggml_backend_tensor_get @160")
        proxy_lines.append("")
        if write_def(output_path, proxy_lines) != 0:
            return 1
        import_lines.append("")
        if write_import_def(import_output_path, import_lines) != 0:
            return 1
        print(
            f"Written minimal proxy .def to {output_path} "
            f"(2 manual exports, 0 forwarded) and empty import .def to {import_output_path}"
        )
        return 0

    pe = pefile.PE(str(ggml_base_path))
    if not hasattr(pe, "DIRECTORY_ENTRY_EXPORT"):
        print("ERROR: No export directory in DLL")
        pe.close()
        return 1

    exports = pe.DIRECTORY_ENTRY_EXPORT.symbols
    forwarded = 0
    manual = 0

    try:
        for exp in exports:
            name = exp.name.decode("utf-8", errors="replace") if exp.name else None
            ordinal = exp.ordinal

            if name and name in INTERCEPTED:
                proxy_lines.append(f"    {name} @{ordinal}")
                manual += 1
            elif ordinal in INTERCEPTED_ORDINALS:
                display_name = name or f"ordinal_{ordinal}"
                proxy_lines.append(f"    {display_name} @{ordinal}")
                manual += 1
            elif name:
                # MSVC forwarder syntax: ordinal goes last.
                proxy_lines.append(f"    {name} = {FORWARD_MODULE}.{name} @{ordinal}")
                import_lines.append(f"    {name} @{ordinal}")
                forwarded += 1
            else:
                # Ordinal-only export in the original DLL: forward by ordinal.
                proxy_lines.append(f"    ordinal_{ordinal} = {FORWARD_MODULE}.#{ordinal} @{ordinal}")
                import_lines.append(f"    ordinal_{ordinal} @{ordinal} NONAME")
                forwarded += 1
    finally:
        pe.close()

    proxy_lines.append("")
    import_lines.append("")

    proxy_text = "\n".join(proxy_lines) + "\n"
    import_text = "\n".join(import_lines) + "\n"
    pair_errors = validate_def_pair(proxy_text, import_text)
    if pair_errors:
        print(f"ERROR: generated .def pair failed validation ({len(pair_errors)} error(s)):")
        for err in pair_errors[:20]:
            print(f"  - {err}")
        return 1

    output_path.write_text(proxy_text, encoding="utf-8")
    import_output_path.write_text(import_text, encoding="utf-8")

    print(f"Written {len(proxy_lines)} lines to {output_path}")
    print(f"  Manual (intercepted): {manual} exports")
    print(f"  Forwarded: {forwarded} exports")
    print(f"Written {len(import_lines)} lines to {import_output_path}")
    print(f"  Import-library target exports: {forwarded}")
    return 0


def main() -> int:
    ggml_base = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r"C:\AI\llama.cpp\ggml-base.dll")
    output = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("locano_probe.def")
    import_output = Path(sys.argv[3]) if len(sys.argv) > 3 else None

    return generate_def(ggml_base, output, import_output)


if __name__ == "__main__":
    sys.exit(main())
