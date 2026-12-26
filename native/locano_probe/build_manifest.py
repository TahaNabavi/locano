#!/usr/bin/env python3
"""Generate a build manifest (JSON) for the locano_probe proxy DLL.

Includes build version, architecture, source commit, SHA256 hashes of the
DLL/PDB/.def files, compiler info when available, and the verification result
summary. Sensitive environment data is never recorded.

Usage:
    python build_manifest.py --dll <locano_probe.dll> --out <build_manifest.json>
                             [--pdb <pdb>] [--def <locano_probe.def>]
                             [--import-def <ggml-base-orig.def>]
                             [--configuration Release] [--source-commit <sha>]
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
from pathlib import Path

SOURCE_COMMIT_RE = re.compile(r'LOCANO_PROBE_SOURCE_COMMIT(?:\s*=\s*|\s+)["\']([^"\']+)["\']')


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def pe_info(path: Path) -> dict:
    info: dict = {"size_bytes": path.stat().st_size}
    try:
        import pefile

        pe = pefile.PE(str(path))
        try:
            info["machine"] = f"0x{pe.FILE_HEADER.Machine:04X}"
            info["is_x64"] = pe.FILE_HEADER.Machine == 0x8664
            if hasattr(pe, "DIRECTORY_ENTRY_EXPORT"):
                exports = pe.DIRECTORY_ENTRY_EXPORT.symbols
                info["export_count"] = len(exports)
                info["forwarded_export_count"] = sum(
                    1 for e in exports if getattr(e, "forwarder", None)
                )
        finally:
            pe.close()
    except ImportError:
        info["pefile"] = "not installed"
    except Exception as exc:  # pragma: no cover - defensive
        info["pe_error"] = str(exc)
    return info


def git_commit(repo_root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(repo_root), stderr=subprocess.DEVNULL
        )
        return out.decode("utf-8", errors="replace").strip()
    except Exception:
        return "unknown"


def source_commit_from_def(repo_root: Path) -> str:
    cmake = repo_root / "native" / "locano_probe" / "CMakeLists.txt"
    try:
        for line in cmake.read_text(encoding="utf-8").splitlines():
            m = SOURCE_COMMIT_RE.search(line)
            if m:
                return m.group(1)
    except OSError:
        pass
    return "unknown"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dll", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pdb")
    ap.add_argument("--def", dest="def_file")
    ap.add_argument("--import-def")
    ap.add_argument("--configuration", default="Release")
    ap.add_argument("--source-commit")
    ap.add_argument("--target-llama-commit", default="unknown",
                    help="Target llama.cpp/GGML compatibility revision the proxy was built against")
    ap.add_argument("--verify-result", default="not_run",
                    help="Export verification result: passed / failed / not_run")
    ap.add_argument("--tests", default="not_run",
                    help="Relevant test results summary")
    ap.add_argument("--artifact-dir")
    args = ap.parse_args()

    dll = Path(args.dll).resolve()
    if not dll.exists():
        print(f"ERROR: DLL not found: {dll}")
        return 1

    repo_root = Path(__file__).resolve().parents[2]
    commit = args.source_commit or git_commit(repo_root)
    commit_from_cmake = source_commit_from_def(repo_root)

    manifest: dict = {
        "schema": 1,
        "generated_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "product": "locano_probe",
        "build_version": "1.2.0",
        "protocol_version": 1,
        "configuration": args.configuration,
        "architecture": "x64",
        "source_commit": commit,
        "source_commit_in_cmake": commit_from_cmake,
        "target_llama_commit": args.target_llama_commit,
        "verification": args.verify_result,
        "tests": args.tests,
        "known_limitations": (
            "Windows x64 only; the proxy is a binary DLL tied to a specific "
            "llama.cpp/GGML export and ABI set (target commit recorded above) and is "
            "not guaranteed compatible with every llama.cpp version. Use a supported "
            "runtime and restore the original ggml-base.dll if the proxy fails to load."
        ),
        "generator": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "msvc_version_env": os.environ.get("VCToolsVersion", "unknown"),
            "windows_sdk_env": os.environ.get("WindowsSDKVersion", "unknown"),
        },
        "artifacts": {},
    }

    manual = [("dll", dll)]
    if args.pdb:
        manual.append(("pdb", Path(args.pdb)))
    if args.def_file:
        manual.append(("def", Path(args.def_file)))
    if args.import_def:
        manual.append(("import_def", Path(args.import_def)))
    for key, path in manual:
        if path is None:
            continue 
        path = path.resolve()
        entry: dict = {"path": str(path), "present": path.exists()}
        if path.exists():
            entry["size_bytes"] = path.stat().st_size
            entry["sha256"] = sha256_file(path)
            if key == "dll":
                entry["pe"] = pe_info(path)
        manifest["artifacts"][key] = entry

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    print(f"Wrote build manifest: {out}")
    dll_entry = manifest["artifacts"].get("dll", {})
    print(f"  DLL SHA256: {dll_entry.get('sha256', '<missing>')}")
    print(f"  Source commit: {commit}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
