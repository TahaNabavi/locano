"""Shared helpers for the Locano build and release scripts.

Only the Python standard library is used so these scripts run in CI jobs that
do not install the application's runtime dependencies.
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Iterable, Mapping

ROOT = Path(__file__).resolve().parents[2]
APP_NAME = "Locano AI Studio"
EXE_NAME = "LocanoAIStudio.exe"
ZIP_ROOT_EXE = EXE_NAME

# Keep diagnostics printable in legacy Windows consoles (for example cp1252).
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(errors="replace")  # type: ignore[union-attr]
    except Exception:
        pass

TAG_RE = re.compile(r"^v(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")
SEMVER_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

REQUIRED_BUNDLE_FILES = (
    "LocanoAIStudio.exe",
    "_internal/base_library.zip",
    "_internal/python312.dll",
    "_internal/assets/icon.ico",
    "_internal/assets/icon.png",
    "_internal/certifi/cacert.pem",
    "_internal/PySide6/Qt6Core.dll",
    "_internal/PySide6/Qt6Gui.dll",
    "_internal/PySide6/Qt6Widgets.dll",
    "_internal/PySide6/Qt6Svg.dll",
    "_internal/PySide6/plugins/platforms/qwindows.dll",
    "_internal/PySide6/plugins/platforms/qoffscreen.dll",
)

# Files that must never be shipped inside a Locano package.
FORBIDDEN_EXTENSIONS = (
    ".gguf",
    ".ggml",
    ".safetensors",
    ".db",
    ".db-wal",
    ".db-shm",
    ".sqlite",
    ".sqlite3",
    ".log",
    ".tmp",
    ".temp",
    ".bak",
    ".orig",
    ".rej",
    ".swp",
    ".env",
)
FORBIDDEN_NAMES = {
    "secrets.dat",
    "settings.json",
    "studio.db",
    "portable.flag",
    "llama-server.exe",
    "llama-server",
    "llama-cli.exe",
    "llama-cli",
    "llama-bench.exe",
    "llama-bench",
    "nvidia-smi.exe",
}
FORBIDDEN_NAME_RE = re.compile(
    r"^(?:llama|ggml|cudart|cublas|cudnn|nvrtc|nvcuda)[^/]*\.(?:exe|dll)$",
    re.IGNORECASE,
)
FORBIDDEN_DIR_PARTS = {".git", ".github", ".venv", "venv", "node_modules", "tests", "build", "dist"}


class BuildError(RuntimeError):
    """A user-actionable build or validation failure."""


def eprint(message: str = "") -> None:
    print(message, file=sys.stderr, flush=True)


def fail(message: str) -> "NoReturn":  # type: ignore[name-defined]
    raise BuildError(message)


def gh_error(message: str) -> None:
    """Emit a GitHub Actions error annotation when running in Actions."""
    if os.environ.get("GITHUB_ACTIONS") == "true":
        print(f"::error::{message}", flush=True)
    else:
        eprint(f"ERROR: {message}")


def write_github_output(values: Mapping[str, Any]) -> None:
    path = os.environ.get("GITHUB_OUTPUT")
    if not path:
        return
    with open(path, "a", encoding="utf-8", newline="\n") as handle:
        for key, value in values.items():
            text = str(value)
            if "\n" in text or "\r" in text:
                delimiter = f"EOF_{key}_{int(time.time() * 1000)}"
                handle.write(f"{key}<<{delimiter}\n{text}\n{delimiter}\n")
            else:
                handle.write(f"{key}={text}\n")


def read_source_versions(root: Path = ROOT) -> dict[str, Any]:
    """Read every declared source of the application version."""
    import tomllib

    pyproject = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    pyproject_version = str(pyproject.get("project", {}).get("version", "")).strip()

    init_text = (root / "local_ai_studio" / "__init__.py").read_text(encoding="utf-8")
    init_match = re.search(r'^__version__\s*=\s*"([^"]+)"', init_text, re.MULTILINE)
    init_version = init_match.group(1) if init_match else ""

    version_info_text = (root / "packaging" / "version_info.txt").read_text(encoding="utf-8")
    tuple_match = re.search(r"filevers=\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)", version_info_text)
    prod_tuple_match = re.search(
        r"prodvers=\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)", version_info_text
    )
    file_version_match = re.search(
        r"StringStruct\(u'FileVersion',\s*u'([^']+)'\)", version_info_text
    )
    product_version_match = re.search(
        r"StringStruct\(u'ProductVersion',\s*u'([^']+)'\)", version_info_text
    )
    product_name_match = re.search(
        r"StringStruct\(u'ProductName',\s*u'([^']+)'\)", version_info_text
    )

    file_tuple = tuple(int(x) for x in tuple_match.groups()) if tuple_match else None
    product_tuple = tuple(int(x) for x in prod_tuple_match.groups()) if prod_tuple_match else None

    return {
        "pyproject": pyproject_version,
        "package": init_version,
        "version_info_file": file_version_match.group(1) if file_version_match else "",
        "version_info_product": product_version_match.group(1) if product_version_match else "",
        "version_info_file_tuple": file_tuple,
        "version_info_product_tuple": product_tuple,
        "version_info_product_name": product_name_match.group(1) if product_name_match else "",
        "pyproject_data": pyproject,
    }


def validate_source_versions(expected: str | None = None, root: Path = ROOT) -> dict[str, Any]:
    versions = read_source_versions(root)
    errors: list[str] = []

    if expected is None:
        expected = versions["pyproject"]
    if not expected:
        raise BuildError("Could not determine the application version from pyproject.toml")
    if not SEMVER_RE.fullmatch(expected):
        raise BuildError(
            f"Version {expected!r} is not a stable MAJOR.MINOR.PATCH version. "
            "Update pyproject.toml, local_ai_studio/__init__.py and packaging/version_info.txt."
        )

    labels = {
        "pyproject": "pyproject.toml [project].version",
        "package": "local_ai_studio/__init__.py __version__",
        "version_info_file": "packaging/version_info.txt FileVersion",
        "version_info_product": "packaging/version_info.txt ProductVersion",
    }
    for key, label in labels.items():
        if versions[key] != expected:
            errors.append(f"{label} is {versions[key]!r}, expected {expected!r}")

    expected_tuple = tuple(int(part) for part in expected.split(".")) + (0,)
    for key, label in (
        ("version_info_file_tuple", "packaging/version_info.txt filevers"),
        ("version_info_product_tuple", "packaging/version_info.txt prodvers"),
    ):
        value = versions[key]
        if value is None:
            errors.append(f"{label} could not be parsed")
        elif value != expected_tuple:
            errors.append(f"{label} is {value!r}, expected {expected_tuple!r}")

    if versions["version_info_product_name"] != APP_NAME:
        errors.append(
            f"packaging/version_info.txt ProductName is {versions['version_info_product_name']!r}, "
            f"expected {APP_NAME!r}"
        )

    if errors:
        raise BuildError(
            "Version metadata is inconsistent:\n  - "
            + "\n  - ".join(errors)
            + "\nUpdate all version locations before building or tagging."
        )

    versions["version"] = expected
    versions["version4"] = ".".join(str(part) for part in expected_tuple)
    versions["tag"] = f"v{expected}"
    return versions


def find_forbidden_files(root: Path) -> list[str]:
    """Return human-readable problems for files that must never be packaged."""
    problems: list[str] = []
    root = Path(root)
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        parts = [part.lower() for part in rel.parts]
        name = path.name.lower()
        if any(part in FORBIDDEN_DIR_PARTS for part in parts[:-1]):
            problems.append(f"forbidden directory in package: {rel.as_posix()}")
            continue
        if name in FORBIDDEN_NAMES or FORBIDDEN_NAME_RE.match(name):
            problems.append(f"forbidden file in package: {rel.as_posix()}")
            continue
        if name == ".env" or name.startswith(".env."):
            problems.append(f"environment file in package: {rel.as_posix()}")
            continue
        if name.endswith(FORBIDDEN_EXTENSIONS) or ".gguf" in name or ".ggml" in name:
            problems.append(f"forbidden file type in package: {rel.as_posix()}")
    return problems


def parse_requirements(path: Path) -> list[str]:
    items: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        items.append(line)
    return items


def run_command(
    cmd: Iterable[str | Path],
    *,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
    timeout: float | None = None,
    log_path: Path | None = None,
    echo: bool = True,
    check: bool = True,
) -> subprocess.CompletedProcess:
    """Run a command, capture its combined output, print it and optionally log it."""
    args = [str(part) for part in cmd]
    display = " ".join(shlex.quote(part) for part in args)
    if echo:
        print(f"$ {display}", flush=True)
    try:
        proc = subprocess.run(
            args,
            cwd=str(cwd) if cwd else None,
            env=dict(env) if env is not None else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError as exc:
        raise BuildError(f"Command not found: {args[0]} ({exc})") from exc
    except subprocess.TimeoutExpired as exc:
        output = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
        if log_path:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text(output, encoding="utf-8")
        raise BuildError(f"Command timed out after {timeout} seconds: {display}") from exc

    output = proc.stdout or ""
    if log_path:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(output, encoding="utf-8")
    if echo and output:
        print(output.rstrip(), flush=True)
    if check and proc.returncode != 0:
        raise BuildError(f"Command failed with exit code {proc.returncode}: {display}")
    return proc


def human_size(num_bytes: int) -> str:
    value = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024.0 or unit == "GB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024.0
    return f"{value:.1f} GB"


def read_pe_version_info(path: Path) -> dict[str, Any]:
    """Read the Windows version resource from a PE file.

    Returns an empty dict on non-Windows hosts. Raises BuildError on Windows when
    the file has no readable version resource.
    """
    if os.name != "nt":
        return {}

    import ctypes
    from ctypes import wintypes

    exe = str(Path(path).resolve())
    version = ctypes.WinDLL("version")
    version.GetFileVersionInfoSizeW.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(wintypes.DWORD)]
    version.GetFileVersionInfoSizeW.restype = wintypes.DWORD
    version.GetFileVersionInfoW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.c_void_p,
    ]
    version.GetFileVersionInfoW.restype = wintypes.BOOL
    version.VerQueryValueW.argtypes = [
        ctypes.c_void_p,
        wintypes.LPCWSTR,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(wintypes.UINT),
    ]
    version.VerQueryValueW.restype = wintypes.BOOL

    handle = wintypes.DWORD(0)
    size = version.GetFileVersionInfoSizeW(exe, ctypes.byref(handle))
    if not size:
        raise BuildError(f"No Windows version resource found in {exe}")
    data = ctypes.create_string_buffer(size)
    if not version.GetFileVersionInfoW(exe, 0, size, ctypes.cast(data, ctypes.c_void_p)):
        raise BuildError(f"Could not read the Windows version resource from {exe}")

    def query(subblock: str, wide: bool = False) -> bytes | str:
        ptr = ctypes.c_void_p()
        length = wintypes.UINT(0)
        ok = version.VerQueryValueW(
            ctypes.cast(data, ctypes.c_void_p),
            subblock,
            ctypes.byref(ptr),
            ctypes.byref(length),
        )
        if not ok or not ptr.value or not length.value:
            return "" if wide else b""
        if wide:
            # VerQueryValue reports the length of string values in characters.
            return ctypes.wstring_at(ptr.value, length.value)
        return ctypes.string_at(ptr.value, length.value)

    result: dict[str, Any] = {}
    fixed = query("\\")
    if isinstance(fixed, bytes) and len(fixed) >= 52:
        # VS_FIXEDFILEINFO: signature, struct version, file MS/LS, product MS/LS, ...
        _sig, _struc, file_ms, file_ls, prod_ms, prod_ls = struct.unpack_from("<IIIIII", fixed, 0)
        result["file_version_tuple"] = (
            (file_ms >> 16) & 0xFFFF,
            file_ms & 0xFFFF,
            (file_ls >> 16) & 0xFFFF,
            file_ls & 0xFFFF,
        )
        result["product_version_tuple"] = (
            (prod_ms >> 16) & 0xFFFF,
            prod_ms & 0xFFFF,
            (prod_ls >> 16) & 0xFFFF,
            prod_ls & 0xFFFF,
        )

    translations = query("\\VarFileInfo\\Translation")
    if isinstance(translations, bytes) and len(translations) >= 4:
        lang, codepage = struct.unpack_from("<HH", translations, 0)
        prefix = f"\\StringFileInfo\\{lang:04x}{codepage:04x}\\"
        for key in (
            "FileVersion",
            "ProductVersion",
            "ProductName",
            "FileDescription",
            "OriginalFilename",
            "CompanyName",
            "LegalCopyright",
        ):
            raw = query(prefix + key, wide=True)
            if isinstance(raw, str):
                # Some resources (for example Inno Setup stubs) pad strings with
                # spaces or NULs to a fixed length.
                value = raw.rstrip("\x00 \t\r\n")
                if value:
                    result[key] = value
    return result


def find_iscc(explicit: str | None = None) -> Path:
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    env_iscc = os.environ.get("ISCC")
    if env_iscc:
        candidates.append(Path(env_iscc))
    for env_name in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA"):
        base = os.environ.get(env_name)
        if not base:
            continue
        root = Path(base) / "Programs" if env_name == "LOCALAPPDATA" else Path(base)
        if root.is_dir():
            for install_dir in sorted(root.glob("Inno Setup*"), key=lambda p: p.name, reverse=True):
                candidates.append(install_dir / "ISCC.exe")
    for name in ("ISCC.exe", "iscc"):
        found = shutil.which(name)
        if found:
            candidates.append(Path(found))
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise BuildError(
        "Inno Setup compiler (ISCC.exe) was not found. Install Inno Setup 6 "
        "(https://jrsoftware.org/isdl.php) or set the ISCC environment variable "
        "to the full path of ISCC.exe. The portable variant does not need Inno Setup."
    )


def describe_smoke_failure(result: Mapping[str, Any], label: str = "smoke test") -> str:
    if result.get("timed_out"):
        head = f"Packaged {label} timed out after {result.get('timeout')} seconds."
    else:
        head = f"Packaged {label} failed with exit code {result.get('exit_code')}."
    lines = [head]
    report = str(result.get("report") or "").strip()
    if report:
        lines.append("smoke-report.txt:")
        lines.append(report[-4000:])
    output = str(result.get("output") or "").strip()
    if output:
        lines.append("process output (tail):")
        lines.append(output[-2000:])
    if result.get("work_dir"):
        lines.append(f"smoke workspace: {result['work_dir']}")
    return "\n".join(lines)


def run_smoke_test(
    exe: Path,
    *,
    timeout: float = 180.0,
    log_dir: Path | None = None,
    label: str = "smoke",
) -> dict[str, Any]:
    """Launch a packaged executable in its hidden --smoke-test mode.

    Uses a fresh temporary data directory and deterministic settings matching
    packaging/build.ps1. Returns a result dict; callers decide whether to raise.
    """
    exe = Path(exe).resolve()
    if not exe.is_file():
        raise BuildError(f"Executable to smoke-test does not exist: {exe}")

    work_dir = Path(tempfile.mkdtemp(prefix="locano-smoke-"))
    home = work_dir / "home"
    out = work_dir / "out"
    home.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)

    settings = {
        "general": {"first_run_complete": True},
        "models": {"directories": [], "auto_scan_on_startup": False},
        "inference": {"server_executable": r"C:\nonexistent\llama-server.exe"},
        "performance": {"monitor_gpu": False},
        "advanced": {"log_level": "WARNING"},
    }
    (home / "settings.json").write_text(
        __import__("json").dumps(settings, indent=2), encoding="utf-8"
    )

    env = os.environ.copy()
    env["LOCAL_AI_STUDIO_HOME"] = str(home)
    for key in (
        "LOCAL_AI_STUDIO_PORTABLE",
        "LOCAL_AI_STUDIO_LLAMA_SERVER",
        "LOCAL_AI_STUDIO_CONSOLE_BUILD",
    ):
        env.pop(key, None)
    env["QT_QPA_PLATFORM"] = "offscreen"
    fonts = Path(r"C:\Windows\Fonts")
    if fonts.is_dir():
        env["QT_QPA_FONTDIR"] = str(fonts)

    started = time.monotonic()
    proc = subprocess.Popen(
        [str(exe), "--smoke-test", "--smoke-out", str(out)],
        cwd=str(exe.parent),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    timed_out = False
    try:
        output, _ = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        proc.kill()
        output, _ = proc.communicate()
    elapsed = time.monotonic() - started

    report_path = out / "smoke-report.txt"
    report = report_path.read_text(encoding="utf-8", errors="replace") if report_path.is_file() else ""
    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        (log_dir / f"smoke-{label}-output.txt").write_text(output or "", encoding="utf-8")
        if report_path.is_file():
            (log_dir / f"smoke-{label}-report.txt").write_text(report, encoding="utf-8")

    ok = (not timed_out) and proc.returncode == 0 and "RESULT: PASS" in report
    result = {
        "ok": ok,
        "label": label,
        "exe": str(exe),
        "work_dir": str(work_dir),
        "exit_code": proc.returncode,
        "timed_out": timed_out,
        "timeout": timeout,
        "elapsed_seconds": round(elapsed, 2),
        "report": report,
        "output": output or "",
        "report_path": str(report_path) if report_path.is_file() else "",
    }
    if ok:
        shutil.rmtree(work_dir, ignore_errors=True)
        result["work_dir"] = ""
    return result
