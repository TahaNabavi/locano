"""Validate a built Locano artifact before it can be published.

Portable ZIP checks:
  * safe, duplicate-free archive paths
  * required runtime files and application resources
  * no models, databases, secrets, logs, llama.cpp binaries or build outputs
  * full extraction, PE header/version metadata, README/LICENSE content
  * optional packaged smoke test from the extracted directory

Installer checks:
  * PE header and installer version metadata
  * silent installation into a temporary directory
  * installed file tree, version metadata and optional smoke test
  * silent uninstallation and cleanup
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
import tempfile
import time
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import (  # noqa: E402
    APP_NAME,
    EXE_NAME,
    FORBIDDEN_DIR_PARTS,
    FORBIDDEN_EXTENSIONS,
    FORBIDDEN_NAME_RE,
    FORBIDDEN_NAMES,
    REQUIRED_BUNDLE_FILES,
    ROOT,
    SEMVER_RE,
    BuildError,
    describe_smoke_failure,
    find_forbidden_files,
    gh_error,
    human_size,
    read_pe_version_info,
    run_command,
    run_smoke_test,
    write_github_output,
)

DRIVE_RE = re.compile(r"^[A-Za-z]:")


class Reporter:
    def __init__(self, variant: str, log_dir: Path) -> None:
        self.variant = variant
        self.log_dir = log_dir
        self.lines: list[str] = []
        self.errors: list[str] = []
        log_dir.mkdir(parents=True, exist_ok=True)

    def ok(self, message: str) -> None:
        self.lines.append(f"OK   {message}")
        print(f"  OK   {message}", flush=True)

    def fail(self, message: str) -> None:
        self.lines.append(f"FAIL {message}")
        self.errors.append(message)
        print(f"  FAIL {message}", flush=True)

    def note(self, message: str) -> None:
        self.lines.append(f"NOTE {message}")
        print(f"  NOTE {message}", flush=True)

    def check(self, condition: bool, message: str, detail: str = "") -> bool:
        if condition:
            self.ok(message)
            return True
        self.fail(message + (f" ({detail})" if detail else ""))
        return False

    def finish(self) -> None:
        report = self.log_dir / f"validation-{self.variant}.txt"
        report.write_text("\n".join(self.lines) + "\n", encoding="utf-8")
        if self.errors:
            raise BuildError(
                f"{self.variant} artifact validation failed with {len(self.errors)} error(s). "
                f"See {report}."
            )
        print(f"Validation report: {report}", flush=True)


def check_pe_version(path: Path, version: str, reporter: Reporter, *, is_installer: bool) -> None:
    try:
        info = read_pe_version_info(path)
    except BuildError as exc:
        reporter.fail(f"could not read PE version metadata from {path.name}: {exc}")
        return
    if not info:
        reporter.note("PE version metadata check skipped (not running on Windows)")
        return

    reporter.check(info.get("ProductName") == APP_NAME, f"PE ProductName is {APP_NAME!r}", repr(info.get("ProductName")))
    product_version = str(info.get("ProductVersion") or "")
    file_version = str(info.get("FileVersion") or "")
    reporter.check(
        product_version == version or product_version.startswith(version + "."),
        f"PE ProductVersion is {version!r}",
        product_version,
    )
    reporter.check(
        file_version == version or file_version.startswith(version + "."),
        f"PE FileVersion is {version!r}",
        file_version,
    )
    if not is_installer:
        reporter.check(
            info.get("OriginalFilename") == EXE_NAME,
            f"PE OriginalFilename is {EXE_NAME!r}",
            repr(info.get("OriginalFilename")),
        )
        expected_tuple = tuple(int(part) for part in version.split(".")) + (0,)
        reporter.check(
            info.get("file_version_tuple") == expected_tuple,
            f"PE fixed file version is {expected_tuple}",
            repr(info.get("file_version_tuple")),
        )


def check_readme(readme: Path, version: str, reporter: Reporter) -> None:
    if not reporter.check(readme.is_file(), "README.txt is present"):
        return
    text = readme.read_text(encoding="utf-8", errors="replace")
    reporter.check(version in text, "README.txt names the package version")
    reporter.check("llama-server" in text, "README.txt explains the llama.cpp backend requirement")
    reporter.check("CPU" in text and "CUDA" in text, "README.txt explains CPU vs CUDA")
    reporter.check("portable.flag" in text, "README.txt explains portable mode")


def check_license(path: Path, reporter: Reporter) -> None:
    if not reporter.check(path.is_file(), "LICENSE is present"):
        return
    text = path.read_text(encoding="utf-8", errors="replace")
    reporter.check("MIT License" in text, "LICENSE is the MIT license")


def archive_forbidden_problems(names: list[str]) -> list[str]:
    problems: list[str] = []
    for name in names:
        parts = [part.lower() for part in PurePosixPath(name).parts]
        base = parts[-1] if parts else ""
        if any(part in FORBIDDEN_DIR_PARTS for part in parts[:-1]):
            problems.append(f"forbidden directory: {name}")
        elif base in FORBIDDEN_NAMES or FORBIDDEN_NAME_RE.match(base):
            problems.append(f"forbidden file: {name}")
        elif base == ".env" or base.startswith(".env."):
            problems.append(f"environment file: {name}")
        elif base.endswith(FORBIDDEN_EXTENSIONS) or ".gguf" in base or ".ggml" in base:
            problems.append(f"forbidden file type: {name}")
    return problems


def validate_portable(
    artifact: Path,
    version: str,
    reporter: Reporter,
    *,
    run_smoke: bool,
    logs_dir: Path,
) -> None:
    print(f"Validating portable ZIP: {artifact}", flush=True)
    if not reporter.check(artifact.is_file(), "artifact exists"):
        return
    reporter.check(artifact.stat().st_size > 1_000_000, f"artifact is non-trivial ({human_size(artifact.stat().st_size)})")
    try:
        archive = zipfile.ZipFile(artifact)
    except zipfile.BadZipFile as exc:
        reporter.fail(f"artifact is not a valid ZIP file: {exc}")
        return

    with archive:
        infos = archive.infolist()
        files = [info for info in infos if not info.is_dir()]
        names = [info.filename for info in files]
        reporter.check(bool(names), "archive contains files")

        unsafe: list[str] = []
        for name in names:
            if name.startswith(("/", "\\")) or DRIVE_RE.match(name) or "\\" in name:
                unsafe.append(name)
                continue
            parts = PurePosixPath(name).parts
            if not parts or any(part in ("", ".", "..") for part in parts):
                unsafe.append(name)
        reporter.check(not unsafe, "archive paths are relative and safe", ", ".join(unsafe[:5]))

        seen: dict[str, str] = {}
        duplicates: list[str] = []
        for name in names:
            key = name.casefold()
            if key in seen:
                duplicates.append(name)
            seen[key] = name
        reporter.check(not duplicates, "archive has no duplicate file names", ", ".join(duplicates[:5]))

        name_set = set(names)
        for required in REQUIRED_BUNDLE_FILES + ("LICENSE", "README.txt"):
            reporter.check(required in name_set, f"archive contains {required}")
        reporter.check(
            any(name.startswith("_internal/") for name in names),
            "archive contains the _internal runtime directory",
        )

        forbidden = archive_forbidden_problems(names)
        reporter.check(
            not forbidden,
            "archive contains no models, databases, secrets, logs, llama.cpp binaries or build outputs",
            "; ".join(forbidden[:5]),
        )

        exe_info = next((info for info in files if info.filename == EXE_NAME), None)
        if exe_info is not None:
            reporter.check(exe_info.file_size > 100_000, f"executable is non-trivial ({human_size(exe_info.file_size)})")
        total_uncompressed = sum(info.file_size for info in files)
        reporter.check(
            total_uncompressed > 10_000_000,
            f"uncompressed payload is plausible ({human_size(total_uncompressed)})",
        )
        reporter.check(
            total_uncompressed < 2 * 1024 * 1024 * 1024,
            "uncompressed payload is below GitHub's 2 GB release-asset limit",
        )

        extract_dir = Path(tempfile.mkdtemp(prefix="locano-portable-"))
        try:
            for info in files:
                target = extract_dir / PurePosixPath(info.filename)
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(info) as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst, length=1024 * 1024)
            reporter.ok("archive extracts successfully")
            exe = extract_dir / EXE_NAME
            if reporter.check(exe.is_file(), "extracted executable exists"):
                reporter.check(exe.read_bytes()[:2] == b"MZ", "executable has a PE header")
                check_pe_version(exe, version, reporter, is_installer=False)
            check_readme(extract_dir / "README.txt", version, reporter)
            check_license(extract_dir / "LICENSE", reporter)
            problems = find_forbidden_files(extract_dir)
            reporter.check(not problems, "extracted tree contains no forbidden files", "; ".join(problems[:5]))

            if run_smoke and exe.is_file():
                result = run_smoke_test(exe, log_dir=logs_dir, label="portable-extracted")
                if result["ok"]:
                    reporter.ok(f"extracted executable smoke test passed in {result['elapsed_seconds']}s")
                else:
                    reporter.fail(describe_smoke_failure(result, "extracted portable smoke test"))
        finally:
            if reporter.errors:
                reporter.note(f"extraction kept for diagnostics: {extract_dir}")
            else:
                shutil.rmtree(extract_dir, ignore_errors=True)


def validate_installer(
    artifact: Path,
    version: str,
    reporter: Reporter,
    *,
    run_smoke: bool,
    logs_dir: Path,
) -> None:
    print(f"Validating installer: {artifact}", flush=True)
    if not reporter.check(artifact.is_file(), "artifact exists"):
        return
    reporter.check(artifact.stat().st_size > 1_000_000, f"artifact is non-trivial ({human_size(artifact.stat().st_size)})")
    reporter.check(artifact.read_bytes()[:2] == b"MZ", "installer has a PE header")
    check_pe_version(artifact, version, reporter, is_installer=True)

    install_root = Path(tempfile.mkdtemp(prefix="locano-install-"))
    install_dir = install_root / "Locano AI Studio"
    install_log = logs_dir / "installer-install.log"
    logs_dir.mkdir(parents=True, exist_ok=True)
    try:
        install_cmd = [
            str(artifact),
            "/VERYSILENT",
            "/SUPPRESSMSGBOXES",
            "/NORESTART",
            "/SP-",
            f"/DIR={install_dir}",
            "/TASKS=",
            f"/LOG={install_log}",
        ]
        try:
            proc = run_command(
                install_cmd,
                cwd=artifact.parent,
                timeout=600,
                log_path=logs_dir / "installer-install-stdout.log",
                check=False,
            )
            reporter.check(proc.returncode == 0, "silent installation exits successfully", f"exit code {proc.returncode}")
        except BuildError as exc:
            reporter.fail(f"silent installation failed: {exc}")

        required_installed = (
            EXE_NAME,
            "_internal/base_library.zip",
            "_internal/PySide6/Qt6Core.dll",
            "_internal/PySide6/Qt6Widgets.dll",
            "_internal/PySide6/plugins/platforms/qwindows.dll",
            "_internal/PySide6/plugins/platforms/qoffscreen.dll",
            "LICENSE",
            "README.txt",
            "unins000.exe",
            "unins000.dat",
        )
        for rel in required_installed:
            reporter.check((install_dir / rel).is_file(), f"installed tree contains {rel}")

        installed_exe = install_dir / EXE_NAME
        if installed_exe.is_file():
            reporter.check(installed_exe.read_bytes()[:2] == b"MZ", "installed executable has a PE header")
            check_pe_version(installed_exe, version, reporter, is_installer=False)
        check_readme(install_dir / "README.txt", version, reporter)
        check_license(install_dir / "LICENSE", reporter)
        problems = find_forbidden_files(install_dir)
        reporter.check(not problems, "installed tree contains no forbidden files", "; ".join(problems[:5]))

        if run_smoke and installed_exe.is_file():
            result = run_smoke_test(installed_exe, log_dir=logs_dir, label="installer-installed")
            if result["ok"]:
                reporter.ok(f"installed executable smoke test passed in {result['elapsed_seconds']}s")
            else:
                reporter.fail(describe_smoke_failure(result, "installed application smoke test"))

        uninstaller = install_dir / "unins000.exe"
        if uninstaller.is_file():
            uninstall_log = logs_dir / "installer-uninstall.log"
            uninstall_cmd = [
                str(uninstaller),
                "/VERYSILENT",
                "/SUPPRESSMSGBOXES",
                "/NORESTART",
                f"/LOG={uninstall_log}",
            ]
            try:
                proc = run_command(
                    uninstall_cmd,
                    cwd=install_dir,
                    timeout=300,
                    log_path=logs_dir / "installer-uninstall-stdout.log",
                    check=False,
                )
                reporter.check(proc.returncode == 0, "silent uninstallation exits successfully", f"exit code {proc.returncode}")
            except BuildError as exc:
                reporter.fail(f"silent uninstallation failed: {exc}")

            deadline = time.monotonic() + 90
            while install_dir.exists() and time.monotonic() < deadline:
                time.sleep(0.5)
            remaining = (
                [path for path in install_dir.rglob("*") if path.is_file()] if install_dir.exists() else []
            )
            reporter.check(
                not remaining,
                "uninstaller removed installed files",
                ", ".join(str(path.relative_to(install_dir)) for path in remaining[:5]),
            )
            if install_dir.exists() and not remaining:
                shutil.rmtree(install_dir, ignore_errors=True)
        else:
            reporter.fail("uninstaller unins000.exe is missing")
    finally:
        if reporter.errors:
            reporter.note(f"installation workspace kept for diagnostics: {install_root}")
        else:
            shutil.rmtree(install_root, ignore_errors=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variant", required=True, choices=("portable", "installer"))
    parser.add_argument("--artifact", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--run-smoke", action="store_true", help="Run the packaged executable smoke test")
    parser.add_argument(
        "--logs-dir",
        default=str(ROOT / "build" / "diagnostics"),
        help="Directory for validation reports and process logs",
    )
    parser.add_argument("--github-output", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    artifact = Path(args.artifact).resolve()
    logs_dir = Path(args.logs_dir).resolve()
    if not SEMVER_RE.fullmatch(args.version):
        gh_error(f"Invalid --version {args.version!r}; expected MAJOR.MINOR.PATCH")
        return 1
    reporter = Reporter(args.variant, logs_dir)
    try:
        if args.variant == "portable":
            validate_portable(artifact, args.version, reporter, run_smoke=args.run_smoke, logs_dir=logs_dir)
        else:
            validate_installer(artifact, args.version, reporter, run_smoke=args.run_smoke, logs_dir=logs_dir)
        reporter.finish()
        if args.github_output:
            import hashlib

            digest = hashlib.sha256()
            with artifact.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
            write_github_output(
                {
                    "variant": args.variant,
                    "artifact_path": str(artifact),
                    "artifact_name": artifact.name,
                    "sha256": digest.hexdigest(),
                    "size_bytes": artifact.stat().st_size,
                }
            )
        print(f"{args.variant} artifact validation passed.")
        return 0
    except BuildError as exc:
        gh_error(str(exc))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
