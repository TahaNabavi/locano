"""Build and package Locano for Windows.

Examples:
    python scripts/build/build_windows.py --bundle-only
    python scripts/build/build_windows.py --variant portable
    python scripts/build/build_windows.py --variant installer
    python scripts/build/build_windows.py --package-only --variant portable --bundle-dir dist/LocanoAIStudio
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import (  # noqa: E402
    APP_NAME,
    EXE_NAME,
    ROOT,
    BuildError,
    describe_smoke_failure,
    find_forbidden_files,
    find_iscc,
    gh_error,
    run_command,
    run_smoke_test,
    validate_source_versions,
    write_github_output,
)

DIAGNOSTICS = ROOT / "build" / "diagnostics"
VARIANTS = ("portable", "installer")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--variant",
        choices=("portable", "installer", "both"),
        default="portable",
        help="Distribution variant(s) to package (default: portable)",
    )
    parser.add_argument(
        "--version",
        default="",
        help="Plain version to build; must match all source version declarations",
    )
    parser.add_argument(
        "--bundle-dir",
        default=str(ROOT / "dist" / "LocanoAIStudio"),
        help="PyInstaller onedir bundle directory",
    )
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "release"),
        help="Directory for finished release files",
    )
    parser.add_argument("--bundle-only", action="store_true", help="Build the PyInstaller bundle and stop")
    parser.add_argument(
        "--package-only",
        action="store_true",
        help="Package an existing --bundle-dir without running tests or PyInstaller",
    )
    parser.add_argument("--skip-tests", action="store_true", help="Skip pytest before building")
    parser.add_argument("--skip-smoke", action="store_true", help="Skip the bundled executable smoke test")
    parser.add_argument("--console", action="store_true", help="Build a console executable for debugging")
    parser.add_argument("--iscc", default="", help="Full path to Inno Setup ISCC.exe")
    parser.add_argument(
        "--source-date-epoch",
        type=int,
        default=0,
        help="Unix timestamp used for deterministic ZIP timestamps (default: git commit time)",
    )
    parser.add_argument(
        "--github-output",
        action="store_true",
        help="Write artifact_path, artifact_name, sha256 and size_bytes to $GITHUB_OUTPUT",
    )
    return parser.parse_args(argv)


def artifact_name(variant: str, version: str) -> str:
    suffix = "Portable.zip" if variant == "portable" else "Installer.exe"
    return f"Locano-{version}-Windows-x64-{suffix}"


def package_type(variant: str) -> str:
    return "Portable ZIP" if variant == "portable" else "Windows installer"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_source_date_epoch(explicit: int) -> int:
    if explicit:
        return explicit
    env_value = os.environ.get("SOURCE_DATE_EPOCH", "").strip()
    if env_value:
        try:
            return int(env_value)
        except ValueError:
            raise BuildError(f"SOURCE_DATE_EPOCH is not an integer: {env_value!r}")
    try:
        output = subprocess.check_output(
            ["git", "log", "-1", "--format=%ct"],
            cwd=str(ROOT),
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        if output:
            return int(output)
    except Exception:
        pass
    return int(time.time())


def ensure_icon() -> None:
    icon = ROOT / "assets" / "icon.ico"
    png = ROOT / "assets" / "icon.png"
    if icon.is_file() and png.is_file():
        return
    print("Application icon is missing; generating it with tools/make_icon.py", flush=True)
    run_command(
        [sys.executable, "tools/make_icon.py"],
        cwd=ROOT,
        log_path=DIAGNOSTICS / "make-icon.log",
        timeout=300,
    )
    if not (icon.is_file() and png.is_file()):
        raise BuildError("Icon generation did not produce assets/icon.ico and assets/icon.png")


def build_bundle(args: argparse.Namespace, version: str) -> Path:
    bundle_dir = Path(args.bundle_dir).resolve()
    if not args.skip_tests:
        print("Running test suite before the build...", flush=True)
        run_command(
            [sys.executable, "-m", "pytest", "-q"],
            cwd=ROOT,
            log_path=DIAGNOSTICS / "pytest.log",
            timeout=1800,
        )

    ensure_icon()
    if importlib.util.find_spec("PyInstaller") is None:
        raise BuildError(
            "PyInstaller is not installed in this Python environment. "
            "Run: python -m pip install -r requirements-dev.txt"
        )

    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    bundle_dir.parent.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["PYTHONHASHSEED"] = "0"
    if args.console:
        env["LOCAL_AI_STUDIO_CONSOLE_BUILD"] = "1"
    else:
        env.pop("LOCAL_AI_STUDIO_CONSOLE_BUILD", None)
    epoch = resolve_source_date_epoch(args.source_date_epoch)
    env["SOURCE_DATE_EPOCH"] = str(epoch)

    print(f"Building {APP_NAME} {version} with PyInstaller...", flush=True)
    run_command(
        [
            sys.executable,
            "-m",
            "PyInstaller",
            "--noconfirm",
            "--clean",
            "--distpath",
            str(bundle_dir.parent),
            "--workpath",
            str(ROOT / "build" / "pyinstaller"),
            "packaging/local_ai_studio.spec",
        ],
        cwd=ROOT,
        env=env,
        log_path=DIAGNOSTICS / "pyinstaller.log",
        timeout=3600,
    )

    exe = bundle_dir / EXE_NAME
    if not exe.is_file():
        raise BuildError(f"PyInstaller did not produce the expected executable: {exe}")
    size_mb = sum(path.stat().st_size for path in bundle_dir.rglob("*") if path.is_file()) / (1024 * 1024)
    print(f"Bundle built: {exe} ({size_mb:.1f} MB)", flush=True)

    if not args.skip_smoke:
        print("Running the packaged smoke test...", flush=True)
        result = run_smoke_test(exe, log_dir=DIAGNOSTICS, label="bundle")
        if not result["ok"]:
            raise BuildError(describe_smoke_failure(result, "bundle smoke test"))
        print(f"Packaged smoke test passed in {result['elapsed_seconds']}s.", flush=True)
    return bundle_dir


def check_no_forbidden_files(stage_dir: Path) -> None:
    problems = find_forbidden_files(stage_dir)
    if problems:
        raise BuildError(
            "Refusing to package files that must never ship with Locano:\n  - "
            + "\n  - ".join(problems[:20])
            + ("\n  ..." if len(problems) > 20 else "")
        )


def stage_package(bundle_dir: Path, stage_dir: Path, version: str, variant: str) -> None:
    if not bundle_dir.is_dir():
        raise BuildError(f"Bundle directory does not exist: {bundle_dir}")
    exe = bundle_dir / EXE_NAME
    if not exe.is_file():
        raise BuildError(f"Bundle is missing {EXE_NAME}: {bundle_dir}")

    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(bundle_dir, stage_dir)

    shutil.copy2(ROOT / "LICENSE", stage_dir / "LICENSE")
    template = (ROOT / "packaging" / "PACKAGE-README.txt").read_text(encoding="utf-8")
    readme = (
        template.replace("{{VERSION}}", version)
        .replace("{{PACKAGE_TYPE}}", package_type(variant))
        .replace("{{VARIANT}}", variant)
    )
    (stage_dir / "README.txt").write_text(readme, encoding="utf-8", newline="\r\n")

    check_no_forbidden_files(stage_dir)
    print(f"Staged {package_type(variant)} in {stage_dir}", flush=True)


def make_portable_zip(stage_dir: Path, output_path: Path, epoch: int) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        output_path.unlink()
    date_time = time.gmtime(max(epoch, 315532800))[:6]
    files = sorted((path for path in stage_dir.rglob("*") if path.is_file()), key=lambda p: p.as_posix().lower())
    print(f"Creating {output_path.name} from {len(files)} file(s)...", flush=True)
    with zipfile.ZipFile(
        output_path,
        "w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=9,
        allowZip64=True,
    ) as archive:
        for path in files:
            arcname = path.relative_to(stage_dir).as_posix()
            info = zipfile.ZipInfo(arcname, date_time=date_time)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            with archive.open(info, "w") as dst, path.open("rb") as src:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
    if not output_path.is_file() or output_path.stat().st_size == 0:
        raise BuildError(f"Portable ZIP was not created: {output_path}")


def make_installer(stage_dir: Path, output_path: Path, version: str, iscc_arg: str) -> None:
    iscc = find_iscc(iscc_arg or None)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        output_path.unlink()
    defines = [
        f"/DLocanoVersion={version}",
        f"/DLocanoVersion4={version}.0",
        f"/DLocanoSourceDir={stage_dir}",
        f"/DLocanoOutputDir={output_path.parent}",
        f"/DLocanoOutputBaseFilename={output_path.stem}",
        f"/DLocanoIconFile={ROOT / 'assets' / 'icon.ico'}",
        f"/DLocanoLicenseFile={ROOT / 'LICENSE'}",
    ]
    print(f"Compiling installer with {iscc}...", flush=True)
    run_command(
        [str(iscc), *defines, str(ROOT / "packaging" / "locano.iss")],
        cwd=ROOT,
        log_path=DIAGNOSTICS / "iscc.log",
        timeout=1800,
    )
    if not output_path.is_file() or output_path.stat().st_size == 0:
        raise BuildError(f"Inno Setup did not produce the expected installer: {output_path}")


def git_sha() -> str:
    if os.environ.get("GITHUB_SHA"):
        return os.environ["GITHUB_SHA"]
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return ""


def write_build_info(
    *,
    variant: str,
    version: str,
    artifact: Path,
    bundle_dir: Path,
    epoch: int,
) -> dict[str, Any]:
    try:
        import importlib.metadata

        pyinstaller_version = importlib.metadata.version("pyinstaller")
    except Exception:
        pyinstaller_version = "unknown"
    info = {
        "app": APP_NAME,
        "version": version,
        "variant": variant,
        "package_type": package_type(variant),
        "artifact": artifact.name,
        "sha256": sha256_file(artifact),
        "size_bytes": artifact.stat().st_size,
        "bundle_size_bytes": sum(path.stat().st_size for path in bundle_dir.rglob("*") if path.is_file()),
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "pyinstaller": pyinstaller_version,
        "git_sha": git_sha(),
        "source_date_epoch": epoch,
        "runner_os": os.environ.get("ImageOS") or platform.platform(),
    }
    DIAGNOSTICS.mkdir(parents=True, exist_ok=True)
    path = DIAGNOSTICS / f"build-info-{variant}.json"
    path.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {path}", flush=True)
    return info


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    os.chdir(ROOT)
    try:
        if args.bundle_only and args.package_only:
            raise BuildError("--bundle-only and --package-only cannot be used together")
        variants = list(VARIANTS) if args.variant == "both" else [args.variant]
        versions = validate_source_versions(args.version or None)
        version = versions["version"]
        bundle_dir = Path(args.bundle_dir).resolve()
        output_dir = Path(args.output_dir).resolve()
        epoch = resolve_source_date_epoch(args.source_date_epoch)

        print(f"== {APP_NAME} {version} build ==", flush=True)
        print(f"Project:     {ROOT}", flush=True)
        print(f"Python:      {sys.executable} ({platform.python_version()})", flush=True)
        print(f"Variants:    {', '.join(variants)}", flush=True)
        print(f"Bundle dir:  {bundle_dir}", flush=True)
        print(f"Output dir:  {output_dir}", flush=True)
        print(f"ZIP epoch:   {epoch}", flush=True)

        if not args.package_only:
            build_bundle(args, version)
        if args.bundle_only:
            print("Bundle-only build complete.", flush=True)
            return 0

        results: list[dict[str, Any]] = []
        for variant in variants:
            name = artifact_name(variant, version)
            stage_dir = ROOT / "build" / "package" / Path(name).stem
            artifact = output_dir / name
            stage_package(bundle_dir, stage_dir, version, variant)
            if variant == "portable":
                make_portable_zip(stage_dir, artifact, epoch)
            else:
                make_installer(stage_dir, artifact, version, args.iscc)
            if not artifact.is_file():
                raise BuildError(f"Packaging did not create {artifact}")
            info = write_build_info(
                variant=variant,
                version=version,
                artifact=artifact,
                bundle_dir=bundle_dir,
                epoch=epoch,
            )
            results.append(info)
            print(
                f"Built {artifact} ({artifact.stat().st_size / (1024 * 1024):.1f} MB, "
                f"sha256 {info['sha256']})",
                flush=True,
            )

        if args.github_output:
            outputs: dict[str, Any] = {}
            for info in results:
                variant = info["variant"]
                artifact = output_dir / info["artifact"]
                outputs[f"artifact_path_{variant}"] = str(artifact)
                outputs[f"artifact_name_{variant}"] = info["artifact"]
                outputs[f"sha256_{variant}"] = info["sha256"]
                outputs[f"size_bytes_{variant}"] = info["size_bytes"]
                if len(results) == 1:
                    outputs["artifact_path"] = str(artifact)
                    outputs["artifact_name"] = info["artifact"]
                    outputs["sha256"] = info["sha256"]
                    outputs["size_bytes"] = info["size_bytes"]
            write_github_output(outputs)

        print("\nBuild complete:", flush=True)
        for info in results:
            print(f"  {info['artifact']}", flush=True)
        return 0
    except BuildError as exc:
        gh_error(str(exc))
        return 1
    except KeyboardInterrupt:
        gh_error("Build interrupted")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
