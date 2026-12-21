"""Static validation of Locano packaging configuration.

Checks the PyInstaller spec, Inno Setup script, package README, release-notes
template, icons, dependency pins and the declared source version. This runs in
CI before any expensive build and is intentionally independent of PyInstaller.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import (  # noqa: E402
    APP_NAME,
    ROOT,
    BuildError,
    gh_error,
    parse_requirements,
    read_source_versions,
    validate_source_versions,
)

TEMPLATE_PLACEHOLDERS = {
    "{{TAG}}",
    "{{VERSION}}",
    "{{ADDED_SECTION}}",
    "{{CHANGED_SECTION}}",
    "{{FIXED_SECTION}}",
    "{{OTHER_SECTION}}",
    "{{CHANGELOG_NOTE}}",
    "{{ARTIFACTS_TABLE}}",
    "{{VARIANTS_TABLE}}",
    "{{CHECKSUMS_FILE}}",
    "{{REPO_URL}}",
    "{{GENERATED_NOTES}}",
}

PACKAGE_README_PLACEHOLDERS = {"{{VERSION}}", "{{PACKAGE_TYPE}}", "{{VARIANT}}"}


def check(condition: bool, message: str, errors: list[str]) -> None:
    if condition:
        print(f"  OK   {message}")
    else:
        print(f"  FAIL {message}")
        errors.append(message)


def require_file(path: Path, errors: list[str]) -> bool:
    if path.is_file() and path.stat().st_size > 0:
        print(f"  OK   {path.relative_to(ROOT).as_posix()}")
        return True
    print(f"  FAIL missing or empty: {path.relative_to(ROOT).as_posix()}")
    errors.append(f"missing or empty: {path.relative_to(ROOT).as_posix()}")
    return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    errors: list[str] = []

    print("Required packaging files:")
    required = [
        ROOT / "run.py",
        ROOT / "packaging" / "local_ai_studio.spec",
        ROOT / "packaging" / "version_info.txt",
        ROOT / "packaging" / "locano.iss",
        ROOT / "packaging" / "PACKAGE-README.txt",
        ROOT / "packaging" / "release_notes_template.md",
        ROOT / "assets" / "icon.ico",
        ROOT / "assets" / "icon.png",
        ROOT / "LICENSE",
        ROOT / "requirements.txt",
        ROOT / "requirements-dev.txt",
        ROOT / "scripts" / "build" / "build_windows.py",
        ROOT / "scripts" / "build" / "validate_artifacts.py",
        ROOT / "scripts" / "build" / "generate_checksums.py",
        ROOT / "scripts" / "build" / "generate_release_notes.py",
    ]
    for path in required:
        require_file(path, errors)

    print("Version metadata:")
    try:
        versions = validate_source_versions()
        print(f"  OK   version {versions['version']} is consistent in pyproject.toml, __init__.py and version_info.txt")
    except BuildError as exc:
        print(f"  FAIL {exc}")
        errors.append(str(exc))
        versions = read_source_versions()

    source = versions["pyproject_data"]
    runtime_deps = list(source.get("project", {}).get("dependencies", []))
    dev_deps = list(source.get("project", {}).get("optional-dependencies", {}).get("dev", []))
    requirements = parse_requirements(ROOT / "requirements.txt")
    dev_requirements_file = parse_requirements(ROOT / "requirements-dev.txt")
    dev_requirements = [item for item in dev_requirements_file if not item.startswith("-r ")]
    print("Dependency pins:")
    check(
        sorted(runtime_deps) == sorted(requirements),
        "requirements.txt matches [project].dependencies in pyproject.toml",
        errors,
    )
    check(
        "-r requirements.txt" in dev_requirements_file,
        "requirements-dev.txt includes requirements.txt",
        errors,
    )
    check(
        sorted(dev_deps) == sorted(dev_requirements),
        "requirements-dev.txt matches [project.optional-dependencies].dev",
        errors,
    )
    for item in requirements:
        check("==" in item, f"runtime dependency is pinned: {item}", errors)

    print("PyInstaller spec:")
    spec_path = ROOT / "packaging" / "local_ai_studio.spec"
    if spec_path.is_file():
        spec = spec_path.read_text(encoding="utf-8")
        checks = [
            ('name="LocanoAIStudio"' in spec, "output executable is named LocanoAIStudio"),
            ('"packaging" / "version_info.txt"' in spec, "Windows version resource is embedded"),
            ('"assets" / "icon.ico"' in spec, "application icon is embedded"),
            ('"assets" / "icon.png"' in spec, "application PNG asset is bundled"),
            ('collect_data_files("certifi")' in spec, "certifi CA bundle is collected"),
            ('"pynvml"' in spec, "pynvml hidden import is declared"),
            ('collect_submodules("markdown_it")' in spec, "markdown-it-py presets are collected"),
            ('collect_submodules("pygments.lexers")' in spec, "Pygments lexers are collected"),
            ("LOCAL_AI_STUDIO_CONSOLE_BUILD" in spec, "console debug build switch is preserved"),
            ("llama-server" not in spec and ".gguf" not in spec, "spec does not bundle llama.cpp or models"),
        ]
        for condition, message in checks:
            check(condition, message, errors)

    print("Inno Setup script:")
    iss_path = ROOT / "packaging" / "locano.iss"
    if iss_path.is_file():
        iss = iss_path.read_text(encoding="utf-8")
        checks = [
            ("#ifndef LocanoVersion" in iss, "version is supplied by the build script"),
            ("[Setup]" in iss, "has [Setup] section"),
            ("[Files]" in iss, "has [Files] section"),
            ("[Icons]" in iss, "has [Icons] section"),
            ("[Tasks]" in iss, "has optional desktop icon task"),
            ("[Run]" in iss, "has optional post-install launch"),
            ("ArchitecturesAllowed=x64os" in iss, "installer is x64-only"),
            ("ArchitecturesInstallIn64BitMode=x64os" in iss, "installer uses 64-bit install mode"),
            ("PrivilegesRequired=lowest" in iss, "default install is per-user without admin rights"),
            ("OutputBaseFilename={#LocanoOutputBaseFilename}" in iss, "artifact name is supplied by the build script"),
            ("SetupIconFile={#LocanoIconFile}" in iss, "setup icon is supplied"),
            ("UninstallDisplayIcon={app}\\{#LocanoAppExeName}" in iss, "uninstall entry uses the app icon"),
            ('Source: "{#LocanoSourceDir}\\*"' in iss, "files come from the staged package directory"),
            ("Excludes:" in iss and ".gguf" in iss, "installer excludes model files as a safety net"),
            ("{uninstallexe}" in iss, "installer creates a Start Menu uninstall shortcut"),
            (not re.search(r"(?m)^\s*\[UninstallDelete\]", iss), "uninstaller does not delete user data"),
        ]
        for condition, message in checks:
            check(condition, message, errors)

    print("Package README and release-notes template:")
    readme_path = ROOT / "packaging" / "PACKAGE-README.txt"
    if readme_path.is_file():
        readme = readme_path.read_text(encoding="utf-8")
        for placeholder in sorted(PACKAGE_README_PLACEHOLDERS):
            check(placeholder in readme, f"package README contains {placeholder}", errors)
        check("llama-server" in readme, "package README explains the llama.cpp requirement", errors)
        check("CUDA" in readme and "CPU" in readme, "package README explains CPU vs CUDA", errors)
        check("portable.flag" in readme, "package README explains portable mode", errors)

    template_path = ROOT / "packaging" / "release_notes_template.md"
    if template_path.is_file():
        template = template_path.read_text(encoding="utf-8")
        for placeholder in sorted(TEMPLATE_PLACEHOLDERS):
            check(placeholder in template, f"release-notes template contains {placeholder}", errors)
        check("CPU" in template and "CUDA" in template, "release-notes template explains CPU vs CUDA", errors)

    print("Assets:")
    ico = ROOT / "assets" / "icon.ico"
    png = ROOT / "assets" / "icon.png"
    if ico.is_file():
        check(ico.read_bytes()[:4] == b"\x00\x00\x01\x00", "assets/icon.ico has an ICO header", errors)
    if png.is_file():
        check(png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n", "assets/icon.png has a PNG header", errors)
    license_path = ROOT / "LICENSE"
    if license_path.is_file():
        license_text = license_path.read_text(encoding="utf-8", errors="replace")
        check("MIT License" in license_text, "LICENSE is the MIT license", errors)
    if ico.is_file() and png.is_file():
        check(ico.stat().st_size > 10_000 and png.stat().st_size > 10_000, "icons are non-trivial files", errors)

    print("Repository hygiene:")
    try:
        proc = subprocess.run(
            ["git", "ls-files", "-z"],
            cwd=str(ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        tracked = [name for name in proc.stdout.decode("utf-8", errors="replace").split("\0") if name]
        forbidden_tracked = []
        for name in tracked:
            lower = name.lower()
            base = lower.rsplit("/", 1)[-1]
            if lower.endswith((".gguf", ".ggml", ".safetensors", ".db", ".sqlite", ".sqlite3", ".log")):
                forbidden_tracked.append(name)
            elif base in {"secrets.dat", "settings.json"} or base.startswith(".env") and base != ".env.example":
                forbidden_tracked.append(name)
        check(
            not forbidden_tracked,
            "no model files, databases, logs, secrets or local env files are tracked"
            + (f" (found: {', '.join(forbidden_tracked[:5])})" if forbidden_tracked else ""),
            errors,
        )
    except FileNotFoundError:
        print("  SKIP git is not available; skipped tracked-file scan")

    if errors:
        print(f"\n{len(errors)} packaging validation check(s) failed.")
        for message in errors:
            gh_error(message)
        return 1
    print("\nPackaging configuration is valid.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
