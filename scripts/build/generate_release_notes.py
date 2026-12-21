"""Generate release notes and an artifact manifest from verified release files.

Release notes are assembled from:
  * the matching CHANGELOG.md section (never invented)
  * the artifact files actually present in the assets directory
  * GitHub's generated commit notes, when supplied
  * a static project template covering requirements, installation and limitations
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import APP_NAME, ROOT, BuildError, gh_error, human_size  # noqa: E402

SECTION_KEYS = {
    "added": "added",
    "changed": "changed",
    "fixed": "fixed",
    "security": "security",
    "removed": "removed",
    "deprecated": "deprecated",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract_changelog(text: str, version: str) -> tuple[dict[str, str], str | None]:
    header = re.compile(
        rf"^##\s+\[?v?{re.escape(version)}\]?(?:\s*-\s*(.*?))?\s*$",
        re.MULTILINE,
    )
    match = header.search(text)
    if not match:
        return {}, None
    date = (match.group(1) or "").strip() or None
    start = match.end()
    next_header = re.search(r"^##\s+", text[start:], re.MULTILINE)
    body = text[start : start + next_header.start()] if next_header else text[start:]
    sections: dict[str, list[str]] = {}
    current: str | None = None
    for line in body.splitlines():
        if re.match(r"^\[[^\]]+\]:\s+\S+", line):
            # Stop before Markdown reference-link definitions at the end of the file.
            break
        sub = re.match(r"^###\s+(.+?)\s*$", line)
        if sub:
            current = SECTION_KEYS.get(sub.group(1).strip().lower(), sub.group(1).strip().lower())
            sections.setdefault(current, [])
            continue
        if current is not None:
            sections[current].append(line)
    cleaned: dict[str, str] = {}
    for key, lines in sections.items():
        value = "\n".join(lines).strip()
        if value:
            cleaned[key] = value
    return cleaned, date


def changelog_section(sections: dict[str, str], key: str) -> str:
    value = sections.get(key, "").strip()
    return value or "_No entries were recorded in `CHANGELOG.md` for this release._"


def other_changes(sections: dict[str, str]) -> str:
    blocks: list[str] = []
    for key, label in (("security", "Security"), ("removed", "Removed"), ("deprecated", "Deprecated")):
        value = sections.get(key, "").strip()
        if value:
            blocks.append(f"**{label}**\n\n{value}")
    if not blocks:
        return "_No other changes were recorded in `CHANGELOG.md` for this release._"
    return "\n\n".join(blocks)


def classify_asset(path: Path) -> str:
    name = path.name
    if name.endswith("-Windows-x64-Portable.zip"):
        return "Portable ZIP"
    if name.endswith("-Windows-x64-Installer.exe"):
        return "Windows installer"
    return "Additional asset"


def release_files(assets_dir: Path) -> list[Path]:
    if not assets_dir.is_dir():
        raise BuildError(f"Assets directory does not exist: {assets_dir}")
    ignored = {"SHA256SUMS.txt", "ARTIFACTS.md", "release-notes.md"}
    files = [
        path
        for path in assets_dir.iterdir()
        if path.is_file() and path.name not in ignored and not path.name.startswith(".")
    ]
    files.sort(key=lambda p: p.name.lower())
    if not files:
        raise BuildError(f"No release packages found in {assets_dir}")
    packages = [path for path in files if classify_asset(path) != "Additional asset"]
    if not packages:
        raise BuildError(
            "No Locano Windows packages were found. Expected a "
            "*Windows-x64-Portable.zip or *Windows-x64-Installer.exe file."
        )
    return files


def artifact_rows(files: list[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in files:
        rows.append(
            {
                "name": path.name,
                "type": classify_asset(path),
                "size": human_size(path.stat().st_size),
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    return rows


def render_table(rows: list[dict[str, Any]], checksum_name: str = "SHA256SUMS.txt") -> str:
    lines = [
        "| File | Type | Size | SHA-256 |",
        "| --- | --- | ---: | --- |",
    ]
    for row in rows:
        lines.append(f"| `{row['name']}` | {row['type']} | {row['size']} | `{row['sha256']}` |")
    lines.append(f"| `{checksum_name}` | SHA-256 checksums | - | See file |")
    return "\n".join(lines)


def render_variants(rows: list[dict[str, Any]], version: str) -> str:
    """Describe only the build variants that are actually attached to this release."""
    descriptions = {
        "Portable ZIP": (
            "Windows x64 - Portable (ZIP)",
            f"`Locano-{version}-Windows-x64-Portable.zip`",
            "Standalone ZIP; extract and run. No installer or administrator rights required.",
        ),
        "Windows installer": (
            "Windows x64 - Installer (EXE)",
            f"`Locano-{version}-Windows-x64-Installer.exe`",
            "Per-user Inno Setup installer with Start Menu and optional desktop shortcuts, "
            "plus a standard uninstaller.",
        ),
    }
    lines = [
        "| Variant | File | Description |",
        "| --- | --- | --- |",
    ]
    included: list[str] = []
    for row in rows:
        kind = row["type"]
        if kind in descriptions and kind not in included:
            variant, pattern, description = descriptions[kind]
            included.append(kind)
            lines.append(f"| {variant} | `{row['name']}` | {description} |")
    missing = [descriptions[kind][0] for kind in descriptions if kind not in included]
    if not missing:
        lines.append("")
        lines.append(
            "Both Windows x64 variants are included in this release and were validated "
            "before publication."
        )
    else:
        lines.append("")
        lines.append(
            "Only the variant(s) listed above are attached to this release; "
            f"{', '.join(missing)} is not part of it."
        )
    return "\n".join(lines)


def render_manifest(
    *,
    version: str,
    tag: str,
    repo: str,
    rows: list[dict[str, Any]],
    checksum_name: str,
) -> str:
    repo_url = f"https://github.com/{repo}" if repo else ""
    lines = [
        f"# {APP_NAME} {tag} - Artifact manifest",
        "",
        f"Release tag: `{tag}`  ",
        f"Application version: `{version}`  ",
    ]
    if repo_url:
        lines.append(f"Repository: {repo_url}  ")
    lines += [
        "",
        "## Downloadable artifacts",
        "",
        render_table(rows, checksum_name),
        "",
        "## What each package contains",
        "",
        "**Portable ZIP** - the complete PyInstaller onedir bundle, `LICENSE` and a package",
        "README. Extract the whole archive to a writable folder and run",
        "`LocanoAIStudio.exe`. Keep the `_internal` folder beside the executable. No",
        "installer, administrator rights or registry changes are required.",
        "",
        "**Windows installer** - the same application files installed by Inno Setup. The",
        "default install is per-user and does not require administrator rights; the",
        "installer supports an optional desktop shortcut, a Start Menu shortcut and a",
        "standard uninstaller. User data is not removed by the uninstaller.",
        "",
        "## Runtime requirements",
        "",
        "- Windows 10 or Windows 11 x64.",
        "- A user-supplied `llama-server.exe` from a CPU or CUDA build of llama.cpp, with",
        "  the DLLs that ship beside it. Locano does not bundle llama.cpp.",
        "- One or more GGUF model files. Models are never included in these packages.",
        "- Internet access only for Hugging Face search and downloads.",
        "- Optional NVIDIA GPU and driver for GPU metrics; CUDA inference additionally",
        "  requires a CUDA-enabled llama.cpp build and a compatible NVIDIA driver.",
        "",
        "## CPU vs CUDA",
        "",
        "Locano is backend-agnostic and ships one Windows package that works with either a",
        "CPU or a CUDA build of llama.cpp. There is no separate Locano CPU or CUDA ZIP",
        "because the inference runtime is deliberately user-supplied and is not embedded in",
        "the application. Install the llama.cpp build that matches your hardware, select",
        "its `llama-server.exe` in **Settings -> Inference**, and keep its DLLs together.",
        "The presence of an NVIDIA GPU alone does not enable CUDA inference.",
        "",
        "## Checksums",
        "",
        f"Every package is listed in `{checksum_name}`. Verify before running:",
        "",
        "```powershell",
        "Get-FileHash .\\Locano-...-Windows-x64-Portable.zip -Algorithm SHA256",
        "Get-Content .\\SHA256SUMS.txt",
        "```",
        "",
        "## Not included",
        "",
        "llama.cpp binaries, GGUF/GGML model files, user settings, chats, databases,",
        "Hugging Face tokens, logs and any other personal data are not part of these",
        "packages.",
        "",
    ]
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", required=True)
    parser.add_argument("--tag", default="")
    parser.add_argument("--assets-dir", required=True)
    parser.add_argument("--output", default="release-notes.md")
    parser.add_argument("--manifest", default="")
    parser.add_argument("--generated-notes", default="")
    parser.add_argument("--template", default=str(ROOT / "packaging" / "release_notes_template.md"))
    parser.add_argument("--repo", default="")
    parser.add_argument("--github-output", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        version = args.version.strip()
        if not re.fullmatch(r"(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)", version):
            raise BuildError(f"Invalid version {version!r}; expected MAJOR.MINOR.PATCH")
        tag = args.tag.strip() or f"v{version}"
        assets_dir = Path(args.assets_dir).resolve()
        template_path = Path(args.template).resolve()
        if not template_path.is_file():
            raise BuildError(f"Release-notes template not found: {template_path}")

        changelog_path = ROOT / "CHANGELOG.md"
        if not changelog_path.is_file():
            raise BuildError(f"CHANGELOG.md not found at {changelog_path}")
        sections, changelog_date = extract_changelog(
            changelog_path.read_text(encoding="utf-8"), version
        )

        if sections:
            changelog_note = ""
            if changelog_date and changelog_date.lower() == "unreleased":
                changelog_note = (
                    "> The `CHANGELOG.md` entry for this version is marked **Unreleased**; "
                    "the publication date shown by GitHub is the release date."
                )
        else:
            changelog_note = (
                f"> No `CHANGELOG.md` section was found for version `{version}`. The change "
                "sections below are intentionally limited to the GitHub-generated commit "
                "list; no release changes were invented."
            )

        files = release_files(assets_dir)
        rows = artifact_rows(files)
        table = render_table(rows)
        variants_table = render_variants(rows, version)
        checksum_name = "SHA256SUMS.txt"

        generated_path = Path(args.generated_notes).resolve() if args.generated_notes else None
        generated = ""
        if generated_path and generated_path.is_file():
            generated = generated_path.read_text(encoding="utf-8-sig", errors="replace").strip()
        if not generated:
            generated = (
                "_GitHub did not return generated commit notes for this release. "
                f"See the commit history for `{tag}`._"
            )

        template = template_path.read_text(encoding="utf-8")
        repo = args.repo.strip() or os.environ.get("GITHUB_REPOSITORY", "")
        repo_url = f"https://github.com/{repo}" if repo else ""

        replacements = {
            "{{TAG}}": tag,
            "{{VERSION}}": version,
            "{{ADDED_SECTION}}": "## What's new\n\n" + changelog_section(sections, "added"),
            "{{CHANGED_SECTION}}": "## Improvements\n\n" + changelog_section(sections, "changed"),
            "{{FIXED_SECTION}}": "## Bug fixes\n\n" + changelog_section(sections, "fixed"),
            "{{OTHER_SECTION}}": "## Other changes\n\n" + other_changes(sections),
            "{{CHANGELOG_NOTE}}": changelog_note,
            "{{ARTIFACTS_TABLE}}": table,
            "{{VARIANTS_TABLE}}": variants_table,
            "{{CHECKSUMS_FILE}}": checksum_name,
            "{{REPO_URL}}": repo_url,
            "{{GENERATED_NOTES}}": generated,
        }
        notes = template
        for placeholder, value in replacements.items():
            notes = notes.replace(placeholder, value)
        leftovers = sorted(set(re.findall(r"\{\{[A-Z0-9_]+\}\}", notes)))
        if leftovers:
            raise BuildError(f"Unfilled release-notes placeholders: {', '.join(leftovers)}")

        output = Path(args.output).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(notes.rstrip() + "\n", encoding="utf-8")

        manifest_path = (
            Path(args.manifest).resolve()
            if args.manifest
            else assets_dir / "ARTIFACTS.md"
        )
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest = render_manifest(
            version=version,
            tag=tag,
            repo=repo,
            rows=rows,
            checksum_name=checksum_name,
        )
        manifest_path.write_text(manifest.rstrip() + "\n", encoding="utf-8")

        print(f"Wrote release notes: {output}")
        print(f"Wrote artifact manifest: {manifest_path}")
        for row in rows:
            print(f"  {row['name']}  {row['size']}  {row['sha256']}")
        if args.github_output:
            from _common import write_github_output

            write_github_output(
                {
                    "release_notes": str(output),
                    "manifest": str(manifest_path),
                    "tag": tag,
                    "version": version,
                }
            )
        return 0
    except BuildError as exc:
        gh_error(str(exc))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
