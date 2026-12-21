"""Generate or verify SHA256SUMS.txt for release assets."""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import BuildError, gh_error  # noqa: E402

DEFAULT_EXCLUDES = {"SHA256SUMS.txt", "ARTIFACTS.md"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect_files(directory: Path, excludes: set[str]) -> list[Path]:
    if not directory.is_dir():
        raise BuildError(f"Assets directory does not exist: {directory}")
    files = [
        path
        for path in directory.iterdir()
        if path.is_file() and path.name not in excludes and not path.name.startswith(".")
    ]
    files.sort(key=lambda p: p.name.lower())
    return files


def write_checksums(directory: Path, output: Path, excludes: set[str]) -> list[tuple[str, str]]:
    files = collect_files(directory, excludes)
    if not files:
        raise BuildError(f"No release files found in {directory}")
    rows: list[tuple[str, str]] = []
    for path in files:
        rows.append((sha256_file(path), path.name))
    lines = [f"{digest}  {name}\n" for digest, name in rows]
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(output.name + ".tmp")
    with tmp.open("w", encoding="ascii", newline="\n") as handle:
        handle.writelines(lines)
    os.replace(tmp, output)
    return rows


def verify_checksums(directory: Path, checksum_file: Path, excludes: set[str]) -> None:
    if not checksum_file.is_file():
        raise BuildError(f"Checksum file does not exist: {checksum_file}")
    entries: list[tuple[str, str]] = []
    for line_no, raw in enumerate(checksum_file.read_text(encoding="ascii").splitlines(), start=1):
        if not raw.strip():
            continue
        if "  " not in raw:
            raise BuildError(f"Malformed checksum line {line_no}: {raw!r}")
        digest, name = raw.split("  ", 1)
        name = name.strip()
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise BuildError(f"Malformed SHA-256 on line {line_no}: {digest!r}")
        if not name or "/" in name or "\\" in name or name in {".", ".."}:
            raise BuildError(f"Unsafe file name on checksum line {line_no}: {name!r}")
        entries.append((digest, name))

    if not entries:
        raise BuildError(f"Checksum file is empty: {checksum_file}")

    names = [name for _, name in entries]
    if len(names) != len(set(names)):
        raise BuildError("Checksum file contains duplicate file names")

    expected_files = {path.name for path in collect_files(directory, excludes)}
    listed_files = set(names)
    missing_from_disk = sorted(listed_files - expected_files)
    missing_from_list = sorted(expected_files - listed_files)
    if missing_from_disk:
        raise BuildError(f"Files listed in checksums but missing on disk: {', '.join(missing_from_disk)}")
    if missing_from_list:
        raise BuildError(f"Release files missing from checksums: {', '.join(missing_from_list)}")

    for digest, name in entries:
        actual = sha256_file(directory / name)
        if actual != digest:
            raise BuildError(f"SHA-256 mismatch for {name}: expected {digest}, got {actual}")

    print(f"Verified {len(entries)} file(s) against {checksum_file.name}.")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", required=True, help="Directory containing release files")
    parser.add_argument("--output", default="", help="Output checksum file (default: <dir>/SHA256SUMS.txt)")
    parser.add_argument("--check", default="", help="Verify an existing checksum file instead of writing one")
    parser.add_argument(
        "--exclude",
        action="append",
        default=[],
        help="Additional file name to exclude (repeatable)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    directory = Path(args.dir).resolve()
    excludes = set(DEFAULT_EXCLUDES)
    excludes.update(args.exclude)
    try:
        if args.check:
            verify_checksums(directory, Path(args.check).resolve(), excludes)
        else:
            output = Path(args.output).resolve() if args.output else directory / "SHA256SUMS.txt"
            rows = write_checksums(directory, output, excludes)
            print(f"Wrote {output} ({len(rows)} file(s)):")
            for digest, name in rows:
                print(f"{digest}  {name}")
        return 0
    except BuildError as exc:
        gh_error(str(exc))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
