"""Validate release tag formatting and source version consistency.

Usage:
    python scripts/build/validate_version.py
    python scripts/build/validate_version.py --version 1.2.0
    python scripts/build/validate_version.py --tag v1.2.0 --github-output
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import (  # noqa: E402
    SEMVER_RE,
    TAG_RE,
    BuildError,
    gh_error,
    validate_source_versions,
    write_github_output,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tag", default="", help="Git tag to validate, e.g. v1.2.0")
    parser.add_argument("--version", default="", help="Plain version to validate, e.g. 1.2.0")
    parser.add_argument(
        "--github-output",
        action="store_true",
        help="Write version, tag, version4 and is_prerelease to $GITHUB_OUTPUT",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        expected = ""
        tag = ""
        if args.tag:
            if not TAG_RE.fullmatch(args.tag):
                raise BuildError(
                    f"Invalid release tag {args.tag!r}. Tags must use the form "
                    "vMAJOR.MINOR.PATCH with no leading zeros, e.g. v1.2.0."
                )
            tag = args.tag
            expected = tag[1:]
        if args.version:
            if not SEMVER_RE.fullmatch(args.version):
                raise BuildError(
                    f"Invalid version {args.version!r}. Use MAJOR.MINOR.PATCH with no leading zeros."
                )
            if expected and expected != args.version:
                raise BuildError(
                    f"Tag {tag!r} and --version {args.version!r} disagree."
                )
            expected = args.version

        versions = validate_source_versions(expected or None)
        version = versions["version"]
        tag = tag or f"v{version}"

        print(f"Version:          {version}")
        print(f"Tag:              {tag}")
        print(f"Windows version:  {versions['version4']}")
        print("Source versions:")
        print(f"  pyproject.toml:                 {versions['pyproject']}")
        print(f"  local_ai_studio/__init__.py:    {versions['package']}")
        print(f"  packaging/version_info.txt:     {versions['version_info_file']}")
        print(f"  version resource tuples:        {versions['version_info_file_tuple']}")

        if args.github_output:
            write_github_output(
                {
                    "version": version,
                    "tag": tag,
                    "version4": versions["version4"],
                    "is_prerelease": "false",
                }
            )
        return 0
    except BuildError as exc:
        gh_error(str(exc))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
