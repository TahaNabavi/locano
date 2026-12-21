"""Dev utility: list icon names referenced in Python code that have no SVG body."""
from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from local_ai_studio.ui import icons  # noqa: E402

KNOWN = set(icons._ICONS)

CALLS = {"icon", "pixmap", "icon_button", "IconBadge", "make_button", "link_button", "page_icon", "StatePill"}


def main() -> int:
    missing: dict[str, set[str]] = {}
    for path in sorted((ROOT / "local_ai_studio").rglob("*.py")):
        if path.name == "icons.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = func.id if isinstance(func, ast.Name) else (func.attr if isinstance(func, ast.Attribute) else "")
            if name not in CALLS and "icon" not in name.lower():
                continue
            for kw in node.keywords:
                if kw.arg in ("icon_name", "icon", "name") and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                    if kw.value.value not in KNOWN:
                        missing.setdefault(kw.value.value, set()).add(f"{path.relative_to(ROOT)}:{node.lineno}")
            if name in ("icon", "pixmap", "icon_button", "IconBadge", "page_icon", "set_icon") and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                if node.args[0].value not in KNOWN:
                    missing.setdefault(node.args[0].value, set()).add(f"{path.relative_to(ROOT)}:{node.lineno}")
            # Only the documented icon-name parameters are inspected. Other string
            # arguments (tooltips, variants, tone names such as "accent" or "neutral")
            # are not icon names and must not be reported as missing icons.
            # Helper functions like page_icon("...") and widget.set_icon("...") are
            # covered by CALLS and the first-positional-argument check above.
    if not missing:
        print("All referenced icon names exist.")
        return 0
    for key in sorted(missing):
        print(f"MISSING {key!r}:")
        for loc in sorted(missing[key]):
            print(f"    {loc}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
