"""End-to-end UI smoke test: launch the real application in offscreen mode."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def test_version_flag(capsys):
    from local_ai_studio.app import main
    from local_ai_studio import APP_NAME, VERSION

    assert main(["--version"]) == 0
    assert f"{APP_NAME} {VERSION}" in capsys.readouterr().out


@pytest.mark.skipif(sys.platform != "win32", reason="Windows offscreen smoke test")
def test_full_ui_smoke_test(tmp_path: Path):
    home = tmp_path / "home"
    home.mkdir()
    out = tmp_path / "smoke-out"
    settings = {
        "general": {"first_run_complete": True, "appearance": {"theme": "dark", "accent": "violet"}},
        "models": {"directories": [], "auto_scan_on_startup": False},
        "inference": {"server_executable": r"C:\nonexistent\llama-server.exe"},
        "performance": {"monitor_gpu": False, "refresh_interval_s": 0.5},
        "advanced": {"log_level": "WARNING"},
    }
    (home / "settings.json").write_text(json.dumps(settings), encoding="utf-8")

    env = os.environ.copy()
    env["LOCAL_AI_STUDIO_HOME"] = str(home)
    env["QT_QPA_PLATFORM"] = "offscreen"
    fonts = Path(r"C:\Windows\Fonts")
    if fonts.is_dir():
        env["QT_QPA_FONTDIR"] = str(fonts)
    env.pop("LOCAL_AI_STUDIO_PORTABLE", None)

    proc = subprocess.run(
        [sys.executable, "-m", "local_ai_studio", "--smoke-test", "--smoke-out", str(out)],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=180,
    )
    report_path = out / "smoke-report.txt"
    report = report_path.read_text(encoding="utf-8") if report_path.exists() else ""
    combined = proc.stdout + "\n" + proc.stderr + "\n" + report
    assert proc.returncode == 0, combined
    assert "RESULT: PASS" in proc.stdout, combined
    assert "RESULT: PASS" in report, combined
    assert "backend: unavailable" in report
    assert "library: models=0 loadable=0" in report
    assert "theme switch: ok" in report

    for page in ("overview", "models", "chat", "playground", "server", "runtime", "performance", "settings"):
        assert f"page {page}:" in report
        assert "rendered" in report

    report_file = next(line for line in report.splitlines() if line.startswith("data dir:"))
    assert str(home) in report_file

    # Smoke mode must not leave a llama-server process running and must persist
    # the theme change back to the original values.
    saved = json.loads((home / "settings.json").read_text(encoding="utf-8"))
    assert saved["general"]["appearance"] == {"theme": "dark", "accent": "violet", "ui_scale": 1.0}
    assert saved["models"]["directories"] == []
    assert (home / "studio.db").exists()
    assert (home / "logs" / "app.log").exists()
