"""Windows startup registration (HKCU Run key). No effect on other platforms."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

log = logging.getLogger(__name__)

RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
# Registry value name kept as "LocalAIStudio" so existing startup entries stay intact.
VALUE_NAME = "LocalAIStudio"


def launch_command(start_minimized: bool = False) -> str:
    if getattr(sys, "frozen", False):
        command = f'"{sys.executable}"'
    else:
        exe = Path(sys.executable)
        pythonw = exe.with_name("pythonw.exe")
        interpreter = str(pythonw if pythonw.exists() else exe)
        command = f'"{interpreter}" -m local_ai_studio'
    if start_minimized:
        command += " --minimized"
    return command


def is_enabled() -> bool:
    if sys.platform != "win32":
        return False
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY, 0, winreg.KEY_READ) as key:
            value, _ = winreg.QueryValueEx(key, VALUE_NAME)
            return bool(value)
    except OSError:
        return False


def apply(enabled: bool, start_minimized: bool = False) -> tuple[bool, str]:
    if sys.platform != "win32":
        return False, "Launch at startup is only supported on Windows."
    try:
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_CURRENT_USER, RUN_KEY, 0, winreg.KEY_SET_VALUE
        ) as key:
            if enabled:
                winreg.SetValueEx(key, VALUE_NAME, 0, winreg.REG_SZ, launch_command(start_minimized))
                return True, "Locano AI Studio will start when you sign in to Windows."
            try:
                winreg.DeleteValue(key, VALUE_NAME)
            except FileNotFoundError:
                pass
            return True, "Launch at startup disabled."
    except OSError as exc:
        log.warning("Could not update startup registration: %s", exc)
        return False, f"Could not update Windows startup settings: {exc}"
