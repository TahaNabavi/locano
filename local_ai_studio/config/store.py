"""Settings persistence: atomic JSON writes with per-field fallback on load."""

from __future__ import annotations

import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel, ValidationError

from ..paths import settings_file
from .models import AppSettings, default_settings

log = logging.getLogger(__name__)


class SettingsStore:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path or settings_file()
        self.settings: AppSettings = default_settings()
        self.load_warnings: list[str] = []
        self._listeners: list[Callable[[AppSettings], None]] = []

    def load(self) -> AppSettings:
        self.load_warnings = []
        if not self.path.exists():
            self.settings = default_settings()
            return self.settings
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raise ValueError("settings root must be an object")
        except (OSError, ValueError) as exc:
            log.warning("Could not read settings (%s); using defaults", exc)
            self.load_warnings.append(f"Settings file unreadable ({exc}); defaults restored.")
            self.settings = default_settings()
            return self.settings

        self.settings = self._validate_with_fallback(raw)
        return self.settings

    def _validate_with_fallback(self, raw: dict[str, Any]) -> AppSettings:
        try:
            return AppSettings.model_validate(raw)
        except ValidationError as exc:
            log.warning("Settings validation failed; repairing field by field")
            self.load_warnings.append(
                "Some settings were invalid and have been reset to defaults."
            )
        merged = default_settings().model_dump()
        for section, model_cls in (
            ("general", AppSettings.model_fields["general"].annotation),
            ("models", AppSettings.model_fields["models"].annotation),
            ("inference", AppSettings.model_fields["inference"].annotation),
            ("chat", AppSettings.model_fields["chat"].annotation),
            ("performance", AppSettings.model_fields["performance"].annotation),
            ("advanced", AppSettings.model_fields["advanced"].annotation),
        ):
            incoming = raw.get(section)
            if not isinstance(incoming, dict):
                continue
            base = merged.get(section, {})
            _merge_validated(base, incoming, model_cls, merged, section, self.load_warnings)
        try:
            return AppSettings.model_validate(merged)
        except ValidationError as exc:
            log.error("Settings repair failed: %s", exc)
            self.load_warnings.append("Settings could not be repaired; defaults restored.")
            return default_settings()

    def save(self, settings: AppSettings | None = None) -> None:
        if settings is not None:
            self.settings = settings
        # Round-trip through pydantic to guarantee only valid data is written.
        payload = AppSettings.model_validate(self.settings.model_dump()).model_dump()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=".settings-", suffix=".tmp", dir=str(self.path.parent)
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2, ensure_ascii=False)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, self.path)
        finally:
            try:
                if os.path.exists(tmp_name):
                    os.unlink(tmp_name)
            except OSError:
                pass
        self.settings = AppSettings.model_validate(payload)

    def reset(self) -> AppSettings:
        self.settings = default_settings()
        self.save()
        return self.settings

    def update(self, mutate: Callable[[AppSettings], None], persist: bool = True) -> AppSettings:
        candidate = self.settings.model_copy(deep=True)
        mutate(candidate)
        validated = AppSettings.model_validate(candidate.model_dump())
        self.settings = validated
        if persist:
            self.save()
        return validated


def _merge_validated(
    base: dict[str, Any],
    incoming: dict[str, Any],
    model_cls: type[BaseModel],
    root: dict[str, Any],
    section: str,
    warnings: list[str],
) -> None:
    """Validate each field of a nested settings section independently."""
    # First try the whole section so cross-field validators still apply.
    try:
        model_cls.model_validate(incoming)
        base.update(incoming)
        return
    except ValidationError:
        pass
    for field_name, field in model_cls.model_fields.items():
        if field_name not in incoming:
            continue
        current = base.get(field_name)
        candidate = dict(incoming)
        try:
            annotation = field.annotation
            if isinstance(annotation, type) and issubclass(annotation, BaseModel):
                if not isinstance(incoming[field_name], dict):
                    raise ValueError("expected object")
                sub = _merge_nested(annotation, incoming[field_name])
                candidate[field_name] = sub
            model_cls.model_validate(candidate)
            base[field_name] = candidate[field_name]
        except ValidationError:
            # Try field in isolation against a minimal section with defaults.
            try:
                probe = model_cls.model_validate({field_name: incoming[field_name]})
                base[field_name] = getattr(probe, field_name).model_dump() if isinstance(
                    getattr(probe, field_name), BaseModel
                ) else getattr(probe, field_name)
            except ValidationError:
                warnings.append(f"Setting '{section}.{field_name}' was invalid and reset.")
                base[field_name] = current
        except (ValueError, TypeError):
            warnings.append(f"Setting '{section}.{field_name}' was invalid and reset.")


def _merge_nested(model_cls: type[BaseModel], incoming: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    defaults = model_cls()
    for name in model_cls.model_fields:
        if name not in incoming:
            out[name] = getattr(defaults, name).model_dump() if isinstance(
                getattr(defaults, name), BaseModel
            ) else getattr(defaults, name)
            continue
        try:
            probe = model_cls.model_validate({name: incoming[name]})
            value = getattr(probe, name)
            out[name] = value.model_dump() if isinstance(value, BaseModel) else value
        except ValidationError:
            value = getattr(defaults, name)
            out[name] = value.model_dump() if isinstance(value, BaseModel) else value
    return out
