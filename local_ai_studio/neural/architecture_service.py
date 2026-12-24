"""Asynchronous-friendly architecture loading with per-model caching.

Neural Studio must be able to inspect any model in the library, independent of
whether llama-server currently has a model loaded. This service turns a
:class:`~services.models.ModelEntry` into an
:class:`~neural.types.ArchitectureMetadata` by parsing the selected GGUF file
directly (real metadata + tensor descriptors including dtype/quantization).

Results are cached by model fingerprint (path key + size + mtime + fingerprint),
so repeated tab visits and selection changes never re-parse the same file. A
changed file produces a different cache key automatically.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass
from typing import Any

from ..core.errors import ModelFileError
from ..gguf.reader import GgufInfo, parse_gguf
from .architecture import ArchitectureBuilder
from .types import ArchitectureMetadata

log = logging.getLogger(__name__)


@dataclass
class ArchitectureLoadResult:
    """Result of loading one model's architecture, with timing/source metadata."""

    key: tuple[Any, ...]
    architecture: ArchitectureMetadata
    gguf_info: GgufInfo | None = None
    source: str = "gguf"  # "cache" | "gguf" | "library entry"
    elapsed_ms: float = 0.0
    loaded_at: float = 0.0
    cache_hit: bool = False
    error: str = ""


class ArchitectureService:
    """Thread-safe cache/factory for GGUF-derived architecture snapshots."""

    def __init__(self, max_entries: int = 12) -> None:
        self._max_entries = max(8, int(max_entries))
        self._lock = threading.RLock()
        self._cache: dict[tuple[Any, ...], ArchitectureLoadResult] = {}
        self.parse_count = 0
        self.cache_hits = 0

    @staticmethod
    def cache_key(entry: Any) -> tuple[Any, ...]:
        """Stable identity for a model entry; changes when the file changes."""
        return (
            str(getattr(entry, "path_key", "") or getattr(entry, "path", "")),
            int(getattr(entry, "size", 0) or 0),
            round(float(getattr(entry, "mtime", 0.0) or 0.0), 3),
            str(getattr(entry, "fingerprint", "") or ""),
        )

    def get_cached(self, entry: Any) -> ArchitectureLoadResult | None:
        key = self.cache_key(entry)
        with self._lock:
            result = self._cache.get(key)
        if result is None:
            return None
        return ArchitectureLoadResult(
            key=result.key,
            architecture=result.architecture,
            gguf_info=result.gguf_info,
            source="cache",
            elapsed_ms=result.elapsed_ms,
            loaded_at=result.loaded_at,
            cache_hit=True,
            error=result.error,
        )

    def invalidate(self, entry: Any | None = None) -> None:
        with self._lock:
            if entry is None:
                self._cache.clear()
            else:
                self._cache.pop(self.cache_key(entry), None)

    def load(self, entry: Any, *, force: bool = False) -> ArchitectureLoadResult:
        """Load (or return cached) architecture for ``entry``.

        Safe to call from a worker thread. Raises :class:`ModelFileError` when
        the GGUF cannot be parsed and the entry has no cached metadata.
        """
        key = self.cache_key(entry)
        if not force:
            cached = self.get_cached(entry)
            if cached is not None:
                with self._lock:
                    self.cache_hits += 1
                return cached

        started = time.perf_counter()
        source = "gguf"
        fallback_error = ""
        info: GgufInfo | None = None
        path = str(getattr(entry, "path", "") or "")
        try:
            if not path or not os.path.isfile(path):
                raise ModelFileError(f"Model file not found: {path or '(no path)'}")
            info = parse_gguf(path)
            parse_ms = (time.perf_counter() - started) * 1000.0
            with self._lock:
                self.parse_count += 1
        except ModelFileError as exc:
            # Fall back to the scanner's cached tensor/metadata evidence (e.g. a
            # file on a disconnected drive) while surfacing the parse problem.
            if getattr(entry, "tensors", None) or getattr(entry, "arch", "") or getattr(entry, "tensor_layout", None):
                fallback_error = str(exc)
                info = entry.to_gguf_info()
                source = "library entry"
                parse_ms = (time.perf_counter() - started) * 1000.0
            else:
                raise

        architecture = ArchitectureBuilder(info).build()
        # Prefer the library entry's display name (includes quantization suffix).
        display_name = str(getattr(entry, "display_name", "") or getattr(entry, "name", "") or "")
        if display_name:
            architecture.model_name = display_name
        if fallback_error:
            note = f"GGUF re-parse failed ({fallback_error}); using cached library metadata."
            architecture.note = f"{architecture.note} {note}".strip()

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        result = ArchitectureLoadResult(
            key=key,
            architecture=architecture,
            gguf_info=info,
            source=source,
            elapsed_ms=round(elapsed_ms, 3),
            loaded_at=time.time(),
            cache_hit=False,
            error=fallback_error,
        )
        if source == "gguf":
            log.debug(
                "Architecture loaded for %s in %.1f ms (parse %.1f ms): %d components",
                display_name, elapsed_ms, parse_ms, len(architecture.components),
            )
        with self._lock:
            self._cache[key] = result
            while len(self._cache) > self._max_entries:
                oldest_key = next(iter(self._cache))
                self._cache.pop(oldest_key, None)
        return result


def load_architecture_sync(entry: Any, *, force: bool = False) -> ArchitectureLoadResult:
    """Convenience helper for tests/scripts using a throwaway service instance."""
    return ArchitectureService(max_entries=2).load(entry, force=force)
