"""Model library: recursive discovery, GGUF inspection, dedupe, validation, recommendations."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ..core.errors import ModelFileError
from ..data.repositories import ModelFileRepo, UsageRepo
from ..gguf.reader import (
    GgufInfo,
    TensorInfo,
    TensorLayout,
    VramEstimate,
    detect_quantization,
    estimate_vram,
    format_params,
    human_bytes,
    params_label_from_text,
    parse_gguf,
)

log = logging.getLogger(__name__)

_SKIP_DIR_NAMES = {".git", ".cache", "$RECYCLE.BIN", "System Volume Information", "node_modules"}
_FINGERPRINT_CHUNK = 1024 * 1024
# Version of the cached metadata blob in model_files.metadata_json. Bumping it
# makes the scanner re-inspect old rows so new fields (per-tensor dtype/quant,
# feed-forward, vocab, rope, expert counts) are populated.
_METADATA_CACHE_VERSION = 2


def make_path_key(path: str | Path) -> str:
    return os.path.normcase(os.path.abspath(str(path)))


@dataclass
class ModelEntry:
    path_key: str
    path: str
    dir: str
    name: str
    size: int
    mtime: float
    fingerprint: str = ""
    duplicate_paths: list[str] = field(default_factory=list)
    arch: str = ""
    arch_label: str = ""
    params_label: str = ""
    quant: str = ""
    quant_source: str = ""
    context_length: int | None = None
    embedding_length: int | None = None
    feed_forward_length: int | None = None
    feed_forward_lengths: list[int] = field(default_factory=list)
    block_count: int | None = None
    head_count: int | None = None
    head_count_kv: list[int] = field(default_factory=list)
    key_length: int | None = None
    value_length: int | None = None
    rope_dimension_count: int | None = None
    rope_freq_base: float | None = None
    sliding_window: int | None = None
    vocab_size: int | None = None
    expert_count: int | None = None
    expert_used_count: int | None = None
    expert_shared_count: int | None = None
    file_type: int | None = None
    split_no: int | None = None
    split_count: int | None = None
    tensor_params: int | None = None
    tensor_count: int | None = None
    tensors: list[list[Any]] = field(default_factory=list)
    gguf_version: int | None = None
    has_chat_template: bool = False
    tokenizer_model: str = ""
    tensor_layout: dict[str, Any] = field(default_factory=dict)
    parse_error: str = ""
    missing: bool = False
    last_loaded_at: float | None = None
    load_count: int = 0
    first_seen: float = 0.0
    last_seen: float = 0.0

    @property
    def valid(self) -> bool:
        return not self.missing and not self.parse_error

    @property
    def parsed(self) -> bool:
        return not self.parse_error and bool(self.arch or self.gguf_version)

    @property
    def is_duplicate(self) -> bool:
        return len(self.duplicate_paths) > 0

    @property
    def is_split_continuation(self) -> bool:
        return bool(self.split_no and self.split_no > 0)

    @property
    def is_loadable(self) -> bool:
        return self.valid and not self.is_split_continuation

    @property
    def size_text(self) -> str:
        return human_bytes(self.size)

    @property
    def context_text(self) -> str:
        if self.context_length:
            return f"{self.context_length:,}"
        return "—"

    @property
    def display_name(self) -> str:
        return Path(self.name).stem

    @property
    def shard_text(self) -> str:
        if self.split_count and self.split_count > 1:
            return f"Shard {(self.split_no or 0) + 1} of {self.split_count}"
        return ""

    def to_db_dict(self) -> dict[str, Any]:
        metadata = {
            "cache_version": _METADATA_CACHE_VERSION,
            "gguf_version": self.gguf_version,
            "has_chat_template": self.has_chat_template,
            "tokenizer_model": self.tokenizer_model,
            "tensor_layout": self.tensor_layout,
            "tensor_count": self.tensor_count,
            "feed_forward_length": self.feed_forward_length,
            "feed_forward_lengths": list(self.feed_forward_lengths),
            "rope_dimension_count": self.rope_dimension_count,
            "rope_freq_base": self.rope_freq_base,
            "sliding_window": self.sliding_window,
            "vocab_size": self.vocab_size,
            "expert_count": self.expert_count,
            "expert_used_count": self.expert_used_count,
            "expert_shared_count": self.expert_shared_count,
            "file_type": self.file_type,
            "tensors": [
                ([str(t[0]), list(t[1])] + ([t[2]] if len(t) > 2 and t[2] is not None else []))
                for t in (self.tensors or [])
            ],
        }
        return {
            "path_key": self.path_key,
            "path": self.path,
            "dir": self.dir,
            "name": self.name,
            "size": self.size,
            "mtime": self.mtime,
            "fingerprint": self.fingerprint,
            "dup_count": 1 + len(self.duplicate_paths),
            "arch": self.arch,
            "arch_label": self.arch_label,
            "params_label": self.params_label,
            "quant": self.quant,
            "quant_source": self.quant_source,
            "context_length": self.context_length,
            "embedding_length": self.embedding_length,
            "block_count": self.block_count,
            "head_count": self.head_count,
            "head_count_kv": json.dumps(self.head_count_kv),
            "key_length": self.key_length,
            "value_length": self.value_length,
            "split_no": self.split_no,
            "split_count": self.split_count,
            "tensor_params": self.tensor_params,
            "metadata_json": json.dumps(metadata),
            "parse_error": self.parse_error,
            "first_seen": self.first_seen,
            "last_seen": self.last_seen,
            "missing": 1 if self.missing else 0,
            "ignored": 0,
        }

    def to_gguf_info(self) -> GgufInfo:
        layout = TensorLayout.from_dict(self.tensor_layout) if self.tensor_layout else TensorLayout()
        tensors: list[TensorInfo] = []
        for item in self.tensors:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                name = str(item[0])
                dims = tuple(int(d) for d in item[1] if isinstance(d, (int, float)))
                ggml_type: int | None = None
                if len(item) >= 3 and isinstance(item[2], (int, float)) and not isinstance(item[2], bool):
                    ggml_type = int(item[2])
                tensors.append(TensorInfo(name=name, dims=dims, ggml_type=ggml_type))
        return GgufInfo(
            path=self.path,
            file_size=self.size,
            gguf_version=self.gguf_version or 0,
            architecture=self.arch,
            arch_label=self.arch_label,
            name=self.display_name if not self.name else self.name,
            size_label=self.params_label,
            file_type=self.file_type,
            quant_label=self.quant,
            quant_source=self.quant_source,
            context_length=self.context_length,
            embedding_length=self.embedding_length,
            feed_forward_length=self.feed_forward_length,
            feed_forward_lengths=list(self.feed_forward_lengths),
            block_count=self.block_count,
            head_count=self.head_count,
            head_count_kv=list(self.head_count_kv),
            key_length=self.key_length,
            value_length=self.value_length,
            rope_dimension_count=self.rope_dimension_count,
            rope_freq_base=self.rope_freq_base,
            sliding_window=self.sliding_window,
            vocab_size=self.vocab_size,
            expert_count=self.expert_count,
            expert_used_count=self.expert_used_count,
            expert_shared_count=self.expert_shared_count,
            tokenizer_model=self.tokenizer_model,
            has_chat_template=self.has_chat_template,
            tensor_params=self.tensor_params,
            tensor_count=self.tensor_count,
            tensors=tensors,
            parsed_ok=self.parsed,
            error=self.parse_error,
            tensor_layout=layout,
        )


@dataclass
class LibrarySnapshot:
    models: list[ModelEntry] = field(default_factory=list)
    missing: list[ModelEntry] = field(default_factory=list)
    missing_dirs: list[str] = field(default_factory=list)
    inaccessible: list[str] = field(default_factory=list)
    scanned_dirs: list[str] = field(default_factory=list)
    scanned_at: float = 0.0
    duration_s: float = 0.0
    parsed_count: int = 0
    cached_count: int = 0
    duplicate_groups: int = 0

    @property
    def total_size(self) -> int:
        return sum(m.size for m in self.models if not m.is_duplicate)

    @property
    def loadable_count(self) -> int:
        return sum(1 for m in self.models if m.is_loadable)

    def find(self, path_key: str) -> ModelEntry | None:
        for entry in self.models:
            if entry.path_key == path_key:
                return entry
        for entry in self.missing:
            if entry.path_key == path_key:
                return entry
        return None


@dataclass
class ValidationResult:
    ok: bool
    loadable: bool
    message: str
    info: GgufInfo | None = None


@dataclass
class Recommendation:
    context_size: int
    gpu_layers: int
    estimated_vram: VramEstimate
    fits_vram: bool | None
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def quick_fingerprint(path: str | os.PathLike[str], size: int | None = None) -> str:
    """Stable fingerprint from file size plus first and last MiB.

    Two files with the same fingerprint are almost certainly identical copies;
    this is used only to flag duplicates, never for integrity verification
    (downloads use SHA-256 against Hugging Face's LFS metadata).
    """
    digest = hashlib.blake2b(digest_size=16)
    with open(path, "rb") as handle:
        if size is None:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
        digest.update(str(size).encode("ascii"))
        handle.seek(0)
        digest.update(handle.read(_FINGERPRINT_CHUNK))
        if size > _FINGERPRINT_CHUNK:
            handle.seek(max(0, size - _FINGERPRINT_CHUNK))
            digest.update(handle.read(_FINGERPRINT_CHUNK))
    return digest.hexdigest()


class ModelLibraryService:
    def __init__(self, repo: ModelFileRepo, usage: UsageRepo) -> None:
        self.repo = repo
        self.usage = usage

    # ---- scanning -----------------------------------------------------------------

    def scan(
        self,
        directories: list[str],
        progress: Callable[[str], None] | None = None,
    ) -> LibrarySnapshot:
        started = time.time()
        snapshot = LibrarySnapshot(scanned_at=started)
        existing_rows = {row["path_key"]: row for row in self.repo.all_rows()}
        usage = self.usage.all()

        directories = [d for d in (str(Path(p).expanduser()) for p in directories) if d.strip()]
        discovered: list[tuple[str, str]] = []  # (path, dir)
        seen_keys: set[str] = set()
        self._scan_errors: list[str] = []

        for directory in directories:
            base = Path(directory)
            if not base.exists():
                snapshot.missing_dirs.append(directory)
                continue
            if not base.is_dir():
                snapshot.inaccessible.append(f"{directory} (not a folder)")
                continue
            snapshot.scanned_dirs.append(directory)
            for file_path, error in _walk_gguf(base):
                if error:
                    snapshot.inaccessible.append(error)
                    continue
                key = make_path_key(file_path)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                discovered.append((file_path, directory))
                if progress and len(discovered) % 25 == 0:
                    progress(f"Found {len(discovered)} model files…")

        for index, (file_path, directory) in enumerate(sorted(discovered, key=lambda item: item[0].lower())):
            key = make_path_key(file_path)
            try:
                stat = os.stat(file_path)
            except OSError as exc:
                snapshot.inaccessible.append(f"{file_path} ({exc.strerror or exc})")
                continue
            name = os.path.basename(file_path)
            cached = existing_rows.get(key)
            entry: ModelEntry | None = None
            if (
                cached is not None
                and int(cached.get("size", -1)) == stat.st_size
                and abs(float(cached.get("mtime", 0)) - stat.st_mtime) < 1.0
                and cached.get("fingerprint")
                and _row_cache_current(cached)
            ):
                entry = _entry_from_row(cached)
                entry.first_seen = float(cached.get("first_seen") or started)
                snapshot.cached_count += 1
            if entry is None:
                entry = self._inspect_new(key, file_path, directory, stat, cached)
                snapshot.parsed_count += 1
                if progress and snapshot.parsed_count % 3 == 0:
                    progress(f"Inspected {name}")
            entry.last_seen = started
            entry.dir = directory
            snapshot.models.append(entry)

        snapshot.models.sort(key=lambda e: e.name.lower())

        # Duplicates by fingerprint across present files.
        groups: dict[str, list[ModelEntry]] = {}
        for entry in snapshot.models:
            if entry.fingerprint:
                groups.setdefault(entry.fingerprint, []).append(entry)
        for entries in groups.values():
            if len(entries) > 1:
                snapshot.duplicate_groups += 1
                for entry in entries:
                    entry.duplicate_paths = [e.path for e in entries if e.path_key != entry.path_key]

        # Attach usage metadata.
        for entry in snapshot.models:
            used = usage.get(entry.path_key)
            if used:
                entry.last_loaded_at = used.get("last_loaded_at")
                entry.load_count = int(used.get("load_count") or 0)

        # Persist present entries and flag rows that disappeared as missing.
        for entry in snapshot.models:
            self.repo.upsert(entry.to_db_dict())
        self.repo.set_missing(seen_keys)

        # Missing entries: previously indexed files that are no longer present.
        for row in self.repo.all_rows():
            key = row["path_key"]
            if key in seen_keys or row.get("ignored"):
                continue
            missing_entry = _entry_from_row(row)
            missing_entry.missing = True
            used = usage.get(key)
            if used:
                missing_entry.last_loaded_at = used.get("last_loaded_at")
                missing_entry.load_count = int(used.get("load_count") or 0)
            snapshot.missing.append(missing_entry)
        snapshot.missing.sort(key=lambda e: e.name.lower())

        snapshot.duration_s = time.time() - started
        log.info(
            "Library scan: %d models (%d parsed, %d cached), %d missing, %d duplicate groups, %.2fs",
            len(snapshot.models), snapshot.parsed_count, snapshot.cached_count,
            len(snapshot.missing), snapshot.duplicate_groups, snapshot.duration_s,
        )
        return snapshot

    def _inspect_new(
        self,
        key: str,
        file_path: str,
        directory: str,
        stat: os.stat_result,
        cached: dict[str, Any] | None,
    ) -> ModelEntry:
        name = os.path.basename(file_path)
        entry = ModelEntry(
            path_key=key,
            path=os.path.abspath(file_path),
            dir=directory,
            name=name,
            size=int(stat.st_size),
            mtime=float(stat.st_mtime),
            first_seen=float((cached or {}).get("first_seen") or time.time()),
        )
        try:
            entry.fingerprint = quick_fingerprint(file_path, stat.st_size)
        except OSError as exc:
            entry.fingerprint = ""
            entry.parse_error = f"Could not read file: {exc.strerror or exc}"
        if not entry.parse_error:
            try:
                info = parse_gguf(file_path)
                entry = _apply_info(entry, info)
            except ModelFileError as exc:
                entry.parse_error = str(exc)
                _apply_filename_hints(entry)
        return entry

    # ---- validation ---------------------------------------------------------------

    def validate(self, path: str) -> ValidationResult:
        target = Path(path)
        if not target.exists():
            return ValidationResult(False, False, f"File not found: {target}")
        if not target.is_file():
            return ValidationResult(False, False, "The path is not a file.")
        try:
            info = parse_gguf(path)
        except ModelFileError as exc:
            return ValidationResult(False, False, str(exc))
        size = target.stat().st_size
        if info.file_size != size:
            return ValidationResult(False, False, "File size changed while it was being read.", info)
        if info.is_split_continuation:
            return ValidationResult(
                True,
                False,
                f"This file is shard {(info.split_no or 0) + 1} of {info.split_count}. "
                "Load the first shard — llama.cpp picks up the remaining shards automatically.",
                info,
            )
        summary = _summary_from_info(info)
        if info.split_count and info.split_count > 1:
            shard_dir = target.parent
            missing = []
            # llama.cpp names shards ``<prefix>00001-of-00003.gguf`` while ``split.no`` is 0-based.
            match = re.match(r"^(.*?)(\d{5})-of-(\d{5})(\.gguf)$", target.name, re.IGNORECASE)
            if match:
                prefix, _shard, _count, suffix = match.groups()
                for index in range(info.split_count):
                    candidate = shard_dir / f"{prefix}{index + 1:05d}-of-{info.split_count:05d}{suffix}"
                    if not candidate.exists():
                        missing.append(candidate.name)
            if missing:
                return ValidationResult(
                    False,
                    False,
                    f"This is a {info.split_count}-part split model but these shards are missing: "
                    + ", ".join(missing[:4]),
                    info,
                )
        return ValidationResult(True, True, f"Valid GGUF file. {summary}", info)

    # ---- runtime recommendation ----------------------------------------------------

    def recommend(
        self,
        entry: ModelEntry,
        *,
        default_context: int = 8192,
        default_gpu_layers: int = 99,
        free_vram: int | None = None,
        vram_total: int | None = None,
    ) -> Recommendation:
        info = entry.to_gguf_info()
        model_ctx = entry.context_length or default_context
        context = max(512, min(int(default_context), int(model_ctx)))
        if context < default_context and entry.context_length:
            context = max(512, min(entry.context_length, default_context))
        gpu_layers = default_gpu_layers
        est = estimate_vram(info, entry.size, gpu_layers, context)
        warnings: list[str] = []
        notes: list[str] = []
        fits: bool | None = None

        blocks = entry.block_count or 0
        if entry.size and free_vram is not None:
            budget = int(free_vram * 0.92)
            fits = est.total_bytes <= free_vram
            if est.total_bytes > free_vram:
                recommended_layers = 0 if blocks <= 0 else _largest_fitting_layers(
                    info, entry.size, blocks, context, free_vram * 0.92
                )
                if recommended_layers >= blocks:
                    recommended_layers = max(0, blocks - 1)
                suggested = estimate_vram(info, entry.size, recommended_layers, context)
                warnings.append(
                    f"Estimated VRAM for this load ({human_bytes(est.total_bytes)}) exceeds available VRAM "
                    f"({human_bytes(free_vram)} free of {human_bytes(vram_total)}). "
                    f"About {recommended_layers} of {blocks or '?'} layers would fit at {context:,} context, "
                    f"or lower the context size."
                )
                notes.append(
                    f"Estimate assumes the configured {gpu_layers} GPU layers. llama.cpp may auto-adjust "
                    f"offloading; roughly {recommended_layers} layers fit in {human_bytes(vram_total)}."
                )
                del suggested
            elif blocks and gpu_layers >= blocks and est.total_bytes <= budget:
                notes.append("All layers should fit in VRAM at the current context size (estimate).")
        elif free_vram is None:
            notes.append("GPU memory could not be read, so VRAM fit could not be checked.")
        if blocks == 0:
            notes.append("Layer count is not present in the GGUF metadata; VRAM estimate assumes all layers on GPU.")
        if entry.quant_source == "filename":
            notes.append("Quantization label was detected from the filename.")
        return Recommendation(
            context_size=context,
            gpu_layers=gpu_layers,
            estimated_vram=est,
            fits_vram=fits,
            warnings=warnings,
            notes=notes,
        )

    def mark_loaded(self, entry_path_key: str, path: str, display_name: str) -> None:
        self.usage.touch(entry_path_key, path, display_name)

    def ignore_missing(self, path_key: str) -> None:
        self.repo.delete(path_key)


def _largest_fitting_layers(
    info: GgufInfo, size: int, blocks: int, context: int, budget: float
) -> int:
    lo, hi, best = 0, blocks, 0
    while lo <= hi:
        mid = (lo + hi) // 2
        est = estimate_vram(info, size, mid, context)
        if est.total_bytes <= budget:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def _apply_info(entry: ModelEntry, info: GgufInfo) -> ModelEntry:
    entry.arch = info.architecture
    entry.arch_label = info.arch_label
    entry.params_label = info.params_label
    entry.quant = info.quant_label
    entry.quant_source = info.quant_source
    entry.context_length = info.context_length
    entry.embedding_length = info.embedding_length
    entry.feed_forward_length = info.feed_forward_length
    entry.feed_forward_lengths = list(info.feed_forward_lengths)
    entry.block_count = info.block_count
    entry.head_count = info.head_count
    entry.head_count_kv = list(info.head_count_kv)
    entry.key_length = info.key_length
    entry.value_length = info.value_length
    entry.rope_dimension_count = info.rope_dimension_count
    entry.rope_freq_base = info.rope_freq_base
    entry.sliding_window = info.sliding_window
    entry.vocab_size = info.vocab_size
    entry.expert_count = info.expert_count
    entry.expert_used_count = info.expert_used_count
    entry.expert_shared_count = info.expert_shared_count
    entry.file_type = info.file_type
    entry.split_no = info.split_no
    entry.split_count = info.split_count
    entry.tensor_params = info.tensor_params
    entry.tensor_count = info.tensor_count
    entry.tensors = [
        [t.name, list(t.dims)] + ([t.ggml_type] if t.ggml_type is not None else [])
        for t in info.tensors
    ]
    entry.gguf_version = info.gguf_version
    entry.has_chat_template = info.has_chat_template
    entry.tokenizer_model = info.tokenizer_model
    if info.tensor_layout and info.tensor_layout.has_evidence:
        entry.tensor_layout = info.tensor_layout.to_dict()
    entry.parse_error = ""
    return entry


def _apply_filename_hints(entry: ModelEntry) -> None:
    quant, source = detect_quantization(entry.name, None)
    if quant:
        entry.quant = quant
        entry.quant_source = source
    entry.params_label = entry.params_label or params_label_from_text(entry.name)


def _row_cache_current(row: dict[str, Any]) -> bool:
    try:
        meta = json.loads(row.get("metadata_json") or "{}")
    except ValueError:
        return False
    return isinstance(meta, dict) and meta.get("cache_version") == _METADATA_CACHE_VERSION


def _entry_from_row(row: dict[str, Any]) -> ModelEntry:
    try:
        kv = json.loads(row.get("head_count_kv") or "[]")
        if not isinstance(kv, list):
            kv = []
    except ValueError:
        kv = []
    try:
        meta = json.loads(row.get("metadata_json") or "{}")
        if not isinstance(meta, dict):
            meta = {}
    except ValueError:
        meta = {}
    ffn_lengths = meta.get("feed_forward_lengths")
    if not isinstance(ffn_lengths, list):
        ffn_lengths = []
    tensors_raw = meta.get("tensors") if isinstance(meta.get("tensors"), list) else []
    tensors: list[list[Any]] = []
    for item in tensors_raw:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            dims = item[1] if isinstance(item[1], (list, tuple)) else []
            ggml_type = item[2] if len(item) > 2 and isinstance(item[2], (int, float)) and not isinstance(item[2], bool) else None
            tensors.append(
                [str(item[0]), list(dims)] + ([int(ggml_type)] if ggml_type is not None else [])
            )
    return ModelEntry(
        path_key=row["path_key"],
        path=row["path"],
        dir=row.get("dir") or "",
        name=row.get("name") or os.path.basename(row["path"]),
        size=int(row.get("size") or 0),
        mtime=float(row.get("mtime") or 0.0),
        fingerprint=row.get("fingerprint") or "",
        arch=row.get("arch") or "",
        arch_label=row.get("arch_label") or "",
        params_label=row.get("params_label") or "",
        quant=row.get("quant") or "",
        quant_source=row.get("quant_source") or "",
        context_length=row.get("context_length"),
        embedding_length=row.get("embedding_length"),
        feed_forward_length=meta.get("feed_forward_length"),
        feed_forward_lengths=[int(x) for x in ffn_lengths if isinstance(x, (int, float))],
        block_count=row.get("block_count"),
        head_count=row.get("head_count"),
        head_count_kv=[int(x) for x in kv if isinstance(x, (int, float))],
        key_length=row.get("key_length"),
        value_length=row.get("value_length"),
        rope_dimension_count=meta.get("rope_dimension_count"),
        rope_freq_base=meta.get("rope_freq_base"),
        sliding_window=meta.get("sliding_window"),
        vocab_size=meta.get("vocab_size"),
        expert_count=meta.get("expert_count"),
        expert_used_count=meta.get("expert_used_count"),
        expert_shared_count=meta.get("expert_shared_count"),
        file_type=meta.get("file_type"),
        split_no=row.get("split_no"),
        split_count=row.get("split_count"),
        tensor_params=row.get("tensor_params"),
        tensor_count=meta.get("tensor_count"),
        tensors=tensors,
        gguf_version=meta.get("gguf_version"),
        has_chat_template=bool(meta.get("has_chat_template")),
        tokenizer_model=str(meta.get("tokenizer_model") or ""),
        tensor_layout=meta.get("tensor_layout") if isinstance(meta.get("tensor_layout"), dict) else {},
        parse_error=row.get("parse_error") or "",
        missing=bool(row.get("missing")),
        first_seen=float(row.get("first_seen") or 0.0),
        last_seen=float(row.get("last_seen") or 0.0),
    )


def _walk_gguf(base: Path) -> list[tuple[str, str]]:
    """Iterative recursive walk that never follows directory symlinks."""
    found: list[tuple[str, str]] = []
    stack: list[Path] = [base]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as it:
                entries = list(it)
        except (PermissionError, OSError) as exc:
            found.append(("", f"{current} ({getattr(exc, 'strerror', None) or exc})"))
            continue
        for item in entries:
            try:
                if item.is_dir(follow_symlinks=False):
                    if item.name not in _SKIP_DIR_NAMES and not item.name.startswith("."):
                        stack.append(Path(item.path))
                elif item.is_file(follow_symlinks=False) and item.name.lower().endswith(".gguf"):
                    found.append((item.path, ""))
            except OSError:
                continue
    return found


def _summary_from_info(info: GgufInfo) -> str:
    parts: list[str] = []
    if info.arch_label:
        parts.append(info.arch_label)
    if info.params_label:
        parts.append(info.params_label + " params")
    if info.quant_label:
        parts.append(info.quant_label)
    if info.context_length:
        parts.append(f"{info.context_length:,} ctx")
    if info.tensor_count:
        parts.append(f"{info.tensor_count} tensors")
    return (" · ".join(parts) + ".") if parts else "No descriptive metadata."
