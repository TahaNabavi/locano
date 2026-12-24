"""Capability detection for backends.

Probes a live backend (``/props``, ``/tokenize``, logprobs/n_probs, attention /
activation endpoints) and reports what is *actually* available. All probes are
opt-in, short-timeout, and never block inference. Standard llama.cpp HTTP does not
expose attention matrices or hidden activations, so those stay ``unsupported`` with
an honest reason.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Literal

from ..inference.client import InferenceClient

log = __import__("logging").getLogger(__name__)

CapabilityStatus = Literal["available", "unavailable", "partial", "unsupported"]


@dataclass
class CapabilityDetail:
    """Detailed information about a single capability."""

    status: CapabilityStatus = "unavailable"
    source: str = "none"  # "gguf" | "server_props" | "server_tokenize" | "system_monitor" | "none"
    explanation: str = ""
    limitations: str = ""
    is_static: bool = False  # True if static metadata, False if runtime data

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "source": self.source,
            "explanation": self.explanation,
            "limitations": self.limitations,
            "is_static": self.is_static,
        }

    @property
    def available(self) -> bool:
        return self.status == "available"

    @property
    def boolean(self) -> bool:
        """Backward-compatible boolean for UI consumers."""
        return self.status == "available"


@dataclass
class CapabilityReport:
    """Result of probing a backend's capabilities."""

    backend_id: str = "llama_cpp"
    version: str | None = None
    flags: Any = None  # CapabilityFlags
    details: dict[str, CapabilityDetail] = field(default_factory=dict)
    probed_at: float = field(default_factory=lambda: time.time())
    errors: dict[str, str] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.flags is not None

    def to_dict(self) -> dict[str, Any]:
        flags = self.flags
        return {
            "backend_id": self.backend_id,
            "version": self.version,
            "probed_at": self.probed_at,
            "flags": {
                "architecture_metadata": flags.architecture_metadata if flags else False,
                "tensor_layout": flags.tensor_layout if flags else False,
                "stream_events": flags.stream_events if flags else False,
                "request_started": flags.request_started if flags else False,
                "request_finished": flags.request_finished if flags else False,
                "token_ids": flags.token_ids if flags else False,
                "prompt_token_count": flags.prompt_token_count if flags else False,
                "logprobs": flags.logprobs if flags else False,
                "top_logprobs": flags.top_logprobs if flags else False,
                "attention_matrices": flags.attention_matrices if flags else False,
                "hidden_states": flags.hidden_states if flags else False,
                "layer_outputs": flags.layer_outputs if flags else False,
                "moe_routing": flags.moe_routing if flags else False,
                "expert_utilization": flags.expert_utilization if flags else False,
                "cpu_ram": flags.cpu_ram if flags else False,
                "gpu_vram": flags.gpu_vram if flags else False,
            },
            "details": {k: v.to_dict() for k, v in self.details.items()},
            "errors": dict(self.errors),
            "notes": list(self.notes),
        }


class CapabilityProbe:
    """Probes a running llama.cpp server and fills a :class:`CapabilityReport`.

    Use ``NeuralStudioCapabilities`` (below) as the higher-level entry point that
    also merges GGUF metadata into the report.
    """

    def __init__(self, base_url: str, backend_id: str = "llama_cpp") -> None:
        self.base_url = base_url.rstrip("/")
        self.backend_id = backend_id

    def probe(self, timeout: float = 8.0) -> CapabilityReport:
        """Run every cheap, non-invasive probe and return the report."""
        from .types import CapabilityFlags

        report = CapabilityReport(backend_id=self.backend_id)
        flags = CapabilityFlags(backend_id=self.backend_id)
        details: dict[str, CapabilityDetail] = {}

        # /props gives architecture metadata + version.
        props, err = self._get("/props", timeout)
        if props is not None and isinstance(props, dict):
            flags.architecture_metadata = True
            details["architecture_metadata"] = CapabilityDetail(
                status="available",
                source="server_props",
                explanation="llama.cpp /props endpoint is reachable and reports backend version.",
                limitations="Architecture details (block count, heads, etc.) come from GGUF metadata on disk, not /props.",
                is_static=True,
            )
            report.version = str(props.get("version") or "")
            if isinstance(props.get("llama_context"), dict):
                flags.prompt_token_count = True
                details["prompt_token_count"] = CapabilityDetail(
                    status="available",
                    source="server_props",
                    explanation="/props reports llama_context, so prompt token counting is supported.",
                    limitations="Token counts are estimates until actual tokenization is performed.",
                    is_static=False,
                )
            report.notes.append("/props reachable; architecture metadata available from GGUF on disk")
        else:
            details["architecture_metadata"] = CapabilityDetail(
                status="unavailable",
                source="none",
                explanation="llama.cpp /props endpoint is not reachable.",
                limitations="Cannot determine backend version or architecture from the server.",
                is_static=False,
            )
            report.errors["props"] = err or "unreachable"

        # /tokenize gives prompt token count + token IDs.
        tok_ok, tok_err = self._probe_tokenize(timeout)
        if tok_ok:
            flags.token_ids = True
            flags.prompt_token_count = True
            details["token_ids"] = CapabilityDetail(
                status="available",
                source="server_tokenize",
                explanation="/tokenize endpoint returns token IDs for input text.",
                limitations="Only works when the server is running and a model is loaded.",
                is_static=False,
            )
            details["prompt_token_count"] = CapabilityDetail(
                status="available",
                source="server_tokenize",
                explanation="/tokenize endpoint returns the number of tokens for input text.",
                limitations="Only works when the server is running and a model is loaded.",
                is_static=False,
            )
        else:
            details["token_ids"] = CapabilityDetail(
                status="unavailable",
                source="none",
                explanation="/tokenize endpoint is not reachable or returned an error.",
                limitations="Token IDs and prompt token counts cannot be obtained.",
                is_static=False,
            )
            if tok_err:
                report.errors["tokenize"] = tok_err

        # Logprobs probe: opt-in only (runs a real inference request).
        flags.logprobs = False
        flags.top_logprobs = False
        details["logprobs"] = CapabilityDetail(
            status="unsupported",
            source="none",
            explanation="Logprob inspection requires an explicit logprobs-enabled generation request.",
            limitations="Not probed by default; use probe_logprobs() to check. llama.cpp must be built with logprob support.",
            is_static=False,
        )
        details["top_logprobs"] = CapabilityDetail(
            status="unsupported",
            source="none",
            explanation="Top-k logprobs require an explicit logprobs-enabled generation request.",
            limitations="Not probed by default; use probe_logprobs() to check.",
            is_static=False,
        )

        # llama.cpp standard HTTP exposes no attention matrices or hidden activations.
        flags.attention_matrices = False
        flags.hidden_states = False
        flags.layer_outputs = False
        flags.moe_routing = False
        flags.expert_utilization = False
        details["attention_matrices"] = CapabilityDetail(
            status="unsupported",
            source="none",
            explanation="llama.cpp's standard HTTP API does not expose attention matrices.",
            limitations="Requires a custom llama.cpp build with attention logging or a different backend.",
            is_static=False,
        )
        details["hidden_states"] = CapabilityDetail(
            status="unsupported",
            source="none",
            explanation="llama.cpp's standard HTTP API does not expose hidden states.",
            limitations="Requires a custom llama.cpp build with activation export or a different backend.",
            is_static=False,
        )
        details["layer_outputs"] = CapabilityDetail(
            status="unsupported",
            source="none",
            explanation="llama.cpp's standard HTTP API does not expose layer outputs.",
            limitations="Requires a custom llama.cpp build with instrumentation hooks.",
            is_static=False,
        )
        details["moe_routing"] = CapabilityDetail(
            status="unsupported",
            source="none",
            explanation="llama.cpp's standard HTTP API does not expose live MoE expert routing.",
            limitations="Static MoE architecture (expert count) may be available from GGUF metadata, but live routing is not.",
            is_static=False,
        )
        details["expert_utilization"] = CapabilityDetail(
            status="unsupported",
            source="none",
            explanation="llama.cpp's standard HTTP API does not expose expert utilization statistics.",
            limitations="Requires a custom llama.cpp build with MoE routing telemetry.",
            is_static=False,
        )
        report.notes.append(
            "Attention matrices, hidden states, layer outputs and MoE routing are not "
            "exposed by llama.cpp's standard HTTP API."
        )

        # CPU/RAM/GPU telemetry comes from the host SystemMonitor, not the backend.
        flags.cpu_ram = True
        details["cpu_ram"] = CapabilityDetail(
            status="available",
            source="system_monitor",
            explanation="CPU and RAM usage are sampled from the host operating system.",
            limitations="Values are host-level telemetry, not per-model inference metrics.",
            is_static=False,
        )
        details["gpu_vram"] = CapabilityDetail(
            status="unavailable",
            source="none",
            explanation="GPU/VRAM metrics depend on the SystemMonitor detecting an NVIDIA GPU.",
            limitations="Only available when GPU monitoring is enabled and an NVIDIA GPU is present.",
            is_static=False,
        )

        report.flags = flags
        report.details = details
        return report

    def _probe_tokenize(self, timeout: float = 8.0) -> tuple[bool, str | None]:
        """Call /tokenize once; returns (ok, error)."""
        client = InferenceClient(self.base_url)
        try:
            n = __import__("asyncio").run(client.tokenize("capability probe"))
            return n is not None, None
        except Exception as exc:  # noqa: BLE001
            return False, f"{type(exc).__name__}: {exc}"

    def probe_logprobs(self, timeout: float = 8.0) -> tuple[bool, str | None]:
        """Attempt one minimal generation with logprobs enabled; returns (ok, error).

        This is intentionally separate from ``probe`` because it runs a real
        inference request and should only be invoked when the user requests
        probability inspection.
        """
        client = InferenceClient(self.base_url)
        try:
            events = [
                e
                for e in __import__("asyncio").run(
                    client.stream_generation(
                        mode="completion",
                        model="local-model",
                        params=__import__("local_ai_studio.data.types", fromlist=["GenerationParams"]).GenerationParams(max_tokens=1, seed=-1),
                        prompt="hi",
                        logprobs=True,
                        top_logprobs=1,
                    )
                )
            ]
            types = {e.type for e in events}
            if "logprobs" in types:
                return True, None
            if "error" in types:
                err = next((e.text for e in events if e.type == "error"), "server error")
                return False, err
            return False, "server did not return logprobs"
        except Exception as exc:  # noqa: BLE001
            return False, f"{type(exc).__name__}: {exc}"

    # ---- internal -----------------------------------------------------------

    def _get(self, path: str, timeout: float) -> tuple[Any, str | None]:
        client = InferenceClient(self.base_url)
        try:
            status, body = __import__("asyncio").run(client.get_json(path, timeout=timeout))
        except Exception as exc:  # noqa: BLE001
            return None, f"{type(exc).__name__}: {exc}"
        if status != 200:
            return None, f"HTTP {status}"
        return body, None


class NeuralStudioCapabilities:
    """High-level capability detection that merges GGUF metadata (from disk) with
    live backend probes.

    Used by the Neural Studio page to decide what panels to show and what data
    sources are trustworthy.
    """

    def __init__(self, gguf_info: Any | None = None, base_url: str | None = None) -> None:
        from .types import CapabilityFlags

        self.gguf_info = gguf_info
        self.base_url = base_url.rstrip("/") if base_url else None
        self.flags = CapabilityFlags(backend_id="llama_cpp")
        self.details: dict[str, CapabilityDetail] = {}
        self.errors: dict[str, str] = {}
        self.notes: list[str] = []
        self._merged = False

    def merge_gguf(self) -> None:
        """Derive structural capabilities from the GGUF file on disk (no server needed).

        Only sets flags that are backed by real GGUF metadata. Does not set
        ``moe_routing`` from static expert counts, since live routing is a
        runtime capability.
        """
        from .types import CapabilityFlags

        info = self.gguf_info
        if info is None:
            return
        self.flags.architecture_metadata = True
        self.details["architecture_metadata"] = CapabilityDetail(
            status="available",
            source="gguf",
            explanation="Model architecture read from GGUF metadata on disk.",
            limitations="Limited to what the GGUF file records; optional fields may be absent.",
            is_static=True,
        )
        if getattr(info, "tensor_layout", None) and info.tensor_layout.has_evidence:
            self.flags.tensor_layout = True
            self.details["tensor_layout"] = CapabilityDetail(
                status="available",
                source="gguf",
                explanation="Tensor names, dimensions, and roles extracted from GGUF tensor descriptors.",
                limitations="Only the first MAX_COLLECTED_TENSORS tensor descriptors are kept.",
                is_static=True,
            )
        else:
            self.details["tensor_layout"] = CapabilityDetail(
                status="unavailable",
                source="none",
                explanation="No tensor descriptors were collected from the GGUF file.",
                limitations="File may be too large or tensor collection may have been disabled.",
                is_static=True,
            )
        if info.expert_count and info.expert_count > 1:
            self.details["moe_architecture"] = CapabilityDetail(
                status="available",
                source="gguf",
                explanation=f"GGUF reports {info.expert_count} experts, {info.expert_used_count or '?'} active per token.",
                limitations="This is static architecture information, not live routing data.",
                is_static=True,
            )
        else:
            self.details["moe_architecture"] = CapabilityDetail(
                status="unavailable",
                source="none",
                explanation="No MoE structure detected in GGUF metadata (dense model).",
                limitations="Not applicable to dense architectures.",
                is_static=True,
            )
        # moe_routing and expert_utilization are NOT set from GGUF - they are runtime capabilities.
        if info.context_length:
            self.notes.append(f"GGUF context_length={info.context_length} (structural)")
        if info.block_count:
            self.notes.append(f"GGUF block_count={info.block_count} (structural)")

    def probe_backend(self, timeout: float = 8.0) -> CapabilityReport:
        """Probe the live server and merge results into self.flags."""
        if not self.base_url:
            report = CapabilityReport(backend_id="llama_cpp")
            report.errors["probe"] = "no backend URL"
            report.flags = self.flags
            report.details = dict(self.details)
            return report
        probe = CapabilityProbe(self.base_url, backend_id="llama_cpp")
        report = probe.probe(timeout=timeout)
        # Preserve static GGUF capabilities when the live probe cannot confirm
        # them (server not running, /props unreachable, etc.). GGUF evidence on
        # disk is authoritative for architecture/tensor layout regardless of
        # whether llama-server is currently reachable.
        static_flag_names = ("architecture_metadata", "tensor_layout")
        gguf_flags = {
            name: bool(getattr(self.flags, name, False)) for name in static_flag_names
        }
        # Merge GGUF details over server details where GGUF is more authoritative.
        for key, detail in self.details.items():
            existing = report.details.get(key)
            if existing is None:
                report.details[key] = detail
            elif key in ("architecture_metadata", "tensor_layout", "moe_architecture") and detail.source == "gguf":
                report.details[key] = detail
        for name, enabled in gguf_flags.items():
            if enabled:
                setattr(report.flags, name, True)
        self.flags = report.flags
        self.details = report.details
        self.errors = dict(report.errors)
        self.notes = list(report.notes)
        self._merged = True
        return report

    def report(self) -> CapabilityReport:
        from .types import CapabilityFlags

        return CapabilityReport(
            backend_id=self.flags.backend_id,
            version=getattr(self.flags, "version", None),
            flags=self.flags,
            details=dict(self.details),
            errors=dict(self.errors),
            notes=list(self.notes),
        )
