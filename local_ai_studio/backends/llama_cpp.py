"""llama.cpp server adapter.

The adapter never assumes a flag exists: ``probe()`` runs ``llama-server --version``
and ``--help`` and records every flag the installed build actually advertises.
Optional settings are dropped (with a warning) when their flag is missing, and
user-supplied extra arguments are rejected if the build does not list them.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

from ..core.errors import BackendError, BackendNotConfiguredError, UnsupportedFlagError
from ..paths import cache_dir
from .base import BackendAdapter, BackendCapabilities, BuildResult, LogEvent, RuntimeConfig

log = logging.getLogger(__name__)

_FLAG_RE = re.compile(r"(?<![\w-])(--?[A-Za-z][A-Za-z0-9-]*)")
_VERSION_RE = re.compile(r"version:\s*([^\r\n]+)", re.IGNORECASE)
_BUILD_RE = re.compile(r"build\s+(\d+)", re.IGNORECASE)
_OFFLOAD_RE = re.compile(r"offloaded\s+(\d+)\s*/\s*(\d+)\s+layers to GPU", re.IGNORECASE)
_OFFLOAD_CPU_RE = re.compile(r"offloaded\s+(\d+)\s*/\s*(\d+)\s+layers to CPU", re.IGNORECASE)
_LISTEN_RE = re.compile(r"listening on\s+(https?://[^\s]+)", re.IGNORECASE)
_CUDA_DEVICE_RE = re.compile(r"found\s+(\d+)\s+CUDA devices?", re.IGNORECASE)
_DEVICE_LINE_RE = re.compile(r"^\s*Device\s+(\d+):\s*(.+)$")
_CUDA0_LINE_RE = re.compile(r"-?\s*CUDA(\d+)\s*:\s*([^(|]+?)\s*(?:\(|\||$)")
_USING_DEVICE_RE = re.compile(r"using device\s+(CUDA\d*|[A-Za-z0-9]+)\s*\(([^)]+)\)", re.IGNORECASE)
_CTX_RE = re.compile(r"n_ctx\s*=\s*(\d+)", re.IGNORECASE)
_MANAGED_VERBOSITY_FLAGS = {"-lv", "--verbosity", "--log-verbosity", "-v", "--verbose", "--log-verbose"}

#: Flags the adapter manages itself; they may not be repeated in extra args.
CONFLICTING_EXTRA_FLAGS = {
    "-m", "--model", "--host", "--port", "-a", "--alias",
    "-c", "--ctx-size", "-ngl", "--gpu-layers", "--n-gpu-layers",
    "-np", "--parallel", "-t", "--threads",
}
_ERROR_MARKERS = (
    "error:",
    "failed to",
    "fatal",
    "exiting due to",
    "out of memory",
    "cuda error",
    "ggml_cuda_init: failed",
    "terminate called",
    "exception",
    "unable to load model",
    "unknown argument",
    "invalid argument",
)


class LlamaCppBackend(BackendAdapter):
    id = "llama_cpp"
    display_name = "llama.cpp (llama-server)"
    description = "Local llama-server process with an OpenAI-compatible HTTP API."
    managed_fields = (
        "context_size", "gpu_layers", "threads", "parallel", "batch_size",
        "ubatch_size", "flash_attn", "extra_args",
    )

    # ---- discovery / validation -------------------------------------------------

    def discover_executable(self) -> str | None:
        candidates: list[str] = []
        if sys.platform == "win32":
            candidates += [
                r"C:\AI\llama.cpp\llama-server.exe",
                r"C:\llama.cpp\llama-server.exe",
                r"C:\Program Files\llama.cpp\llama-server.exe",
            ]
        else:
            candidates += [
                str(Path.home() / "llama.cpp" / "build" / "bin" / "llama-server"),
                "/usr/local/bin/llama-server",
                "/usr/bin/llama-server",
            ]
        env = os.environ.get("LOCAL_AI_STUDIO_LLAMA_SERVER")
        if env:
            candidates.insert(0, env)
        for candidate in candidates:
            if Path(candidate).is_file():
                return candidate
        exe_name = "llama-server.exe" if sys.platform == "win32" else "llama-server"
        found = shutil.which(exe_name)
        return found or None

    def validate_executable(self, path: str) -> tuple[bool, str]:
        if not path or not path.strip():
            return False, "No llama-server executable selected."
        exe = Path(path.strip().strip('"'))
        if not exe.exists():
            return False, f"File not found: {exe}"
        if not exe.is_file():
            return False, f"Not a file: {exe}"
        if sys.platform == "win32" and exe.suffix.lower() not in (".exe", ".bat", ".cmd"):
            return False, "Select llama-server.exe (an executable file)."
        if sys.platform != "win32" and not os.access(exe, os.X_OK):
            return False, "File is not executable."
        return True, "Executable found."

    # ---- probing ----------------------------------------------------------------

    def probe(self, executable: str, timeout: float = 30.0) -> BackendCapabilities:
        caps = BackendCapabilities(backend_id=self.id, executable=executable, probed_at=time.time())
        ok, message = self.validate_executable(executable)
        if not ok:
            caps.error = message
            return caps
        exe = str(Path(executable))
        version_out = self._run_capture([exe, "--version"], timeout)
        help_out = self._run_capture([exe, "--help"], timeout)
        version_text = (version_out[0] + "\n" + version_out[1]).strip()
        help_text = (help_out[0] + "\n" + help_out[1]).strip()
        if not help_text and not version_text:
            caps.error = (
                "The executable did not produce any output for --version/--help. "
                "Make sure it is llama-server and its DLLs are in the same folder."
            )
            return caps
        version_match = _VERSION_RE.search(version_text)
        if version_match:
            caps.version = version_match.group(1).strip()
        elif "build" in version_text.lower():
            caps.version = " ".join(version_text.split())[:120]
        else:
            first_line = next((ln.strip() for ln in version_text.splitlines() if ln.strip()), "")
            caps.version = first_line[:120]
        caps.flags = set(_FLAG_RE.findall(help_text))
        caps.help_text = help_text[:200_000]
        # A valid llama-server help always advertises --model and --port.
        if not ({"--model", "-m"} & caps.flags) or not ({"--port"} & caps.flags):
            caps.error = (
                "This executable does not look like llama-server (its --help output is missing "
                "core options such as --model and --port)."
            )
            caps.flags = set()
            return caps
        caps.ok = True
        return caps

    @staticmethod
    def _run_capture(cmd: list[str], timeout: float) -> tuple[str, str]:
        kwargs: dict = {}
        if sys.platform == "win32":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                timeout=timeout,
                cwd=str(Path(cmd[0]).parent),
                **kwargs,
            )
        except subprocess.TimeoutExpired:
            return "", f"Timed out after {timeout:.0f}s while running {' '.join(cmd[1:])}"
        except OSError as exc:
            return "", f"Could not run executable: {exc}"
        stdout = _decode(proc.stdout)
        stderr = _decode(proc.stderr)
        return stdout, stderr

    # ---- command construction -----------------------------------------------------

    def build_server_args(self, runtime: RuntimeConfig, caps: BackendCapabilities) -> BuildResult:
        if not caps.ok:
            raise BackendNotConfiguredError(
                "The llama-server executable has not been validated. "
                "Open Settings → Inference and select a working llama-server."
            )
        model = Path(runtime.model_path)
        if not runtime.model_path or not model.is_file():
            raise BackendError(f"Model file not found: {runtime.model_path}")
        if not (1 <= int(runtime.port) <= 65535):
            raise BackendError("Port must be between 1 and 65535.")
        if runtime.context_size < 0:
            raise BackendError("Context size cannot be negative.")
        if runtime.gpu_layers < 0:
            raise BackendError("GPU layers cannot be negative.")

        args: list[str] = []
        warnings: list[str] = []

        def require(*names: str, label: str) -> str:
            for name in names:
                if name in caps.flags:
                    return name
            raise BackendError(
                f"This llama-server build does not support {label} ({' / '.join(names)})."
            )

        def optional(*names: str) -> str | None:
            for name in names:
                if name in caps.flags:
                    return name
            return None

        args += ["-m" if "-m" in caps.flags else require("--model", label="model path"), str(model)]
        args += [require("--host", label="binding host"), runtime.host]
        args += [require("--port", label="listening port"), str(runtime.port)]

        alias_flag = optional("-a", "--alias")
        if alias_flag and runtime.model_name:
            args += [alias_flag, runtime.model_name]

        if runtime.context_size > 0:
            args += [require("-c", "--ctx-size", label="context size"), str(runtime.context_size)]

        ngl = optional("-ngl", "--gpu-layers", "--n-gpu-layers")
        if ngl:
            args += [ngl, str(runtime.gpu_layers)]
        elif runtime.gpu_layers > 0:
            raise BackendError("This llama-server build cannot offload layers to the GPU (no -ngl flag).")

        if runtime.threads > 0:
            threads_flag = optional("-t", "--threads")
            if threads_flag:
                args += [threads_flag, str(runtime.threads)]
            else:
                warnings.append("CPU thread count ignored: this build has no --threads option.")

        if runtime.parallel >= 1:
            parallel_flag = optional("-np", "--parallel")
            if parallel_flag:
                args += [parallel_flag, str(runtime.parallel)]
            elif runtime.parallel != 1:
                warnings.append("Parallel slots ignored: this build has no --parallel option.")

        batch_flag = optional("-b", "--batch-size")
        if batch_flag and runtime.batch_size > 0:
            args += [batch_flag, str(runtime.batch_size)]
        ubatch_flag = optional("-ub", "--ubatch-size")
        if ubatch_flag and runtime.ubatch_size > 0:
            args += [ubatch_flag, str(runtime.ubatch_size)]

        if runtime.flash_attn in ("on", "off"):
            fa_flag = optional("-fa", "--flash-attn")
            if fa_flag:
                args += [fa_flag, runtime.flash_attn]
            else:
                warnings.append(
                    f"Flash attention '{runtime.flash_attn}' ignored: this llama-server build has no flash-attn flag."
                )

        # The built-in browser UI is not needed by this app; keep the surface minimal.
        if "--no-webui" in caps.flags:
            args.append("--no-webui")

        extra_tokens = self.split_extra_args(runtime.extra_args)
        # Request info-level llama.cpp logging so GPU offload and device lines are
        # observable in the log viewer. Skipped when the user chose a verbosity
        # flag in Extra arguments or the build has no verbosity option.
        has_custom_verbosity = any(
            token.split("=", 1)[0] in _MANAGED_VERBOSITY_FLAGS for token in extra_tokens
        )
        if not has_custom_verbosity:
            verbosity_flag = optional("-lv", "--verbosity", "--log-verbosity")
            if verbosity_flag:
                args += [verbosity_flag, "4"]
        idx = 0
        while idx < len(extra_tokens):
            token = extra_tokens[idx]
            if token.startswith("-") and not _looks_negative_number(token):
                flag = token.split("=", 1)[0]
                if flag in CONFLICTING_EXTRA_FLAGS:
                    raise UnsupportedFlagError(
                        f"'{flag}' is managed by Locano AI Studio settings and cannot be passed in Extra arguments."
                    )
                if flag not in caps.flags:
                    raise UnsupportedFlagError(
                        f"Flag '{flag}' is not supported by this llama-server build ({caps.version or 'unknown version'}). "
                        "Update llama.cpp or remove the flag from Extra arguments."
                    )
            args.append(token)
            idx += 1

        return BuildResult(args=args, warnings=warnings)

    @staticmethod
    def split_extra_args(text: str) -> list[str]:
        if not text or not text.strip():
            return []
        if any(ch in text for ch in ("\x00", "\n", "\r")):
            raise BackendError("Extra arguments must not contain line breaks or null characters.")
        try:
            raw = shlex.split(text, posix=False)
        except ValueError as exc:
            raise BackendError(f"Could not parse extra arguments: {exc}") from exc
        tokens: list[str] = []
        for token in raw:
            if len(token) >= 2 and token[0] == token[-1] and token[0] in ("'", '"'):
                token = token[1:-1]
            tokens.append(token)
        return tokens

    # ---- log interpretation -------------------------------------------------------

    def parse_log_line(self, line: str) -> LogEvent | None:
        stripped = line.strip()
        if not stripped:
            return None
        low = stripped.lower()

        match = _OFFLOAD_RE.search(stripped)
        if match:
            return LogEvent(
                "gpu_offload",
                stripped,
                {"layers": int(match.group(1)), "total": int(match.group(2)), "gpu": True},
            )
        match = _OFFLOAD_CPU_RE.search(stripped)
        if match:
            return LogEvent(
                "gpu_offload",
                stripped,
                {"layers": int(match.group(1)), "total": int(match.group(2)), "gpu": False},
            )
        match = _LISTEN_RE.search(stripped)
        if match:
            return LogEvent("listening", stripped, {"url": match.group(1).rstrip(".,")})
        match = _CUDA_DEVICE_RE.search(stripped)
        if match:
            return LogEvent("gpu", stripped, {"backend": "CUDA", "count": int(match.group(1))})
        match = _DEVICE_LINE_RE.match(stripped)
        if match and ("cuda" in low or "nvidia" in low or "geforce" in low or "rtx" in low):
            return LogEvent("gpu", stripped, {"backend": "CUDA", "device": match.group(2).strip()})
        if "loaded cuda backend" in low or "ggml_cuda_init: found" in low:
            return LogEvent("gpu", stripped, {"backend": "CUDA"})
        match = _USING_DEVICE_RE.search(stripped)
        if match and "cuda" in match.group(1).lower():
            return LogEvent(
                "gpu", stripped, {"backend": "CUDA", "device": match.group(2).strip(), "confirmed": True}
            )
        match = _CUDA0_LINE_RE.search(stripped)
        if match and ("nvidia" in low or "geforce" in low or "rtx" in low or "quadro" in low or "tesla" in low):
            return LogEvent(
                "gpu", stripped, {"backend": "CUDA", "device": match.group(2).strip()[:120]}
            )
        match = _CUDA_DEVICE_RE.search(stripped)
        if match:
            return LogEvent("gpu", stripped, {"backend": "CUDA", "count": int(match.group(1))})
        match = _DEVICE_LINE_RE.match(stripped)
        if match and ("cuda" in low or "nvidia" in low or "geforce" in low or "rtx" in low):
            return LogEvent("gpu", stripped, {"backend": "CUDA", "device": match.group(2).strip()})

        if any(marker in low for marker in _ERROR_MARKERS):
            return LogEvent("error", stripped)
        if "warning" in low or "warn:" in low or low.startswith("w "):
            return LogEvent("warning", stripped)
        return LogEvent("info", stripped)


def _looks_negative_number(token: str) -> bool:
    try:
        float(token)
        return True
    except ValueError:
        return False


def _decode(data: bytes | None) -> str:
    if not data:
        return ""
    return data.decode("utf-8", errors="replace")


# ---- capability cache ---------------------------------------------------------------

def _cache_file() -> Path:
    return cache_dir() / "backend_capabilities.json"


def load_cached_capabilities(executable: str, max_age_s: float = 7 * 24 * 3600) -> BackendCapabilities | None:
    """Return cached probe results when the executable has not changed."""
    try:
        exe = Path(executable)
        if not exe.is_file():
            return None
        stat = exe.stat()
        cache = json.loads(_cache_file().read_text(encoding="utf-8"))
        entry = cache.get(str(exe).lower())
        if not entry:
            return None
        if entry.get("size") != stat.st_size or abs(entry.get("mtime", 0) - stat.st_mtime) > 1:
            return None
        if time.time() - entry.get("probed_at", 0) > max_age_s:
            return None
        return BackendCapabilities(
            backend_id="llama_cpp",
            executable=str(exe),
            ok=bool(entry.get("ok")),
            version=entry.get("version", ""),
            flags=set(entry.get("flags", [])),
            help_text=entry.get("help_text", ""),
            error=entry.get("error", ""),
            probed_at=entry.get("probed_at", 0),
        )
    except (OSError, ValueError, KeyError):
        return None


def save_cached_capabilities(caps: BackendCapabilities) -> None:
    try:
        exe = Path(caps.executable)
        if not exe.is_file():
            return
        stat = exe.stat()
        path = _cache_file()
        try:
            cache = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(cache, dict):
                cache = {}
        except (OSError, ValueError):
            cache = {}
        # Keep only the most recent few executables.
        if len(cache) > 6:
            cache = {}
        cache[str(exe).lower()] = {
            "size": stat.st_size,
            "mtime": stat.st_mtime,
            "ok": caps.ok,
            "version": caps.version,
            "flags": sorted(caps.flags),
            "help_text": caps.help_text,
            "error": caps.error,
            "probed_at": caps.probed_at or time.time(),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cache), encoding="utf-8")
    except OSError as exc:
        log.debug("Could not persist backend capability cache: %s", exc)
