"""llama.cpp adapter: validation, probing, argument construction and log parsing."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from local_ai_studio.backends.base import BackendCapabilities, RuntimeConfig
from local_ai_studio.backends.llama_cpp import (
    LlamaCppBackend,
    load_cached_capabilities,
    save_cached_capabilities,
)
from local_ai_studio.core.errors import (
    BackendError,
    BackendNotConfiguredError,
    UnsupportedFlagError,
)
from tests.helpers import make_caps, make_model_file


@pytest.fixture()
def exe(tmp_path: Path) -> Path:
    path = tmp_path / "llama.cpp" / "llama-server.exe"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"fake executable")
    return path


@pytest.fixture()
def model(tmp_path: Path) -> Path:
    return make_model_file(tmp_path / "models" / "tiny-q4_k_m.gguf")


@pytest.fixture()
def backend() -> LlamaCppBackend:
    return LlamaCppBackend()


def _runtime(model: Path, **overrides) -> RuntimeConfig:
    values = dict(
        model_path=str(model),
        model_name="tiny",
        host="127.0.0.1",
        port=8099,
        context_size=4096,
        gpu_layers=99,
        threads=0,
        parallel=1,
        batch_size=2048,
        ubatch_size=512,
        flash_attn="auto",
        extra_args="",
        startup_timeout_s=60,
    )
    values.update(overrides)
    return RuntimeConfig(**values)


def test_runtime_urls():
    runtime = RuntimeConfig(model_path="m.gguf", host="127.0.0.1", port=8080)
    assert runtime.base_url == "http://127.0.0.1:8080"
    assert runtime.connect_host == "127.0.0.1"
    assert runtime.binds_beyond_loopback is False

    wildcard = RuntimeConfig(model_path="m.gguf", host="0.0.0.0", port=8080)
    assert wildcard.connect_host == "127.0.0.1"
    assert wildcard.public_url == "http://0.0.0.0:8080"
    assert wildcard.binds_beyond_loopback is True

    ipv6 = RuntimeConfig(model_path="m.gguf", host="::1", port=8080)
    assert ipv6.base_url == "http://[::1]:8080"
    assert ipv6.public_url == "http://[::1]:8080"


def test_validate_executable(backend: LlamaCppBackend, exe: Path, tmp_path: Path):
    assert backend.validate_executable(str(exe))[0] is True
    assert backend.validate_executable("")[0] is False
    assert backend.validate_executable(str(tmp_path / "missing.exe"))[0] is False
    assert backend.validate_executable(str(tmp_path))[0] is False
    if sys.platform == "win32":
        text = tmp_path / "notes.txt"
        text.write_text("hello")
        assert backend.validate_executable(str(text))[0] is False


def test_probe_extracts_version_and_flags(backend: LlamaCppBackend, exe: Path, monkeypatch):
    help_text = (
        "usage: llama-server [options]\n"
        "  -m, --model PATH        model path\n"
        "  --host HOST             host\n"
        "  --port PORT             port\n"
        "  -ngl, --gpu-layers N    layers\n"
        "  --no-webui              disable web ui\n"
    )

    def fake_run(cmd, timeout):
        if "--version" in cmd:
            return "version: 1.2.0-dev (build 13512, commit a67758a88)\n", ""
        return "", help_text

    monkeypatch.setattr(LlamaCppBackend, "_run_capture", staticmethod(fake_run))
    caps = backend.probe(str(exe))

    assert caps.ok is True
    assert caps.version == "1.2.0-dev (build 13512, commit a67758a88)"
    assert caps.executable == str(exe)
    assert {"-m", "--model", "--host", "--port", "-ngl", "--no-webui"} <= caps.flags
    assert caps.error == ""


def test_probe_rejects_non_llama_executable(backend: LlamaCppBackend, exe: Path, monkeypatch):
    monkeypatch.setattr(
        LlamaCppBackend,
        "_run_capture",
        staticmethod(lambda cmd, timeout: ("", "usage: something-else\n  --help")),
    )
    caps = backend.probe(str(exe))
    assert caps.ok is False
    assert "does not look like llama-server" in caps.error
    assert caps.flags == set()


def test_probe_without_output(backend: LlamaCppBackend, exe: Path, monkeypatch):
    monkeypatch.setattr(
        LlamaCppBackend, "_run_capture", staticmethod(lambda cmd, timeout: ("", ""))
    )
    caps = backend.probe(str(exe))
    assert caps.ok is False
    assert "did not produce any output" in caps.error


def test_probe_missing_executable(backend: LlamaCppBackend, tmp_path: Path):
    caps = backend.probe(str(tmp_path / "nope.exe"))
    assert caps.ok is False
    assert "not found" in caps.error.lower()


def test_build_args_full(backend: LlamaCppBackend, exe: Path, model: Path):
    caps = make_caps(str(exe))
    runtime = _runtime(model, threads=8, parallel=2, flash_attn="on", extra_args="--metrics")
    caps.flags.add("--metrics")
    result = backend.build_server_args(runtime, caps)
    args = result.args

    assert args[0] == "-m"
    assert args[1] == str(model)
    assert args[args.index("--host") + 1] == "127.0.0.1"
    assert args[args.index("--port") + 1] == "8099"
    assert args[args.index("-a") + 1] == "tiny"
    assert args[args.index("-c") + 1] == "4096"
    assert args[args.index("-ngl") + 1] == "99"
    assert args[args.index("-t") + 1] == "8"
    assert args[args.index("-np") + 1] == "2"
    assert args[args.index("-b") + 1] == "2048"
    assert args[args.index("-ub") + 1] == "512"
    assert args[args.index("-fa") + 1] == "on"
    assert "--no-webui" in args
    assert args[args.index("-lv") + 1] == "4"
    assert args[-1] == "--metrics"
    assert result.warnings == []


def test_build_args_uses_long_model_flag_when_short_missing(
    backend: LlamaCppBackend, exe: Path, model: Path
):
    caps = make_caps(str(exe), flags={"--model", "--host", "--port", "-c"})
    result = backend.build_server_args(_runtime(model, gpu_layers=0), caps)
    assert result.args[0] == "--model"


def test_build_args_warns_about_unsupported_optional_flags(
    backend: LlamaCppBackend, exe: Path, model: Path
):
    caps = make_caps(str(exe), flags={"--model", "--host", "--port", "-c"})
    runtime = _runtime(
        model, gpu_layers=0, threads=4, parallel=2, flash_attn="off", extra_args=""
    )
    result = backend.build_server_args(runtime, caps)
    joined = " ".join(result.warnings)
    assert "thread" in joined.lower()
    assert "parallel" in joined.lower()
    assert "flash" in joined.lower()


def test_build_args_requires_validated_backend(backend: LlamaCppBackend, exe: Path, model: Path):
    caps = make_caps(str(exe), ok=False)
    with pytest.raises(BackendNotConfiguredError):
        backend.build_server_args(_runtime(model), caps)


def test_build_args_requires_existing_model(backend: LlamaCppBackend, exe: Path, tmp_path: Path):
    with pytest.raises(BackendError, match="not found"):
        backend.build_server_args(_runtime(tmp_path / "missing.gguf"), make_caps(str(exe)))


def test_build_args_rejects_invalid_port(backend: LlamaCppBackend, exe: Path, model: Path):
    with pytest.raises(BackendError, match="Port"):
        backend.build_server_args(_runtime(model, port=70000), make_caps(str(exe)))


def test_build_args_requires_gpu_layers_support(backend: LlamaCppBackend, exe: Path, model: Path):
    caps = make_caps(str(exe), flags={"--model", "--host", "--port", "-c"})
    with pytest.raises(BackendError, match="offload"):
        backend.build_server_args(_runtime(model, gpu_layers=20), caps)


def test_build_args_requires_host_flag(backend: LlamaCppBackend, exe: Path, model: Path):
    caps = make_caps(str(exe), flags={"--model", "--port"})
    with pytest.raises(BackendError, match="binding host"):
        backend.build_server_args(_runtime(model), caps)


def test_extra_args_cannot_override_managed_flags(backend: LlamaCppBackend, exe: Path, model: Path):
    caps = make_caps(str(exe))
    with pytest.raises(UnsupportedFlagError, match="managed"):
        backend.build_server_args(_runtime(model, extra_args="-c 2048"), caps)


def test_extra_args_reject_unknown_flag(backend: LlamaCppBackend, exe: Path, model: Path):
    caps = make_caps(str(exe))
    with pytest.raises(UnsupportedFlagError, match="not supported"):
        backend.build_server_args(_runtime(model, extra_args="--made-up-flag"), caps)


def test_extra_args_accept_supported_flag_and_negative_values(
    backend: LlamaCppBackend, exe: Path, model: Path
):
    caps = make_caps(str(exe))
    caps.flags.add("--rope-freq-scale")
    result = backend.build_server_args(
        _runtime(model, extra_args="--rope-freq-scale -0.5"), caps
    )
    assert result.args[-2:] == ["--rope-freq-scale", "-0.5"]


def test_custom_verbosity_suppresses_automatic_flag(
    backend: LlamaCppBackend, exe: Path, model: Path
):
    caps = make_caps(str(exe))
    result = backend.build_server_args(_runtime(model, extra_args="-lv 2"), caps)
    assert result.args.count("-lv") == 1
    assert result.args[result.args.index("-lv") + 1] == "2"


def test_split_extra_args_handles_quotes(backend: LlamaCppBackend):
    assert backend.split_extra_args('--chat-template "hello world"') == [
        "--chat-template",
        "hello world",
    ]
    assert backend.split_extra_args("") == []
    with pytest.raises(BackendError, match="line breaks"):
        backend.split_extra_args("--foo\n--bar")


def test_split_extra_args_rejects_unbalanced_quotes(backend: LlamaCppBackend):
    with pytest.raises(BackendError, match="parse"):
        backend.split_extra_args('--foo "unclosed')


@pytest.mark.parametrize(
    ("line", "kind"),
    [
        ("llama_model_load: offloaded 29/29 layers to GPU", "gpu_offload"),
        ("offloaded 0/29 layers to CPU", "gpu_offload"),
        ("main: server is listening on http://127.0.0.1:8080", "listening"),
        ("ggml_cuda_init: found 1 CUDA devices:", "gpu"),
        ("Device 0: NVIDIA GeForce RTX 3050 6GB Laptop GPU (0000:01:00.0)", "gpu"),
        ("using device CUDA0 (NVIDIA GeForce RTX 3050 6GB Laptop GPU)", "gpu"),
        ("error: failed to load model", "error"),
        ("warning: something odd", "warning"),
        ("llama_model_loader: loaded meta data", "info"),
    ],
)
def test_parse_log_line(backend: LlamaCppBackend, line: str, kind: str):
    event = backend.parse_log_line(line)
    assert event is not None
    assert event.kind == kind


def test_parse_log_line_details(backend: LlamaCppBackend):
    offload = backend.parse_log_line("offloaded 29/29 layers to GPU")
    assert offload.data == {"layers": 29, "total": 29, "gpu": True}

    cpu = backend.parse_log_line("offloaded 0/29 layers to CPU")
    assert cpu.data["gpu"] is False

    listening = backend.parse_log_line("server is listening on http://127.0.0.1:8080.")
    assert listening.data["url"] == "http://127.0.0.1:8080"

    assert backend.parse_log_line("   ") is None


def test_capability_cache_roundtrip(isolated_home, exe: Path):
    caps = make_caps(str(exe), flags={"--model", "--host", "--port"}, version="9.9")
    save_cached_capabilities(caps)
    loaded = load_cached_capabilities(str(exe))
    assert loaded is not None
    assert loaded.ok is True
    assert loaded.version == "9.9"
    assert loaded.flags == {"--model", "--host", "--port"}
    assert load_cached_capabilities(str(exe.parent / "other.exe")) is None


def test_capabilities_supports():
    caps = BackendCapabilities(flags={"-m", "--port"})
    assert caps.supports("-m", "--model") is True
    assert caps.supports("--model") is False
