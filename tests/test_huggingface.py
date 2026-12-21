"""Hugging Face client tests with a mocked HTTP transport."""

from __future__ import annotations

import httpx
import pytest

from local_ai_studio.core.errors import HuggingFaceError
from local_ai_studio.services.huggingface import (
    HF_BASE,
    HuggingFaceClient,
    describe_size,
    parse_repo_input,
)


@pytest.mark.parametrize(
    ("text", "repo_id", "filename", "kind"),
    [
        ("Qwen/Qwen2.5-1.5B-Instruct-GGUF", "Qwen/Qwen2.5-1.5B-Instruct-GGUF", None, "repo"),
        ("  owner/model  ", "owner/model", None, "repo"),
        ("https://huggingface.co/owner/model", "owner/model", None, "repo"),
        ("https://www.huggingface.co/owner/model/tree/main", "owner/model", None, "repo"),
        ("https://hf.co/owner/model", "owner/model", None, "repo"),
        ("huggingface.co/owner/model", "owner/model", None, "repo"),
        (
            "https://huggingface.co/owner/model/blob/main/sub/model.gguf",
            "owner/model",
            "sub/model.gguf",
            "blob",
        ),
        (
            "https://huggingface.co/owner/model/resolve/main/model.gguf",
            "owner/model",
            "model.gguf",
            "resolve",
        ),
    ],
)
def test_parse_repo_input(text: str, repo_id: str, filename: str | None, kind: str):
    parsed = parse_repo_input(text)
    assert parsed.repo_id == repo_id
    assert parsed.filename == filename
    assert parsed.kind == kind


@pytest.mark.parametrize(
    "text",
    [
        "",
        "not-a-repo",
        "owner",
        "https://example.com/owner/model",
        "https://huggingface.co/owner",
        "https://huggingface.co/owner/model/blob/main",
    ],
)
def test_parse_repo_input_rejects_bad_values(text: str):
    with pytest.raises(HuggingFaceError):
        parse_repo_input(text)


def _client(handler, **kwargs) -> HuggingFaceClient:
    return HuggingFaceClient(transport=httpx.MockTransport(handler), **kwargs)


def test_search_models_parses_results():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/models"
        assert request.url.params["search"] == "qwen"
        assert request.url.params["filter"] == "gguf"
        assert request.url.params["sort"] == "downloads"
        assert request.url.params["limit"] == "20"
        return httpx.Response(
            200,
            json=[
                {
                    "id": "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
                    "downloads": 1234,
                    "likes": 56,
                    "lastModified": "2025-01-02T03:04:05.000Z",
                    "gated": False,
                    "private": False,
                    "pipeline_tag": "text-generation",
                    "tags": ["gguf", "qwen2"],
                },
                {"id": "other/model", "gated": "auto"},
                {"no_id": True},
            ],
        )

    results = _client(handler).search_models("  qwen  ")
    assert len(results) == 2
    assert results[0].id == "Qwen/Qwen2.5-1.5B-Instruct-GGUF"
    assert results[0].author == "Qwen"
    assert results[0].downloads == 1234
    assert results[0].gated is False
    assert results[1].gated is True


def test_search_models_limit_is_clamped():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["limit"] = request.url.params["limit"]
        return httpx.Response(200, json=[])

    _client(handler).search_models("x", limit=500)
    assert seen["limit"] == "50"


def test_search_models_rejects_unexpected_payload():
    with pytest.raises(HuggingFaceError, match="unexpected search result"):
        _client(lambda request: httpx.Response(200, json={"nope": True})).search_models("x")


def test_get_repo_filters_and_sorts_gguf_files():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/models/owner/model"
        assert request.url.params["blobs"] == "true"
        return httpx.Response(
            200,
            json={
                "id": "owner/model",
                "author": "owner",
                "gated": False,
                "downloads": 10,
                "likes": 2,
                "lastModified": "2025-02-02",
                "tags": ["gguf"],
                "siblings": [
                    {"rfilename": "README.md"},
                    {"rfilename": "model-q4_k_m.gguf", "size": 500, "lfs": {"size": 500, "sha256": "abc"}},
                    {"rfilename": "model-q8_0.gguf", "lfs": {"size": 900, "sha256": "def"}},
                    {"rfilename": "mmproj-model.gguf", "size": 100},
                    {"rfilename": "model-bf16.gguf", "size": 2000},
                    {"rfilename": ""},
                    "not a dict",
                ],
            },
        )

    repo = _client(handler).get_repo("owner/model")
    assert repo.id == "owner/model"
    assert repo.author == "owner"
    assert repo.gated is False
    assert repo.has_gguf is True
    assert [f.filename for f in repo.gguf_files] == [
        "model-bf16.gguf",
        "model-q8_0.gguf",
        "model-q4_k_m.gguf",
        "mmproj-model.gguf",
    ]
    q8 = repo.gguf_files[1]
    assert q8.size == 900
    assert q8.sha256 == "def"
    assert q8.quant == "Q8_0"
    assert repo.gguf_files[-1].is_mmproj is True
    assert repo.gguf_files[0].base_name == "model-bf16.gguf"


def test_get_repo_validates_id_before_request():
    calls = []
    client = _client(lambda request: calls.append(request) or httpx.Response(200, json={}))
    with pytest.raises(HuggingFaceError, match="not a valid repository ID"):
        client.get_repo("bad id")
    assert calls == []


@pytest.mark.parametrize(
    ("status", "needle"),
    [
        (404, "not found"),
        (401, "gated or private"),
        (403, "gated or private"),
        (429, "rate limiting"),
        (503, "having problems"),
        (418, "HTTP 418"),
    ],
)
def test_http_errors_are_described(status: int, needle: str):
    client = _client(lambda request: httpx.Response(status))
    with pytest.raises(HuggingFaceError, match=needle):
        client.search_models("x")


def test_network_errors_are_described():
    def connect_error(request):
        raise httpx.ConnectError("no route", request=request)

    with pytest.raises(HuggingFaceError, match="internet connection"):
        _client(connect_error).search_models("x")

    def timeout(request):
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(HuggingFaceError, match="did not respond"):
        _client(timeout).search_models("x")


def test_invalid_json_response():
    with pytest.raises(HuggingFaceError, match="unexpected response"):
        _client(lambda request: httpx.Response(200, text="<html>oops</html>")).search_models("x")


def test_token_is_sent_and_errors_in_provider_are_ignored():
    headers: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        headers.update(request.headers)
        return httpx.Response(200, json=[])

    _client(handler, token_provider=lambda: "hf_secret_token").search_models("x")
    assert headers["authorization"] == "Bearer hf_secret_token"

    headers.clear()

    def broken():
        raise RuntimeError("store unavailable")

    _client(handler, token_provider=broken).search_models("x")
    assert "authorization" not in headers


def test_urls_are_built_safely():
    client = HuggingFaceClient()
    assert client.resolve_url("owner/model", "sub dir/model.gguf") == (
        HF_BASE + "/owner/model/resolve/main/sub%20dir/model.gguf"
    )
    assert client.file_page_url("owner/model", "model.gguf") == (
        HF_BASE + "/owner/model/blob/main/model.gguf"
    )
    assert client.repo_page_url("owner/model") == HF_BASE + "/owner/model"


def test_describe_size():
    assert describe_size(0) == "Unknown size"
    assert describe_size(512) == "512 B"
    assert describe_size(1536) == "1.50 KB"
    assert describe_size(5 * 1024**3) == "5.00 GB"
