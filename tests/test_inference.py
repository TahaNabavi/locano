"""OpenAI-compatible client, SSE parsing and streaming runner tests."""

from __future__ import annotations

import asyncio
import threading
import time

import httpx
import pytest

from local_ai_studio.data.types import GenerationParams
from local_ai_studio.inference.client import InferenceClient
from local_ai_studio.inference.runner import GenerationResult, StreamRunner, build_messages
from local_ai_studio.inference.stream import SSEAccumulator, iter_sse_payloads, parse_stream_payload
from tests.helpers import direct, sse, wait_until


def _chat_chunk(content: str = "", reasoning: str = "", finish: str | None = None) -> dict:
    delta: dict = {}
    if content:
        delta["content"] = content
    if reasoning:
        delta["reasoning_content"] = reasoning
    choice: dict = {"index": 0, "delta": delta}
    if finish:
        choice["finish_reason"] = finish
    return {"id": "chatcmpl-1", "object": "chat.completion.chunk", "model": "tiny", "choices": [choice]}


def _completion_chunk(text: str = "", finish: str | None = None) -> dict:
    choice: dict = {"index": 0, "text": text}
    if finish:
        choice["finish_reason"] = finish
    return {"id": "cmpl-1", "object": "text_completion", "model": "tiny", "choices": [choice]}


STREAM_BODY = sse(
    [
        _chat_chunk("Hel"),
        _chat_chunk("lo"),
        _chat_chunk("", reasoning="thinking"),
        _chat_chunk("", finish="stop"),
        {"id": "chatcmpl-1", "choices": [], "timings": {"prompt_n": 20, "prompt_ms": 10.0, "predicted_n": 5, "predicted_ms": 50.0}},
        {"id": "chatcmpl-1", "choices": [], "usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25}},
    ]
)


def test_build_payload_chat():
    client = InferenceClient("http://127.0.0.1:8080/")
    params = GenerationParams(temperature=0.2, max_tokens=64, seed=1234, stop=["</s>"])
    payload = client.build_payload(
        mode="chat",
        model="",
        params=params,
        messages=[{"role": "user", "content": "hi"}],
    )
    assert client.base_url == "http://127.0.0.1:8080"
    assert payload["model"] == "local-model"
    assert payload["stream"] is True
    assert payload["messages"] == [{"role": "user", "content": "hi"}]
    assert "prompt" not in payload
    assert payload["temperature"] == 0.2
    assert payload["max_tokens"] == 64
    assert payload["seed"] == 1234
    assert payload["stop"] == ["</s>"]


def test_build_payload_completion_omits_unlimited_max_tokens():
    params = GenerationParams(max_tokens=-1, seed=-1)
    payload = InferenceClient("http://x").build_payload(mode="completion", model="m", params=params, prompt="Once")
    assert payload["prompt"] == "Once"
    assert "max_tokens" not in payload
    assert "seed" not in payload
    assert "messages" not in payload


def test_health_ok():
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json={"status": "ok"}))
    client = InferenceClient("http://x", transport=transport)
    result = asyncio.run(client.health())
    assert result["ok"] is True


def test_health_unhealthy_and_unreachable():
    transport = httpx.MockTransport(
        lambda request: httpx.Response(503, json={"error": {"message": "Loading model"}})
    )
    result = asyncio.run(InferenceClient("http://x", transport=transport).health())
    assert result["ok"] is False
    assert result["detail"] == "Loading model"

    def boom(request):
        raise httpx.ConnectError("no route", request=request)

    result = asyncio.run(InferenceClient("http://x", transport=httpx.MockTransport(boom)).health())
    assert result["ok"] is False
    assert result["status"] == "unreachable"


def test_list_models_and_tokenize():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "tiny"}, "bad"]})
        if request.url.path == "/tokenize":
            return httpx.Response(200, json={"tokens": [1, 2, 3]})
        return httpx.Response(404)

    client = InferenceClient("http://x", transport=httpx.MockTransport(handler))
    models = asyncio.run(client.list_models())
    assert models == [{"id": "tiny"}]
    assert asyncio.run(client.tokenize("hello")) == 3


def test_tokenize_returns_none_on_error():
    transport = httpx.MockTransport(lambda request: httpx.Response(500))
    assert asyncio.run(InferenceClient("http://x", transport=transport).tokenize("hi")) is None


def _collect_events(client: InferenceClient, **kwargs) -> list:
    async def run():
        return [event async for event in client.stream_generation(**kwargs)]

    return asyncio.run(run())


def test_stream_generation_chat_events():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        assert request.url.path == "/v1/chat/completions"
        return httpx.Response(200, content=STREAM_BODY, headers={"content-type": "text/event-stream"})

    client = InferenceClient("http://x", transport=httpx.MockTransport(handler))
    events = _collect_events(
        client,
        mode="chat",
        model="tiny",
        params=GenerationParams(max_tokens=8),
        messages=[{"role": "user", "content": "hi"}],
    )
    types = [event.type for event in events]
    assert types[0] == "meta"
    assert events[0].data["id"] == "chatcmpl-1"
    delta_events = [event for event in events if event.type == "delta"]
    assert [event.text for event in delta_events] == ["Hel", "lo"]
    meta_models = [event.data.get("model") for event in events if event.type == "meta"]
    assert meta_models[0] == "tiny"
    assert "".join(event.text for event in events if event.type == "delta") == "Hello"
    assert any(event.type == "reasoning" and event.text == "thinking" for event in events)
    assert any(event.type == "finish" and event.finish_reason == "stop" for event in events)
    assert any(event.type == "timings" and event.data["predicted_n"] == 5 for event in events)
    assert any(event.type == "usage" and event.data["completion_tokens"] == 5 for event in events)
    assert types[-1] == "done"
    assert seen and seen[0].headers["accept"] == "text/event-stream"


def test_stream_generation_completion_events():
    body = sse([_completion_chunk("Once"), _completion_chunk(" upon"), _completion_chunk("", finish="length")])

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/completions"
        return httpx.Response(200, content=body)

    client = InferenceClient("http://x", transport=httpx.MockTransport(handler))
    events = _collect_events(client, mode="completion", model="tiny", params=GenerationParams(), prompt="Once")
    assert "".join(event.text for event in events if event.type == "delta") == "Once upon"
    assert any(event.finish_reason == "length" for event in events if event.type == "finish")


def test_stream_generation_http_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": {"message": "context overflow"}})

    client = InferenceClient("http://x", transport=httpx.MockTransport(handler))
    events = _collect_events(client, mode="chat", model="tiny", params=GenerationParams())
    assert events[0].type == "error"
    assert "context overflow" in events[0].text
    assert events[-1].type == "done"


def test_stream_generation_malformed_chunk():
    body = b"data: {not json}\n\ndata: [DONE]\n\n"
    transport = httpx.MockTransport(lambda request: httpx.Response(200, content=body))
    client = InferenceClient("http://x", transport=transport)
    events = _collect_events(client, mode="chat", model="tiny", params=GenerationParams())
    assert any(event.type == "error" and "malformed" in event.text for event in events)


def test_stream_generation_cancellation():
    cancel = threading.Event()
    cancel.set()
    transport = httpx.MockTransport(lambda request: httpx.Response(200, content=STREAM_BODY))
    client = InferenceClient("http://x", transport=transport)
    events = _collect_events(client, mode="chat", model="tiny", params=GenerationParams(), cancel_event=cancel)
    assert events == []


def test_sse_accumulator_handles_comments_and_multiline():
    acc = SSEAccumulator()
    assert acc.feed(": keepalive") == []
    assert acc.feed("event: message") == []
    assert acc.feed("data: {\"a\": 1,") == []
    assert acc.feed("data: \"b\": 2}") == []
    payloads = acc.feed("")
    assert payloads == ['{"a": 1,\n"b": 2}']
    assert acc.feed("data: tail") == []
    assert acc.flush() == ["tail"]


def test_iter_sse_payloads_and_parse():
    lines = ["data: one", "", "data: two", "", "data: [DONE]", ""]
    assert list(iter_sse_payloads(lines)) == ["one", "two", "[DONE]"]
    assert parse_stream_payload("[DONE]")[0].type == "done"
    assert parse_stream_payload("") == []
    assert parse_stream_payload("not-json")[0].type == "error"
    events = parse_stream_payload('{"error": {"message": "boom"}}')
    assert events[0].type == "error" and events[0].text == "boom"


def test_build_messages():
    history = [
        {"role": "system", "content": "ignored"},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
        {"role": "user", "content": ""},
        {"role": "tool", "content": "x"},
    ]
    assert build_messages("  You are helpful.  ", history) == [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
    ]
    assert build_messages("", []) == []


def _run_runner(transport, **kwargs) -> GenerationResult:
    runner = StreamRunner("http://x", transport=transport, **kwargs)
    results: list[GenerationResult] = []
    done = threading.Event()

    def finished(result: GenerationResult) -> None:
        results.append(result)
        done.set()

    direct(runner.finished, finished)
    runner.start()
    assert done.wait(10.0), "runner did not finish"
    runner.join(2.0)
    return results[0]


def test_stream_runner_success_metrics():
    transport = httpx.MockTransport(lambda request: httpx.Response(200, content=STREAM_BODY))
    params = GenerationParams(temperature=0.2, max_tokens=96, seed=1234)
    result = _run_runner(
        transport,
        mode="chat",
        model="tiny",
        params=params,
        messages=[{"role": "user", "content": "hi"}],
    )
    assert result.ok is True
    assert result.text == "Hello"
    assert result.reasoning == "thinking"
    assert result.finish_reason == "stop"
    assert result.prompt_tokens == 20
    assert result.completion_tokens == 5
    assert result.tps == pytest.approx(100.0)
    assert result.prompt_tps == pytest.approx(2000.0)
    assert result.ttft_s is not None
    assert result.duration_s > 0
    assert result.tokens_estimated is False
    assert result.request_payload["max_tokens"] == 96
    assert result.request_payload["temperature"] == 0.2
    assert result.request_payload["seed"] == 1234

    stats = result.stats_dict()
    assert stats["finish_reason"] == "stop"
    assert stats["completion_tokens"] == 5
    assert stats["tps"] == 100.0
    response = result.response_json()
    assert response["choices"][0]["message"]["content"] == "Hello"
    assert response["usage"]["total_tokens"] == 25


def test_stream_runner_estimates_tokens_without_timings():
    body = sse([_chat_chunk("a"), _chat_chunk("b"), _chat_chunk("", finish="stop")])
    transport = httpx.MockTransport(lambda request: httpx.Response(200, content=body))
    result = _run_runner(transport, mode="chat", model="tiny", params=GenerationParams())
    assert result.completion_tokens == 2
    assert result.tokens_estimated is True


def test_stream_runner_http_error():
    transport = httpx.MockTransport(
        lambda request: httpx.Response(500, json={"error": {"message": "server exploded"}})
    )
    result = _run_runner(transport, mode="chat", model="tiny", params=GenerationParams())
    assert result.ok is False
    assert "server exploded" in result.error
    assert result.text == ""


def test_generation_result_completion_response_json():
    result = GenerationResult(
        text="Once upon",
        finish_reason="length",
        mode="completion",
        model="tiny",
        prompt_tokens=3,
        completion_tokens=2,
    )
    payload = result.response_json()
    assert payload["object"] == "text_completion"
    assert payload["choices"][0]["text"] == "Once upon"
    assert payload["usage"]["total_tokens"] == 5


def test_stream_runner_can_be_stopped():
    class BlockingTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request):
            await asyncio.sleep(30)
            return httpx.Response(200, content=b"")

    runner = StreamRunner("http://x", transport=BlockingTransport(), params=GenerationParams())
    results: list[GenerationResult] = []
    done = threading.Event()
    direct(runner.finished, lambda result: (results.append(result), done.set()))

    runner.start()
    wait_until(lambda: runner._task is not None, 5.0, message="runner task")
    runner.stop()
    assert done.wait(10.0), "stopped runner did not emit finished"
    runner.join(2.0)
    assert results[0].cancelled is True
    assert results[0].finish_reason == "cancelled"
