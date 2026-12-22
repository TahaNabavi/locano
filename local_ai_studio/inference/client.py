"""Async OpenAI-compatible client for a running llama.cpp server."""

from __future__ import annotations

import logging
import threading
from typing import Any, AsyncIterator

import httpx

from ..data.types import GenerationParams
from .stream import StreamEvent, SSEAccumulator, extract_error_message, parse_stream_payload

log = logging.getLogger(__name__)


class InferenceClient:
    """Thin async client. A new instance is created per streaming request so
    cancellation simply closes that request's connection."""

    def __init__(
        self,
        base_url: str,
        *,
        api_key: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        connect_timeout: float = 5.0,
        read_timeout: float = 600.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self._transport = transport
        self._connect_timeout = connect_timeout
        self._read_timeout = read_timeout

    def _headers(self) -> dict[str, str]:
        headers = {"Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _timeout(self) -> httpx.Timeout:
        return httpx.Timeout(
            connect=self._connect_timeout, read=self._read_timeout, write=30.0, pool=5.0
        )

    def _new_client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=self.base_url, timeout=self._timeout(), transport=self._transport
        )

    # ---- simple JSON endpoints ---------------------------------------------------

    async def get_json(self, path: str, timeout: float | None = None) -> tuple[int, Any]:
        async with self._new_client() as client:
            response = await client.get(path, headers=self._headers(), timeout=timeout)
            try:
                body = response.json()
            except ValueError:
                body = response.text
            return response.status_code, body

    async def health(self) -> dict[str, Any]:
        try:
            status, body = await self.get_json("/health", timeout=3.0)
        except httpx.HTTPError as exc:
            return {"ok": False, "status": "unreachable", "detail": f"{type(exc).__name__}: {exc}"}
        if status == 200 and isinstance(body, dict) and body.get("status") == "ok":
            return {"ok": True, "status": "ok", "detail": "ok"}
        message = extract_error_message(body) or f"HTTP {status}"
        return {"ok": False, "status": "unhealthy", "detail": message}

    async def list_models(self) -> list[dict[str, Any]]:
        status, body = await self.get_json("/v1/models")
        if status != 200 or not isinstance(body, dict):
            raise RuntimeError(f"Model listing failed (HTTP {status})")
        data = body.get("data")
        return [item for item in data if isinstance(item, dict)] if isinstance(data, list) else []

    async def props(self) -> dict[str, Any] | None:
        try:
            status, body = await self.get_json("/props", timeout=5.0)
        except httpx.HTTPError:
            return None
        return body if status == 200 and isinstance(body, dict) else None

    async def tokenize_ids(self, content: str) -> list[int] | None:
        """Return token IDs for ``content`` via /tokenize, or None when unavailable."""
        try:
            async with self._new_client() as client:
                response = await client.post(
                    "/tokenize", json={"content": content}, headers=self._headers(), timeout=8.0
                )
            if response.status_code != 200:
                return None
            body = response.json()
            tokens = body.get("tokens") if isinstance(body, dict) else None
            if not isinstance(tokens, list):
                return None
            ids: list[int] = []
            for item in tokens:
                if isinstance(item, bool):
                    return None
                if isinstance(item, int):
                    ids.append(item)
                elif isinstance(item, dict) and isinstance(item.get("id"), int) and not isinstance(item.get("id"), bool):
                    ids.append(int(item["id"]))
                else:
                    return None
            return ids
        except (httpx.HTTPError, ValueError):
            return None

    async def tokenize(self, content: str) -> int | None:
        """Return the prompt token count via /tokenize, or None when unavailable."""
        ids = await self.tokenize_ids(content)
        return len(ids) if ids is not None else None

    # ---- streaming generation ------------------------------------------------------

    def build_payload(
        self,
        *,
        mode: str,
        model: str,
        params: GenerationParams,
        messages: list[dict[str, str]] | None = None,
        prompt: str | None = None,
        logprobs: bool | int | None = None,
        top_logprobs: int | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model or "local-model",
            "stream": True,
        }
        payload.update(params.to_request_fields())
        if mode == "completion":
            payload["prompt"] = prompt or ""
        else:
            payload["messages"] = messages or []
        # Probability fields are opt-in so normal chat/playground requests stay
        # identical and do not trigger server-side logprob work.
        if logprobs is not None:
            payload["logprobs"] = logprobs
        if top_logprobs is not None:
            payload["top_logprobs"] = int(top_logprobs)
        return payload

    async def stream_generation(
        self,
        *,
        mode: str,
        model: str,
        params: GenerationParams,
        messages: list[dict[str, str]] | None = None,
        prompt: str | None = None,
        cancel_event: threading.Event | None = None,
        logprobs: bool | int | None = None,
        top_logprobs: int | None = None,
    ) -> AsyncIterator[StreamEvent]:
        """Yield StreamEvents until [DONE], an error, or cancellation."""
        path = "/v1/completions" if mode == "completion" else "/v1/chat/completions"
        payload = self.build_payload(
            mode=mode, model=model, params=params, messages=messages, prompt=prompt,
            logprobs=logprobs, top_logprobs=top_logprobs,
        )
        headers = self._headers()
        headers["Accept"] = "text/event-stream"
        headers["Content-Type"] = "application/json"
        acc = SSEAccumulator()
        try:
            async with self._new_client() as client:
                async with client.stream(
                    "POST", path, json=payload, headers=headers, timeout=self._timeout()
                ) as response:
                    if response.status_code != 200:
                        raw = await response.aread()
                        message = _http_error_text(response.status_code, raw)
                        yield StreamEvent("error", text=message)
                        yield StreamEvent("done")
                        return
                    async for line in response.aiter_lines():
                        if cancel_event is not None and cancel_event.is_set():
                            return
                        for raw in acc.feed(line):
                            for event in parse_stream_payload(raw, mode):
                                yield event
                                if event.type == "done":
                                    return
                    for raw in acc.flush():
                        for event in parse_stream_payload(raw, mode):
                            yield event
                            if event.type == "done":
                                return
        except httpx.ConnectError:
            yield StreamEvent(
                "error",
                text=f"Could not connect to the inference server at {self.base_url}. Is it still running?",
            )
            yield StreamEvent("done")
        except httpx.ReadTimeout:
            yield StreamEvent(
                "error",
                text="The inference server stopped responding (read timeout). The request may be too large for the context.",
            )
            yield StreamEvent("done")
        except httpx.RemoteProtocolError:
            yield StreamEvent(
                "error",
                text="The server closed the connection before the response was complete. "
                "The request may exceed the model's context window, or the server may have crashed.",
            )
            yield StreamEvent("done")
        except httpx.HTTPError as exc:
            yield StreamEvent("error", text=f"Network error while generating: {exc}")
            yield StreamEvent("done")


def _http_error_text(status_code: int, raw: bytes) -> str:
    text = raw.decode("utf-8", errors="replace").strip()
    message = ""
    if text:
        try:
            import json

            body = json.loads(text)
            message = extract_error_message(body)
            if not message and isinstance(body, dict):
                # llama.cpp /v1/chat/completions errors are often {"error": {...}}
                err = body.get("error")
                if isinstance(err, dict):
                    message = str(err.get("message") or err.get("type") or "")
        except ValueError:
            message = text[:400]
    if not message:
        message = f"The server rejected the request (HTTP {status_code})."
    return message
