"""The HTTP client that talks to a backing llama-server instance's
OpenAI-compatible routes (/v1/chat/completions, /v1/embeddings).

Injected into router/app.py as a ChatBackend protocol, same pattern as
process_manager.py's ProcessSpawner/HealthChecker, so router/app.py is
fully unit-testable with a fake. HttpChatBackend is the real
implementation -- tests/test_backend.py exercises it directly against an
httpx.MockTransport (no real llama-server needed for the request/response
shape or the BackendError path), and it's confirmed working against real
llama-server processes in production.
"""
from __future__ import annotations

import json
from typing import Any, AsyncIterator, Protocol

import httpx


class BackendError(RuntimeError):
    """A non-2xx response from llama-server, carrying its real error message (for example a context overflow) and its
    status code, so callers can pass both on instead of a bare 500.
    """

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


def _extract_error_message(status_code: int, body: bytes) -> str:
    """llama-server's own error body is `{"error": {"message": "...",
    "type": "...", ...}}` -- pull the real `message` out when present,
    falling back to the raw body (truncated) for a response shape that
    doesn't match."""
    try:
        data = json.loads(body)
        message = data.get("error", {}).get("message")
        if message:
            return f"llama-server {status_code}: {message}"
    except (json.JSONDecodeError, AttributeError):
        pass
    text = body.decode("utf-8", errors="replace")[:500]
    return f"llama-server {status_code}: {text}" if text else f"llama-server returned {status_code}"


class ChatBackend(Protocol):
    async def chat_completions(self, base_url: str, payload: dict[str, Any]) -> dict[str, Any]: ...

    def stream_chat_completions(self, base_url: str, payload: dict[str, Any]) -> AsyncIterator[str]: ...

    async def embeddings(self, base_url: str, payload: dict[str, Any]) -> dict[str, Any]: ...


class HttpChatBackend:
    """Real backend: llama-server's OpenAI-compatible routes over HTTP.

    `transport`, default None (httpx picks its real network transport),
    lets a test inject an `httpx.MockTransport` -- no real llama-server
    needed to exercise the request/response shape or the BackendError
    path, same dependency-injection pattern process_manager.py's
    ProcessSpawner/HealthChecker already use.
    """

    # Long on purpose: a large or slow model can need many minutes to read a long prompt or write a long answer.
    # Non-streaming calls wait for the whole response, so they depend on this most.
    def __init__(self, timeout: float = 1800.0, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self._timeout = timeout
        self._transport = transport

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(timeout=self._timeout, transport=self._transport)

    async def chat_completions(self, base_url: str, payload: dict[str, Any]) -> dict[str, Any]:
        async with self._client() as client:
            resp = await client.post(f"{base_url}/v1/chat/completions", json=payload)
            if resp.is_error:
                raise BackendError(resp.status_code, _extract_error_message(resp.status_code, resp.content))
            return resp.json()

    async def stream_chat_completions(self, base_url: str, payload: dict[str, Any]) -> AsyncIterator[str]:
        async with self._client() as client:
            async with client.stream("POST", f"{base_url}/v1/chat/completions", json=payload) as resp:
                if resp.is_error:
                    body = await resp.aread()
                    raise BackendError(resp.status_code, _extract_error_message(resp.status_code, body))
                async for line in resp.aiter_lines():
                    yield line

    async def embeddings(self, base_url: str, payload: dict[str, Any]) -> dict[str, Any]:
        async with self._client() as client:
            resp = await client.post(f"{base_url}/v1/embeddings", json=payload)
            if resp.is_error:
                raise BackendError(resp.status_code, _extract_error_message(resp.status_code, resp.content))
            return resp.json()
