"""Tests for HttpChatBackend (router/backend.py), using httpx.MockTransport in place of llama-server. The point is that
llama-server's own error message is kept, not replaced by httpx's generic one.
"""
from __future__ import annotations

import json

import httpx
import pytest

from router.backend import BackendError, HttpChatBackend, _extract_error_message


def _backend(handler) -> HttpChatBackend:
    return HttpChatBackend(transport=httpx.MockTransport(handler))


def test_extract_error_message_pulls_llama_server_error_field():
    # Real body shape, byte-for-byte what llama-server sent for a genuine
    # context-overflow hit on narrator's real gameplay traffic.
    body = json.dumps({
        "error": {
            "code": 400,
            "message": "request (9016 tokens) exceeds the available context size (8192 tokens), try increasing it",
            "type": "exceed_context_size_error",
            "n_prompt_tokens": 9016,
            "n_ctx": 8192,
        }
    }).encode()

    message = _extract_error_message(400, body)

    assert "exceeds the available context size" in message
    assert "400" in message


def test_extract_error_message_falls_back_for_non_json_body():
    message = _extract_error_message(502, b"<html>Bad Gateway</html>")
    assert "502" in message
    assert "Bad Gateway" in message


def test_extract_error_message_falls_back_for_empty_body():
    message = _extract_error_message(500, b"")
    assert "500" in message


@pytest.mark.asyncio
async def test_chat_completions_returns_parsed_json_on_success():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        return httpx.Response(200, json={"choices": [{"message": {"content": "hi"}}]})

    backend = _backend(handler)
    resp = await backend.chat_completions("http://127.0.0.1:18001", {"model": "narrator", "messages": []})

    assert resp["choices"][0]["message"]["content"] == "hi"


@pytest.mark.asyncio
async def test_chat_completions_raises_backend_error_with_real_reason_on_400():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": {"message": "exceeds the available context size"}})

    backend = _backend(handler)

    with pytest.raises(BackendError, match="exceeds the available context size") as excinfo:
        await backend.chat_completions("http://127.0.0.1:18001", {"model": "narrator", "messages": []})
    # router/app.py's non-streaming endpoints re-raise this as an
    # OllamaHTTPError using this SAME status_code -- must be the real
    # one llama-server sent, not guessed or hardcoded.
    assert excinfo.value.status_code == 400


@pytest.mark.asyncio
async def test_stream_chat_completions_yields_lines_on_success():
    def handler(request: httpx.Request) -> httpx.Response:
        lines = b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\ndata: [DONE]\n\n'
        return httpx.Response(200, content=lines)

    backend = _backend(handler)
    lines = [line async for line in backend.stream_chat_completions("http://127.0.0.1:18001", {"model": "narrator"})]

    assert any("hi" in line for line in lines)


@pytest.mark.asyncio
async def test_stream_chat_completions_raises_backend_error_with_real_reason_on_400():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": {"message": "exceeds the available context size"}})

    backend = _backend(handler)

    with pytest.raises(BackendError, match="exceeds the available context size"):
        async for _ in backend.stream_chat_completions("http://127.0.0.1:18001", {"model": "narrator"}):
            pass


@pytest.mark.asyncio
async def test_embeddings_returns_parsed_json_on_success():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/embeddings"
        return httpx.Response(200, json={"data": [{"embedding": [0.1, 0.2]}]})

    backend = _backend(handler)
    resp = await backend.embeddings("http://127.0.0.1:18002", {"model": "embed", "input": "hi"})

    assert resp["data"][0]["embedding"] == [0.1, 0.2]


@pytest.mark.asyncio
async def test_embeddings_raises_backend_error_on_500():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, content=b"internal error")

    backend = _backend(handler)

    with pytest.raises(BackendError, match="500") as excinfo:
        await backend.embeddings("http://127.0.0.1:18002", {"model": "embed", "input": "hi"})
    assert excinfo.value.status_code == 500
