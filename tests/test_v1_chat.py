"""Exercises POST /v1/chat/completions (router/app.py) -- the OpenAI-
compatible surface added for a client that only knows that shape (e.g.
OpenCode), not Ollama's /api/chat. Reuses tests/test_app.py's app_client
fixture; conventions mirror test_app.py's own /api/chat tests, adjusted
for the different request/response shape (OpenAI's, not Ollama's) this
route deliberately keeps as a near-total passthrough.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from router.app import create_app
from router.process_manager import ProcessManager
from router.telemetry import Telemetry
from tests.conftest import make_router_config
from tests.test_app import app_client  # noqa: F401 -- reused fixture


def test_non_stream_returns_raw_openai_shape_unchanged(app_client):
    client, backend, pm, telemetry = app_client
    backend.chat_response = {"choices": [{"message": {"content": "hello there"}}]}

    resp = client.post(
        "/v1/chat/completions",
        json={"model": "narrator", "messages": [{"role": "user", "content": "hi"}]},
    )

    assert resp.status_code == 200
    # Passthrough, not reshaping -- llama-server's own OpenAI-shaped
    # response comes back exactly as it was given, unlike /api/chat's
    # Ollama-shaped translation of the same backend response.
    assert resp.json() == {"choices": [{"message": {"content": "hello there"}}]}
    assert pm.get_loaded("narrator") is not None


def test_non_stream_forwards_the_openai_payload_as_is(app_client):
    client, backend, pm, telemetry = app_client

    client.post(
        "/v1/chat/completions",
        json={"model": "narrator", "messages": [{"role": "user", "content": "hi"}], "temperature": 0.5},
    )

    base_url, payload = backend.chat_calls[0]
    # No reshaping on the way in either -- the client's own OpenAI-shaped
    # body reaches the backend exactly as sent (unlike /api/chat, which
    # rebuilds it from Ollama's nested `options` shape).
    assert payload == {"model": "narrator", "messages": [{"role": "user", "content": "hi"}], "temperature": 0.5}


def test_defaults_to_non_streaming_unlike_ollama_chat(app_client):
    # OpenAI's own default is stream=False -- opposite of /api/chat's
    # Ollama-matching default of True. Absence of "stream" must not
    # accidentally trigger streaming behavior here.
    client, backend, pm, telemetry = app_client
    backend.chat_response = {"choices": [{"message": {"content": "hi"}}]}

    resp = client.post("/v1/chat/completions", json={"model": "narrator", "messages": []})

    assert resp.status_code == 200
    assert resp.json() == {"choices": [{"message": {"content": "hi"}}]}


def test_stream_forwards_raw_sse_lines_unchanged(app_client):
    client, backend, pm, telemetry = app_client
    backend.stream_chunks = [
        'data: {"choices":[{"delta":{"content":"Hel"},"finish_reason":null}]}',
        'data: {"choices":[{"delta":{"content":"lo"},"finish_reason":null}]}',
        'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}',
        "data: [DONE]",
    ]

    resp = client.post(
        "/v1/chat/completions",
        json={"model": "narrator", "messages": [{"role": "user", "content": "hi"}], "stream": True},
    )

    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    # Real SSE framing (blank-line-separated), and the [DONE] sentinel
    # IS forwarded here -- unlike /api/chat, which stops at the
    # finish_reason chunk and never reaches it (this route has no Ollama
    # "done" field to have already set, so a real OpenAI client needs
    # the actual [DONE] terminator).
    events = [line for line in resp.text.split("\n\n") if line]
    assert events == [
        'data: {"choices":[{"delta":{"content":"Hel"},"finish_reason":null}]}',
        'data: {"choices":[{"delta":{"content":"lo"},"finish_reason":null}]}',
        'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}',
        "data: [DONE]",
    ]

    detail = telemetry.get_request(telemetry.list_requests()[0]["id"])
    assert [c["text"] for c in detail["chunks"]] == ["Hel", "lo", ""]
    assert detail["status"] == "done"


def test_unknown_model_returns_openai_shaped_404(app_client):
    client, backend, pm, telemetry = app_client

    resp = client.post(
        "/v1/chat/completions",
        json={"model": "nonexistent", "messages": []},
    )

    assert resp.status_code == 404
    body = resp.json()
    # OpenAI's own error shape -- {"error": {"message", "type", "code"}}
    # -- not OllamaHTTPError's flat {"error": "string"}, which a real
    # OpenAI-compatible client has no reason to expect.
    assert "nonexistent" in body["error"]["message"]
    assert body["error"]["type"] == "not_found_error"
    assert body["error"]["code"] == 404


def test_backend_error_returns_openai_shaped_error(app_client):
    from router.backend import BackendError

    client, backend, pm, telemetry = app_client
    backend.chat_error = BackendError(400, "context overflow")

    resp = client.post("/v1/chat/completions", json={"model": "narrator", "messages": []})

    assert resp.status_code == 400
    body = resp.json()
    assert "context overflow" in body["error"]["message"]
    assert body["error"]["type"] == "server_error"


def test_alias_resolution_applies_here_too(spawner, health_checker, clock, chat_backend, gpu_status):
    # Same dispatch pipeline as /api/chat (_dispatch_target) -- an alias
    # must resolve the same way on this route too, not bypass it.
    router_config = make_router_config(aliases={"gemma4:e2b": "narrator"})
    pm = ProcessManager(config=router_config, spawner=spawner, health_checker=health_checker, clock=clock, health_poll_interval=0)
    telemetry = Telemetry(clock=clock)
    app = create_app(process_manager=pm, backend=chat_backend, router_config=router_config, telemetry=telemetry, gpu_status=gpu_status, dashboard_dir=None)
    client = TestClient(app)
    chat_backend.chat_response = {"choices": [{"message": {"content": "hi"}}]}

    resp = client.post("/v1/chat/completions", json={"model": "gemma4:e2b", "messages": []})

    assert resp.status_code == 200
    assert pm.get_loaded("narrator") is not None
