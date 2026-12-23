"""Exercises the full Ollama-shaped HTTP surface (router/app.py) against
fakes for both the process manager's spawner/health-checker and the chat
backend -- no llama.cpp installed, no real subprocess, no real network
call. Per the original plan's standing constraints, real end-to-end verification
against an actual llama-server happens later, once it's installed.
"""
from __future__ import annotations

import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from router.app import create_app
from router.backend import BackendError
from router.process_manager import ProcessManager
from router.telemetry import Telemetry


@pytest.fixture
def app_client(router_config, spawner, health_checker, clock, chat_backend, gpu_status):
    pm = ProcessManager(
        config=router_config,
        spawner=spawner,
        health_checker=health_checker,
        clock=clock,
        health_poll_interval=0,
    )
    telemetry = Telemetry(clock=clock)
    app = create_app(
        process_manager=pm,
        backend=chat_backend,
        router_config=router_config,
        telemetry=telemetry,
        gpu_status=gpu_status,
        # No dashboard mount in the plain API tests -- keeps them
        # hermetic and independent of dashboard/index.html's presence.
        # tests/test_dashboard.py exercises the mount itself.
        dashboard_dir=None,
    )
    client = TestClient(app)
    return client, chat_backend, pm, telemetry


def test_tags_lists_declared_models(app_client):
    client, backend, pm, telemetry = app_client

    resp = client.get("/api/tags")

    assert resp.status_code == 200
    names = {m["name"] for m in resp.json()["models"]}
    assert names == {"narrator", "embed"}


def test_v1_models_lists_only_running_models_in_openai_shape(app_client):
    client, backend, pm, telemetry = app_client

    assert client.get("/v1/models").json()["data"] == []
    client.post("/api/chat", json={"model": "narrator", "messages": [{"role": "user", "content": "hi"}], "stream": False})
    resp = client.get("/v1/models")

    assert resp.status_code == 200
    body = resp.json()
    assert body["object"] == "list"
    assert {m["id"] for m in body["data"]} == {"narrator"}  # embed is declared but not loaded
    assert all(m["object"] == "model" and isinstance(m["created"], int) and m["owned_by"] for m in body["data"])


def test_v1_model_by_id_and_unknown_id(app_client):
    client, backend, pm, telemetry = app_client
    client.post("/api/chat", json={"model": "narrator", "messages": [{"role": "user", "content": "hi"}], "stream": False})

    ok = client.get("/v1/models/narrator")
    assert ok.status_code == 200 and ok.json()["id"] == "narrator" and ok.json()["object"] == "model"

    assert client.get("/v1/models/embed").status_code == 404  # declared but not loaded
    missing = client.get("/v1/models/nope")
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == 404


def test_chat_non_stream_spawns_model_and_returns_ollama_shape(app_client):
    client, backend, pm, telemetry = app_client
    backend.chat_response = {"choices": [{"message": {"content": "hello there"}}]}

    resp = client.post(
        "/api/chat",
        json={
            "model": "narrator",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": False,
            "options": {"temperature": 0.5},
        },
    )

    assert resp.status_code == 200
    body = resp.json()
    assert body["message"]["content"] == "hello there"
    assert body["message"]["role"] == "assistant"
    assert body["done"] is True
    assert pm.get_loaded("narrator") is not None

    base_url, payload = backend.chat_calls[0]
    assert base_url == "http://127.0.0.1:18001"
    assert payload["temperature"] == 0.5
    assert payload["stream"] is False
    assert "options" not in payload

    recorded = telemetry.list_requests()
    assert len(recorded) == 1
    assert recorded[0]["model"] == "narrator"
    assert recorded[0]["kind"] == "chat"
    assert recorded[0]["status"] == "done"


def test_chat_stream_returns_ndjson_lines_and_stops_at_finish_reason(app_client):
    client, backend, pm, telemetry = app_client
    backend.stream_chunks = [
        'data: {"choices":[{"delta":{"content":"Hel"},"finish_reason":null}]}',
        'data: {"choices":[{"delta":{"content":"lo"},"finish_reason":null}]}',
        'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}',
        "data: [DONE]",
    ]

    resp = client.post(
        "/api/chat",
        json={"model": "narrator", "messages": [{"role": "user", "content": "hi"}]},
    )

    assert resp.status_code == 200
    lines = [json.loads(l) for l in resp.text.strip().splitlines()]
    # Exactly 3 lines: the loop breaks as soon as it hits the
    # finish_reason chunk, never processing the trailing [DONE] line.
    assert len(lines) == 3
    assert [l["message"]["content"] for l in lines] == ["Hel", "lo", ""]
    assert [l["done"] for l in lines] == [False, False, True]
    assert all(l["model"] == "narrator" for l in lines)

    detail = telemetry.get_request(telemetry.list_requests()[0]["id"])
    assert [c["text"] for c in detail["chunks"]] == ["Hel", "lo", ""]
    assert detail["status"] == "done"


async def test_chat_stream_client_disconnect_does_not_leave_telemetry_stuck_running(app_client):
    # Regression test for a bug found during real end-to-end testing
    # against llama.cpp: `curl ... | head -20` on a real streaming
    # request left its telemetry record permanently at status="running"
    # -- Starlette cancels the generator on client disconnect via
    # asyncio.CancelledError, which `except Exception` does not catch.
    # TestClient's plain .post() can't reproduce a mid-stream disconnect
    # (it always reads the full body), so this drives the ASGI app
    # directly through httpx with a real inter-chunk delay to disconnect
    # partway through, the same way the real bug was triggered.
    client, backend, pm, telemetry = app_client
    backend.stream_chunks = [
        'data: {"choices":[{"delta":{"content":"a"},"finish_reason":null}]}',
        'data: {"choices":[{"delta":{"content":"b"},"finish_reason":null}]}',
        'data: {"choices":[{"delta":{"content":"c"},"finish_reason":null}]}',
        'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}',
    ]
    backend.stream_delay = 0.05  # a real await window between chunks to disconnect into

    # httpx's in-process ASGITransport doesn't synthesize a real
    # http.disconnect just because the client stops reading (there's no
    # real TCP socket to close) -- simply breaking out of an
    # `async with ... stream(...)` block, as a real disconnecting client
    # would look like from the outside, was tried first and did NOT
    # reproduce the bug (the generator ran to completion regardless,
    # `status` came back "done"). What *does* reproduce it: cancelling
    # the task actually awaiting the response, which is what Starlette
    # itself does server-side the moment it detects a real client gone --
    # this drives the same code path the real bug went through.
    transport = httpx.ASGITransport(app=client.app)

    async def partial_read():
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as async_client:
            async with async_client.stream("POST", "/api/chat", json={"model": "narrator", "messages": []}) as resp:
                async for _line in resp.aiter_lines():
                    pass  # read to completion inside the task; the task itself gets cancelled below

    task = asyncio.create_task(partial_read())
    await asyncio.sleep(0.08)  # let the first chunk or two arrive
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    await asyncio.sleep(0.1)  # let the cancelled generator's except-block actually run

    recorded = telemetry.list_requests()
    assert recorded[0]["status"] == "error"
    detail = telemetry.get_request(recorded[0]["id"])
    assert "disconnect" in detail["error"]


def test_chat_defaults_to_streaming_when_stream_key_absent(app_client):
    client, backend, pm, telemetry = app_client
    backend.stream_chunks = ['data: {"choices":[{"delta":{"content":"hi"},"finish_reason":"stop"}]}']

    resp = client.post("/api/chat", json={"model": "narrator", "messages": []})

    assert resp.headers["content-type"].startswith("application/x-ndjson")
    _, payload = backend.chat_calls[0]
    assert payload["stream"] is True


def test_chat_unknown_model_returns_ollama_shaped_404_and_spawns_nothing(app_client):
    client, backend, pm, telemetry = app_client

    resp = client.post("/api/chat", json={"model": "nope", "messages": []})

    assert resp.status_code == 404
    assert "nope" in resp.json()["error"]
    assert backend.chat_calls == []

    recorded = telemetry.list_requests()
    assert recorded[0]["status"] == "error"


def test_generate_preloads_model_without_calling_backend(app_client):
    client, backend, pm, telemetry = app_client

    resp = client.post("/api/generate", json={"model": "embed", "prompt": "", "stream": False})

    assert resp.status_code == 200
    body = resp.json()
    assert body["done"] is True
    assert body["response"] == ""
    assert pm.get_loaded("embed") is not None
    assert backend.chat_calls == []


def test_generate_with_a_real_prompt_reaches_the_backend_and_returns_real_content(app_client):
    # A non-empty prompt must reach the backend, not just preload the model.
    client, backend, pm, telemetry = app_client
    backend.chat_response = {"choices": [{"message": {"content": "## LOCATIONS\n- Tower"}, "finish_reason": "stop"}]}

    resp = client.post(
        "/api/generate",
        json={"model": "narrator", "prompt": "Extract locations.", "options": {"temperature": 0.1}, "stream": False},
    )

    assert resp.status_code == 200
    body = resp.json()
    assert body["done"] is True
    assert body["response"] == "## LOCATIONS\n- Tower"
    assert len(backend.chat_calls) == 1
    base_url, payload = backend.chat_calls[0]
    assert payload["messages"] == [{"role": "user", "content": "Extract locations."}]
    assert payload["temperature"] == 0.1


def test_generate_with_a_real_prompt_records_real_telemetry(app_client):
    client, backend, pm, telemetry = app_client
    backend.chat_response = {"choices": [{"message": {"content": "hello"}, "finish_reason": "stop"}]}

    client.post("/api/generate", json={"model": "narrator", "prompt": "hi", "stream": False})

    recorded = telemetry.list_requests()
    assert recorded[0]["status"] == "done"
    assert recorded[0]["kind"] == "generate"


def test_generate_unknown_model_with_a_real_prompt_still_404s_without_calling_backend(app_client):
    client, backend, pm, telemetry = app_client

    resp = client.post("/api/generate", json={"model": "nope", "prompt": "hi"})

    assert resp.status_code == 404
    assert backend.chat_calls == []
    assert backend.chat_calls == []


def test_embeddings_translates_request_and_response(app_client):
    client, backend, pm, telemetry = app_client
    backend.embeddings_response = {"data": [{"embedding": [0.1, 0.2, 0.3]}]}

    resp = client.post("/api/embeddings", json={"model": "embed", "prompt": "hello"})

    assert resp.status_code == 200
    assert resp.json() == {"embedding": [0.1, 0.2, 0.3]}
    base_url, payload = backend.embeddings_calls[0]
    assert base_url == "http://127.0.0.1:18002"
    assert payload == {"model": "embed", "input": "hello"}


def test_embeddings_unknown_model_returns_404(app_client):
    client, backend, pm, telemetry = app_client

    resp = client.post("/api/embeddings", json={"model": "nope", "prompt": "x"})

    assert resp.status_code == 404
    assert backend.embeddings_calls == []


def test_pull_returns_not_supported_but_valid_ndjson(app_client):
    client, backend, pm, telemetry = app_client

    resp = client.post("/api/pull", json={"model": "some/new-model"})

    assert resp.status_code == 200
    line = json.loads(resp.text.strip())
    assert line["status"] == "error"
    assert "some/new-model" in line["error"]
    # Never spawns anything -- pulling is not "load a model", it's "I
    # don't have this GGUF at all".
    assert pm.loaded_models() == []


class TestBackendErrorBecomesOllamaHttpError:
    """A BackendError (llama-server rejecting a request, e.g. a context overflow) must reach the caller with its real
    message and status code on non-streaming endpoints, not as a bare 500.
    """

    def test_generate_surfaces_the_real_status_and_message(self, app_client):
        client, backend, pm, telemetry = app_client
        backend.chat_error = BackendError(
            400, "llama-server 400: request (19868 tokens) exceeds the available context size (16384 tokens)"
        )

        resp = client.post("/api/generate", json={"model": "narrator", "prompt": "hi", "stream": False})

        assert resp.status_code == 400
        assert "exceeds the available context size" in resp.json()["error"]

    def test_generate_records_error_telemetry_even_though_it_now_also_400s(self, app_client):
        client, backend, pm, telemetry = app_client
        backend.chat_error = BackendError(400, "llama-server 400: too big")

        client.post("/api/generate", json={"model": "narrator", "prompt": "hi", "stream": False})

        recorded = telemetry.list_requests()
        assert recorded[0]["status"] == "error"
        detail = telemetry.get_request(recorded[0]["id"])
        assert "too big" in detail["error"]

    def test_chat_non_stream_surfaces_the_real_status_and_message(self, app_client):
        client, backend, pm, telemetry = app_client
        backend.chat_error = BackendError(503, "llama-server 503: loading model, try again")

        resp = client.post(
            "/api/chat",
            json={"model": "narrator", "messages": [{"role": "user", "content": "hi"}], "stream": False},
        )

        assert resp.status_code == 503
        assert "loading model" in resp.json()["error"]

    def test_embeddings_surfaces_the_real_status_and_message(self, app_client):
        client, backend, pm, telemetry = app_client
        backend.embeddings_error = BackendError(400, "llama-server 400: bad embeddings request")

        resp = client.post("/api/embeddings", json={"model": "embed", "prompt": "hi"})

        assert resp.status_code == 400
        assert "bad embeddings request" in resp.json()["error"]

    def test_a_non_backend_error_still_becomes_a_plain_500(self, app_client):
        # Only BackendError gets this special conversion -- an unrelated
        # bug in the translation layer or elsewhere must still surface as
        # FastAPI's ordinary unhandled-exception 500, not be swallowed or
        # mis-reported as some arbitrary status code. TestClient's
        # default raise_server_exceptions=True re-raises an unhandled
        # exception into the TEST itself (matching what every other test
        # in this file already relies on implicitly by never hitting
        # one) rather than returning a 500 response -- a real, un-test-
        # client'd caller still gets FastAPI's ordinary 500 response.
        client, backend, pm, telemetry = app_client
        backend.chat_error = ValueError("something unrelated broke")

        with pytest.raises(ValueError, match="something unrelated broke"):
            client.post("/api/generate", json={"model": "narrator", "prompt": "hi", "stream": False})


def test_api_show_reports_context_size(app_client, router_config):
    client, backend, pm, telemetry = app_client

    resp = client.post("/api/show", json={"model": "narrator"})

    assert resp.status_code == 200
    info = resp.json()["model_info"]
    assert info["ollama-o-llama.context_length"] == router_config.models["narrator"].ctx_size
    assert client.post("/api/show", json={"name": "narrator"}).status_code == 200
    assert client.post("/api/show", json={"model": "nope"}).status_code == 404
    assert client.post("/api/show", json={}).status_code == 404


def test_api_show_alias_group_and_embedding(app_client, router_config):
    client, backend, pm, telemetry = app_client
    narrator = router_config.models["narrator"].ctx_size
    embed = router_config.models["embed"].ctx_size

    router_config.aliases["story"] = "narrator"
    assert client.post("/api/show", json={"model": "story"}).json()["model_info"]["ollama-o-llama.context_length"] == narrator

    router_config.groups["both"] = ["narrator", "embed"]
    grouped = client.post("/api/show", json={"model": "both"}).json()
    assert grouped["model_info"]["ollama-o-llama.context_length"] == min(narrator, embed)

    assert "embedding" in client.post("/api/show", json={"model": "embed"}).json()["capabilities"]
    assert "completion" in client.post("/api/show", json={"model": "narrator"}).json()["capabilities"]
    # not JSON at all -> a clean 404, not a 500
    assert client.post("/api/show", content=b"garbage").status_code == 404


def test_router_logs_usage_and_purge_endpoints(tmp_path, router_config, spawner, health_checker, clock, chat_backend, gpu_status):
    log = tmp_path / "telemetry.jsonl"
    log.write_text('{"a": 1}\n' * 50)
    (tmp_path / "telemetry.jsonl.1").write_text('{"b": 2}\n' * 50)
    telemetry = Telemetry(clock=clock, jsonl_path=log)
    pm = ProcessManager(config=router_config, spawner=spawner, health_checker=health_checker, clock=clock, health_poll_interval=0)
    app = create_app(process_manager=pm, backend=chat_backend, router_config=router_config, telemetry=telemetry,
                     gpu_status=gpu_status, dashboard_dir=None)
    client = TestClient(app)

    usage = client.get("/router/logs").json()
    assert [f["name"] for f in usage["files"]] == ["telemetry.jsonl", "telemetry.jsonl.1"] and usage["total_bytes"] == 900

    done = client.post("/router/logs/purge").json()
    assert done == {"deleted_files": 2, "freed_bytes": 900}
    assert not (tmp_path / "telemetry.jsonl.1").exists() and log.read_text() == ""

    from starlette.requests import Request
    fake = Request({"type": "http", "client": ("192.0.2.50", 1), "headers": [], "method": "POST", "path": "/"})
    from router.app import OllamaHTTPError
    # no config admin guard installed (raw_path None): another machine is refused
    app.state.admin_require = None
    with pytest.raises(OllamaHTTPError):
        for route in app.routes:
            if getattr(route, "path", "") == "/router/logs/purge":
                import asyncio as _a
                _a.run(route.endpoint(fake))
