"""Exercises the router-native /router/* endpoints (router/app.py) --
status/requests/metrics/live-stream -- built for the Phase 4 dashboard.
Reuses the same app_client fixture as tests/test_app.py.
"""
from __future__ import annotations

import json

from tests.test_app import app_client  # noqa: F401 -- reused fixture


def test_router_status_reports_loaded_models_and_gpus(app_client):
    client, backend, pm, telemetry = app_client
    client.post("/api/chat", json={"model": "narrator", "messages": [], "stream": False})

    resp = client.get("/router/status")

    assert resp.status_code == 200
    body = resp.json()
    assert body["models"][0]["model"] == "narrator"
    assert body["models"][0]["always_on"] is False
    names = {g["name"] for g in body["gpus"]}
    assert "Tesla P4" in names
    assert len(body["gpus"]) == 3


def test_router_status_with_nothing_loaded_reports_no_models(app_client):
    client, backend, pm, telemetry = app_client

    resp = client.get("/router/status")

    assert resp.json()["models"] == []


def test_router_requests_lists_recent_requests_most_recent_first(app_client):
    client, backend, pm, telemetry = app_client
    client.post("/api/chat", json={"model": "narrator", "messages": [], "stream": False})
    client.post("/api/embeddings", json={"model": "embed", "prompt": "hi"})

    resp = client.get("/router/requests")

    assert resp.status_code == 200
    kinds = [r["kind"] for r in resp.json()["requests"]]
    assert kinds == ["embeddings", "chat"]


def test_router_requests_respects_limit(app_client):
    client, backend, pm, telemetry = app_client
    for _ in range(3):
        client.post("/api/embeddings", json={"model": "embed", "prompt": "hi"})

    resp = client.get("/router/requests?limit=2")

    assert len(resp.json()["requests"]) == 2


def test_router_requests_clear_empties_the_dashboard_history(app_client):
    client, backend, pm, telemetry = app_client
    client.post("/api/embeddings", json={"model": "embed", "prompt": "hi"})
    client.post("/api/embeddings", json={"model": "embed", "prompt": "hi"})

    resp = client.post("/router/requests/clear")

    assert resp.status_code == 200
    assert resp.json() == {"cleared": 2}
    assert client.get("/router/requests").json()["requests"] == []


def test_router_requests_clear_on_empty_history_is_a_harmless_noop(app_client):
    client, backend, pm, telemetry = app_client

    resp = client.post("/router/requests/clear")

    assert resp.status_code == 200
    assert resp.json() == {"cleared": 0}


def test_router_request_detail_includes_chunks_and_prompt(app_client):
    client, backend, pm, telemetry = app_client
    backend.stream_chunks = ['data: {"choices":[{"delta":{"content":"hi"},"finish_reason":"stop"}]}']
    client.post("/api/chat", json={"model": "narrator", "messages": [{"role": "user", "content": "hello"}]})
    req_id = telemetry.list_requests()[0]["id"]

    resp = client.get(f"/router/requests/{req_id}")

    assert resp.status_code == 200
    body = resp.json()
    assert body["prompt"] == [{"role": "user", "content": "hello"}]
    assert [c["text"] for c in body["chunks"]] == ["hi"]


def test_router_request_detail_unknown_id_returns_404(app_client):
    client, backend, pm, telemetry = app_client

    resp = client.get("/router/requests/req_nonexistent")

    assert resp.status_code == 404
    assert "req_nonexistent" in resp.json()["error"]


def test_router_request_stream_replays_finished_request(app_client):
    client, backend, pm, telemetry = app_client
    backend.stream_chunks = [
        'data: {"choices":[{"delta":{"content":"hi"}, "finish_reason":null}]}',
        'data: {"choices":[{"delta":{}, "finish_reason":"stop"}]}',
    ]
    client.post("/api/chat", json={"model": "narrator", "messages": []})
    req_id = telemetry.list_requests()[0]["id"]

    resp = client.get(f"/router/requests/{req_id}/stream")

    assert resp.status_code == 200
    events = [json.loads(l[len("data: "):]) for l in resp.text.strip().splitlines() if l.startswith("data: ")]
    assert [e["type"] for e in events] == ["chunk", "chunk", "done"]
    assert events[-1]["status"] == "done"


def test_router_request_stream_unknown_id_returns_404(app_client):
    client, backend, pm, telemetry = app_client

    resp = client.get("/router/requests/req_nonexistent/stream")

    assert resp.status_code == 404


def test_router_metrics_is_prometheus_text(app_client):
    client, backend, pm, telemetry = app_client
    client.post("/api/embeddings", json={"model": "embed", "prompt": "hi"})

    resp = client.get("/router/metrics")

    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/plain")
    assert "ollama_o_llama_requests_total 1" in resp.text
    assert "ollama_o_llama_requests_done 1" in resp.text
