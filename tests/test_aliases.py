"""Exercises model-name aliasing end to end through the HTTP layer --
router/app.py resolving an alias (e.g. "gemma4:e2b") to its canonical
model name (e.g. "narrator") before touching process_manager, so a
client can keep using names it already knows without router.yaml's own
internal naming leaking into it. Reuses the app_client fixture from
tests/test_app.py, with an aliased router_config.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from router.app import create_app
from router.process_manager import ProcessManager
from router.telemetry import Telemetry
from tests.conftest import make_router_config


@pytest.fixture
def aliased_app_client(spawner, health_checker, clock, chat_backend, gpu_status):
    router_config = make_router_config(aliases={"gemma4:e2b": "narrator", "nomic-embed-text": "embed"})
    pm = ProcessManager(config=router_config, spawner=spawner, health_checker=health_checker, clock=clock, health_poll_interval=0)
    telemetry = Telemetry(clock=clock)
    app = create_app(
        process_manager=pm,
        backend=chat_backend,
        router_config=router_config,
        telemetry=telemetry,
        gpu_status=gpu_status,
        dashboard_dir=None,
    )
    client = TestClient(app)
    return client, chat_backend, pm, telemetry, router_config, spawner


def test_chat_with_alias_reaches_the_canonical_models_process(aliased_app_client):
    client, backend, pm, telemetry, router_config, spawner = aliased_app_client

    resp = client.post(
        "/api/chat",
        json={"model": "gemma4:e2b", "messages": [{"role": "user", "content": "hi"}], "stream": False},
    )

    assert resp.status_code == 200
    # Ollama itself echoes back whatever name the caller used -- so does this.
    assert resp.json()["model"] == "gemma4:e2b"
    # But the real work happened against the canonical model/process.
    assert pm.get_loaded("narrator") is not None
    assert pm.get_loaded("gemma4:e2b") is None  # never registered under the alias itself
    base_url, _ = backend.chat_calls[0]
    assert base_url == "http://127.0.0.1:18001"  # narrator's port


def test_alias_and_canonical_name_never_spawn_two_processes(aliased_app_client):
    # The regression this feature exists to avoid: if an alias weren't
    # resolved before reaching ProcessManager, "gemma4:e2b" and
    # "narrator" would look like two different models and both try to
    # bind port 18001.
    client, backend, pm, telemetry, router_config, spawner = aliased_app_client

    client.post("/api/chat", json={"model": "gemma4:e2b", "messages": [], "stream": False})
    client.post("/api/chat", json={"model": "narrator", "messages": [], "stream": False})

    assert pm.loaded_models() == ["narrator"]
    assert len(spawner.calls) == 1  # only ever one real spawn, not one per name used


def test_embeddings_with_alias_reaches_canonical_embed_model(aliased_app_client):
    client, backend, pm, telemetry, router_config, spawner = aliased_app_client
    backend.embeddings_response = {"data": [{"embedding": [0.1, 0.2]}]}

    resp = client.post("/api/embeddings", json={"model": "nomic-embed-text", "prompt": "hello"})

    assert resp.status_code == 200
    assert resp.json() == {"embedding": [0.1, 0.2]}
    assert pm.get_loaded("embed") is not None
    base_url, payload = backend.embeddings_calls[0]
    assert base_url == "http://127.0.0.1:18002"


def test_telemetry_records_the_canonical_name_not_the_alias(aliased_app_client):
    client, backend, pm, telemetry, router_config, spawner = aliased_app_client

    client.post("/api/chat", json={"model": "gemma4:e2b", "messages": [], "stream": False})

    recorded = telemetry.list_requests()
    assert recorded[0]["model"] == "narrator"  # canonical, for dashboard/operator clarity


def test_api_tags_lists_both_canonical_names_and_aliases(aliased_app_client):
    client, backend, pm, telemetry, router_config, spawner = aliased_app_client

    resp = client.get("/api/tags")

    names = {m["name"] for m in resp.json()["models"]}
    assert names == {"narrator", "embed", "gemma4:e2b", "nomic-embed-text"}


def test_router_models_shows_which_aliases_point_at_each_model(aliased_app_client):
    client, backend, pm, telemetry, router_config, spawner = aliased_app_client

    resp = client.get("/router/models")

    by_name = {m["model"]: m for m in resp.json()["models"]}
    assert by_name["narrator"]["aliases"] == ["gemma4:e2b"]
    assert by_name["embed"]["aliases"] == ["nomic-embed-text"]


def test_pin_unpin_unload_accept_an_alias(aliased_app_client):
    client, backend, pm, telemetry, router_config, spawner = aliased_app_client

    resp = client.post("/router/models/gemma4:e2b/pin")
    assert resp.status_code == 200
    assert resp.json()["model"] == "narrator"  # response reports canonical name
    assert pm.is_pinned("narrator") is True

    resp = client.post("/router/models/gemma4:e2b/unpin")
    assert resp.status_code == 200
    assert pm.is_pinned("narrator") is False

    resp = client.post("/router/models/gemma4:e2b/unload")
    assert resp.status_code == 200
    assert resp.json()["was_loaded"] is True
    assert pm.get_loaded("narrator") is None


def test_chat_with_unknown_non_aliased_name_still_404s(aliased_app_client):
    client, backend, pm, telemetry, router_config, spawner = aliased_app_client

    resp = client.post("/api/chat", json={"model": "totally-made-up", "messages": []})

    assert resp.status_code == 404
