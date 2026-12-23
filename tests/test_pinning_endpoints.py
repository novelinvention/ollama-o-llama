"""Exercises the model-pinning HTTP surface (router/app.py):
/router/models, and .../{name}/pin|unpin|unload -- plus the app's
lifespan preloading whatever router.yaml marks preload: true at startup.
Reuses the same app_client fixture as tests/test_app.py for the
non-lifespan cases; lifespan itself needs `with TestClient(app) as
client:` (a bare TestClient(app) never runs it), so those cases build
their own app.
"""
from __future__ import annotations

from fastapi.testclient import TestClient

from router.app import create_app
from router.models import ListenConfig, ModelConfig, RouterConfig
from router.process_manager import ProcessManager
from router.telemetry import Telemetry
from tests.test_app import app_client  # noqa: F401 -- reused fixture


def test_router_models_lists_all_configured_models_loaded_or_not(app_client):
    client, backend, pm, telemetry = app_client
    client.post("/api/chat", json={"model": "narrator", "messages": [], "stream": False})

    resp = client.get("/router/models")

    assert resp.status_code == 200
    by_name = {m["model"]: m for m in resp.json()["models"]}
    assert set(by_name) == {"narrator", "embed"}
    assert by_name["narrator"]["loaded"] is True
    assert "base_url" in by_name["narrator"]
    assert by_name["embed"]["loaded"] is False
    assert "base_url" not in by_name["embed"]
    assert by_name["embed"]["pinned"] is True  # always_on in tests/conftest's config
    assert by_name["embed"]["always_on"] is True
    # Both unset (None) in tests/conftest's config -- "not declared",
    # distinct from "" (an explicit CPU-only model). See the dedicated
    # test below for both real values.
    assert by_name["narrator"]["cuda_visible_devices"] is None
    assert by_name["embed"]["cuda_visible_devices"] is None
    # Which real GGUF each role name actually answers to -- the dashboard
    # uses this to show e.g. "import_a = phi-4-Q4_K".
    assert by_name["narrator"]["gguf"] == "/fake/narrator.gguf"
    assert by_name["embed"]["gguf"] == "/fake/embed.gguf"


def test_router_models_reports_cuda_visible_devices_for_gpu_association(spawner, health_checker, clock, chat_backend, gpu_status):
    # The dashboard uses this to color-associate a pinned model with the
    # GPU chip(s) it actually runs on -- a real GPU index (or comma-
    # separated several) vs. "" (the CPU-only sentinel, e.g. a real
    # embed config, distinct from None/"not declared").
    from tests.conftest import make_router_config
    router_config = make_router_config(extra_models={
        "import_a": ModelConfig(name="import_a", gguf="/fake/a.gguf", port=18004, cuda_visible_devices="0"),
        "cpu_model": ModelConfig(name="cpu_model", gguf="/fake/c.gguf", port=18005, cuda_visible_devices=""),
    })
    pm = ProcessManager(config=router_config, spawner=spawner, health_checker=health_checker, clock=clock, health_poll_interval=0)
    telemetry = Telemetry(clock=clock)
    app = create_app(process_manager=pm, backend=chat_backend, router_config=router_config, telemetry=telemetry, gpu_status=gpu_status, dashboard_dir=None)
    client = TestClient(app)

    resp = client.get("/router/models")

    by_name = {m["model"]: m for m in resp.json()["models"]}
    assert by_name["import_a"]["cuda_visible_devices"] == "0"
    assert by_name["cpu_model"]["cuda_visible_devices"] == ""


def test_pin_endpoint_loads_and_protects_a_model(app_client):
    client, backend, pm, telemetry = app_client

    resp = client.post("/router/models/narrator/pin")

    assert resp.status_code == 200
    assert resp.json() == {"model": "narrator", "pinned": True, "loaded": True}
    assert pm.is_pinned("narrator") is True
    assert pm.get_loaded("narrator") is not None


def test_pin_endpoint_unknown_model_returns_404(app_client):
    client, backend, pm, telemetry = app_client

    resp = client.post("/router/models/nonexistent/pin")

    assert resp.status_code == 404
    assert "nonexistent" in resp.json()["error"]
    assert pm.is_pinned("nonexistent") is False


def test_unpin_endpoint_lifts_protection_without_unloading(app_client):
    client, backend, pm, telemetry = app_client
    client.post("/router/models/embed/pin")  # embed is already pinned by default, but be explicit

    resp = client.post("/router/models/embed/unpin")

    assert resp.status_code == 200
    body = resp.json()
    assert body["pinned"] is False
    assert pm.is_pinned("embed") is False


def test_unpin_endpoint_unknown_model_returns_404(app_client):
    client, backend, pm, telemetry = app_client

    resp = client.post("/router/models/nonexistent/unpin")

    assert resp.status_code == 404


def test_unload_endpoint_kills_a_loaded_model_immediately(app_client):
    client, backend, pm, telemetry = app_client
    client.post("/router/models/narrator/pin")  # loads + pins it
    assert pm.get_loaded("narrator") is not None

    resp = client.post("/router/models/narrator/unload")

    assert resp.status_code == 200
    body = resp.json()
    assert body["loaded"] is False
    assert body["was_loaded"] is True
    assert body["pinned"] is True  # unload doesn't change pin state
    assert pm.get_loaded("narrator") is None


def test_unload_endpoint_on_a_model_that_was_never_loaded_reports_was_loaded_false(app_client):
    client, backend, pm, telemetry = app_client

    resp = client.post("/router/models/narrator/unload")

    assert resp.status_code == 200
    assert resp.json()["was_loaded"] is False


def test_unload_endpoint_unknown_model_returns_404(app_client):
    client, backend, pm, telemetry = app_client

    resp = client.post("/router/models/nonexistent/unload")

    assert resp.status_code == 404


# ------------------------------------------------------------------
# Lifespan: startup preload + shutdown. Needs `with TestClient(app) as
# client:` -- a bare TestClient(app) (used everywhere else in this repo's
# tests, deliberately, to stay hermetic and fast) never runs it.
# ------------------------------------------------------------------

def _build_app_and_pm(spawner, health_checker, clock, chat_backend, gpu_status, preload_narrator=True):
    config = RouterConfig(
        listen=ListenConfig(port=11435),
        models={
            "narrator": ModelConfig(name="narrator", gguf="/fake/narrator.gguf", port=18001, preload=preload_narrator),
            "embed": ModelConfig(name="embed", gguf="/fake/embed.gguf", port=18002, embedding=True, always_on=True),
        },
        llama_server_bin="/fake/llama-server",
    )
    pm = ProcessManager(config=config, spawner=spawner, health_checker=health_checker, clock=clock, health_poll_interval=0)
    app = create_app(
        process_manager=pm,
        backend=chat_backend,
        router_config=config,
        telemetry=Telemetry(clock=clock),
        gpu_status=gpu_status,
        dashboard_dir=None,
    )
    return app, pm


def test_lifespan_preloads_configured_model_at_startup(spawner, health_checker, clock, chat_backend, gpu_status):
    app, pm = _build_app_and_pm(spawner, health_checker, clock, chat_backend, gpu_status, preload_narrator=True)

    with TestClient(app) as client:
        resp = client.get("/router/models")
        by_name = {m["model"]: m for m in resp.json()["models"]}
        assert by_name["narrator"]["loaded"] is True
        assert by_name["narrator"]["pinned"] is True
        assert pm.loaded_models() == ["narrator"]


def test_lifespan_preloads_nothing_when_no_model_is_marked_preload(spawner, health_checker, clock, chat_backend, gpu_status):
    app, pm = _build_app_and_pm(spawner, health_checker, clock, chat_backend, gpu_status, preload_narrator=False)

    with TestClient(app) as client:
        resp = client.get("/router/models")
        by_name = {m["model"]: m for m in resp.json()["models"]}
        assert by_name["narrator"]["loaded"] is False


def test_lifespan_shutdown_kills_the_preloaded_process(spawner, health_checker, clock, chat_backend, gpu_status):
    app, pm = _build_app_and_pm(spawner, health_checker, clock, chat_backend, gpu_status, preload_narrator=True)

    with TestClient(app):
        handle = pm.get_loaded("narrator")
        assert handle is not None

    # Outside the `with` block, the lifespan's teardown (process_manager
    # .shutdown()) has already run.
    assert not handle.is_alive()
