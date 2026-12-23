"""Exercises create_app's dashboard static-file mount (Phase 4) -- kept
separate from tests/test_app.py, which deliberately passes
dashboard_dir=None to stay hermetic and independent of dashboard/'s
actual contents.
"""
from __future__ import annotations

from fastapi.testclient import TestClient

from router.app import _DEFAULT_DASHBOARD_DIR, create_app
from router.process_manager import ProcessManager
from router.telemetry import Telemetry


def _build_app(router_config, spawner, health_checker, clock, chat_backend, gpu_status, dashboard_dir):
    pm = ProcessManager(config=router_config, spawner=spawner, health_checker=health_checker, clock=clock, health_poll_interval=0)
    return create_app(
        process_manager=pm,
        backend=chat_backend,
        router_config=router_config,
        telemetry=Telemetry(clock=clock),
        gpu_status=gpu_status,
        dashboard_dir=dashboard_dir,
    )


def test_default_dashboard_dir_points_at_the_real_dashboard_folder():
    assert _DEFAULT_DASHBOARD_DIR.name == "dashboard"
    assert (_DEFAULT_DASHBOARD_DIR / "index.html").is_file()


def test_root_serves_the_real_dashboard_html(router_config, spawner, health_checker, clock, chat_backend, gpu_status):
    app = _build_app(router_config, spawner, health_checker, clock, chat_backend, gpu_status, _DEFAULT_DASHBOARD_DIR)
    client = TestClient(app)

    resp = client.get("/")

    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "ollama-o-llama" in resp.text.lower() or "llama" in resp.text.lower()


def test_dashboard_mount_never_shadows_api_or_router_routes(router_config, spawner, health_checker, clock, chat_backend, gpu_status):
    app = _build_app(router_config, spawner, health_checker, clock, chat_backend, gpu_status, _DEFAULT_DASHBOARD_DIR)
    client = TestClient(app)

    assert client.get("/api/tags").status_code == 200
    assert client.get("/router/status").status_code == 200
    assert client.get("/router/metrics").status_code == 200


def test_custom_dashboard_dir_is_served(tmp_path, router_config, spawner, health_checker, clock, chat_backend, gpu_status):
    (tmp_path / "index.html").write_text("<html><body>custom dashboard</body></html>")
    app = _build_app(router_config, spawner, health_checker, clock, chat_backend, gpu_status, tmp_path)
    client = TestClient(app)

    resp = client.get("/")

    assert resp.status_code == 200
    assert "custom dashboard" in resp.text


def test_missing_dashboard_dir_fails_open_root_404_but_api_still_works(tmp_path, router_config, spawner, health_checker, clock, chat_backend, gpu_status):
    missing = tmp_path / "does-not-exist"
    app = _build_app(router_config, spawner, health_checker, clock, chat_backend, gpu_status, missing)
    client = TestClient(app)

    assert client.get("/").status_code == 404
    assert client.get("/api/tags").status_code == 200
    assert client.get("/router/status").status_code == 200


def test_dashboard_dir_none_disables_mount_entirely(router_config, spawner, health_checker, clock, chat_backend, gpu_status):
    app = _build_app(router_config, spawner, health_checker, clock, chat_backend, gpu_status, None)
    client = TestClient(app)

    assert client.get("/").status_code == 404
    assert client.get("/api/tags").status_code == 200
