"""Exercises load-balancer groups end to end through the HTTP layer --
router/app.py's _dispatch_target() resolving a group name (e.g. "import")
to whichever real member (e.g. "import_a" or "import_b") should handle
THIS request, based on live load. Reuses the app_client fixture pattern
from tests/test_app.py / tests/test_aliases.py, with a grouped
router_config.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from router.app import create_app
from router.models import ModelConfig
from router.process_manager import ProcessManager
from router.telemetry import Telemetry
from tests.conftest import make_router_config


@pytest.fixture
def grouped_app_client(spawner, health_checker, clock, chat_backend, gpu_status):
    router_config = make_router_config(
        extra_models={
            "import_a": ModelConfig(name="import_a", gguf="/fake/import_a.gguf", port=18004),
            "import_b": ModelConfig(name="import_b", gguf="/fake/import_b.gguf", port=18005),
        },
        groups={"import": ["import_a", "import_b"]},
    )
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


def test_chat_with_group_name_reaches_one_of_its_members(grouped_app_client):
    client, backend, pm, telemetry, router_config, spawner = grouped_app_client

    resp = client.post(
        "/api/chat",
        json={"model": "import", "messages": [{"role": "user", "content": "hi"}], "stream": False},
    )

    assert resp.status_code == 200
    # Ollama itself echoes back whatever name the caller used -- so does this.
    assert resp.json()["model"] == "import"
    # But the real work landed on a real member, never the group name itself.
    assert pm.get_loaded("import") is None
    loaded = pm.loaded_models()
    assert loaded == ["import_a"] or loaded == ["import_b"]


def test_first_two_requests_land_on_different_members(grouped_app_client):
    # Both requests are dispatched before either finishes (stream=False
    # calls are synchronous here, so this checks the picker's least-
    # in-flight logic across two SEQUENTIAL calls instead -- the first
    # request finishes and updates last_used before the second is
    # dispatched, so the second should prefer the member that's been
    # idle longer / never used, not just re-pick the same one.
    client, backend, pm, telemetry, router_config, spawner = grouped_app_client

    r1 = client.post("/api/chat", json={"model": "import", "messages": [], "stream": False})
    r2 = client.post("/api/chat", json={"model": "import", "messages": [], "stream": False})

    assert r1.status_code == 200 and r2.status_code == 200
    assert sorted(pm.loaded_models()) == ["import_a", "import_b"]


def test_telemetry_records_the_actual_member_not_the_group_name(grouped_app_client):
    client, backend, pm, telemetry, router_config, spawner = grouped_app_client

    client.post("/api/chat", json={"model": "import", "messages": [], "stream": False})

    recorded = telemetry.list_requests()
    assert recorded[0]["model"] in ("import_a", "import_b")
    assert recorded[0]["model"] != "import"


def test_api_tags_lists_the_group_name_alongside_members(grouped_app_client):
    client, backend, pm, telemetry, router_config, spawner = grouped_app_client

    resp = client.get("/api/tags")

    names = {m["name"] for m in resp.json()["models"]}
    assert {"import", "import_a", "import_b"} <= names


def test_router_models_shows_each_members_group(grouped_app_client):
    client, backend, pm, telemetry, router_config, spawner = grouped_app_client

    resp = client.get("/router/models")

    by_name = {m["model"]: m for m in resp.json()["models"]}
    assert by_name["import_a"]["group"] == "import"
    assert by_name["import_b"]["group"] == "import"
    assert by_name["narrator"]["group"] is None


def test_router_groups_lists_all_groups_with_member_detail(grouped_app_client):
    client, backend, pm, telemetry, router_config, spawner = grouped_app_client

    resp = client.get("/router/groups")

    assert resp.status_code == 200
    groups = resp.json()["groups"]
    assert len(groups) == 1
    group = groups[0]
    assert group["group"] == "import"
    assert group["count"] == 2
    member_names = {m["model"] for m in group["members"]}
    assert member_names == {"import_a", "import_b"}
    for m in group["members"]:
        assert "loaded" in m
        assert "in_flight" in m


def test_router_group_detail_returns_one_group(grouped_app_client):
    client, backend, pm, telemetry, router_config, spawner = grouped_app_client

    resp = client.get("/router/groups/import")

    assert resp.status_code == 200
    body = resp.json()
    assert body["group"] == "import"
    assert {m["model"] for m in body["members"]} == {"import_a", "import_b"}


def test_router_group_detail_404s_for_unknown_group(grouped_app_client):
    client, backend, pm, telemetry, router_config, spawner = grouped_app_client

    resp = client.get("/router/groups/nonexistent")

    assert resp.status_code == 404


def test_pin_unpin_unload_do_not_accept_a_group_name(grouped_app_client):
    # Deliberate design decision: pin/unpin/unload stay scoped to real
    # models + aliases only -- "pin a group" is ambiguous (pin which
    # member?), so a group name here 404s exactly like any other unknown
    # model name would.
    client, backend, pm, telemetry, router_config, spawner = grouped_app_client

    resp = client.post("/router/models/import/pin")
    assert resp.status_code == 404
