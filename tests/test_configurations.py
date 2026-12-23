"""Configuration switching: router.yaml's `configurations:` +
`active_configuration:` (router/models.py's RouterConfig), the pin/unload
mechanics of ProcessManager.activate_configuration, and the dashboard-
facing HTTP surface (GET /router/configurations, POST
/router/configurations/{name}/activate) in router/app.py. Mirrors
tests/test_models.py's load_router_config style and
tests/test_pinning_endpoints.py's app_client/lifespan style.
"""
from __future__ import annotations

import asyncio
import dataclasses

import pytest
from fastapi.testclient import TestClient

from router.app import create_app
from router.models import ListenConfig, ModelConfig, RouterConfig, load_router_config
from router.process_manager import ProcessManager, ProcessManagerError
from router.telemetry import Telemetry
from tests.conftest import FakeHealthChecker
from tests.test_app import app_client  # noqa: F401 -- reused fixture

BASE_YAML = """
listen:
  port: 11435
models:
  narrator:
    gguf: /fake/narrator.gguf
    port: 18001
  import_a:
    gguf: /fake/phi4.gguf
    port: 18003
  import_b:
    gguf: /fake/phi4.gguf
    port: 18006
  coding:
    gguf: /fake/qwen3-coder.gguf
    port: 18010
    cuda_visible_devices: "0,1"
    tensor_split: "1,1"
  embed:
    gguf: /fake/embed.gguf
    port: 18002
    embedding: true
llama_server_bin: /fake/llama-server
"""


# ------------------------------------------------------------------
# router/models.py: parsing + validation
# ------------------------------------------------------------------

def test_load_router_config_parses_configurations_and_active(tmp_path):
    path = tmp_path / "router.yaml"
    path.write_text(BASE_YAML + """
configurations:
  default: [narrator, import_a, import_b, embed]
  coding: [narrator, coding, embed]
active_configuration: coding
""")

    cfg = load_router_config(path)

    assert cfg.configurations == {
        "default": ["narrator", "import_a", "import_b", "embed"],
        "coding": ["narrator", "coding", "embed"],
    }
    assert cfg.active_configuration == "coding"
    assert cfg.configuration_models("coding") == ["narrator", "coding", "embed"]


def test_load_router_config_defaults_active_configuration_to_literal_default(tmp_path):
    path = tmp_path / "router.yaml"
    path.write_text(BASE_YAML + """
configurations:
  default: [narrator, embed]
  coding: [narrator, coding, embed]
""")

    cfg = load_router_config(path)

    assert cfg.active_configuration == "default"


def test_load_router_config_with_no_configurations_section_is_none(tmp_path):
    path = tmp_path / "router.yaml"
    path.write_text(BASE_YAML)

    cfg = load_router_config(path)

    assert cfg.configurations == {}
    assert cfg.active_configuration is None


def test_load_router_config_requires_explicit_active_configuration_without_a_default(tmp_path):
    path = tmp_path / "router.yaml"
    path.write_text(BASE_YAML + """
configurations:
  coding: [narrator, coding, embed]
  import_only: [narrator, import_a, import_b, embed]
""")

    with pytest.raises(ValueError, match="active_configuration"):
        load_router_config(path)


def test_load_router_config_rejects_active_configuration_not_declared(tmp_path):
    path = tmp_path / "router.yaml"
    path.write_text(BASE_YAML + """
configurations:
  default: [narrator, embed]
active_configuration: nonexistent
""")

    with pytest.raises(ValueError, match="nonexistent"):
        load_router_config(path)


def test_load_router_config_rejects_active_configuration_without_configurations(tmp_path):
    path = tmp_path / "router.yaml"
    path.write_text(BASE_YAML + """
active_configuration: default
""")

    with pytest.raises(ValueError, match="no 'configurations' are declared"):
        load_router_config(path)


def test_load_router_config_rejects_configuration_with_unknown_model(tmp_path):
    path = tmp_path / "router.yaml"
    path.write_text(BASE_YAML + """
configurations:
  default: [narrator, nonexistent_model]
""")

    with pytest.raises(ValueError, match="nonexistent_model"):
        load_router_config(path)


def test_load_router_config_rejects_configuration_with_no_members(tmp_path):
    path = tmp_path / "router.yaml"
    path.write_text(BASE_YAML + """
configurations:
  default: []
""")

    with pytest.raises(ValueError, match="no members"):
        load_router_config(path)


def test_configuration_models_unknown_name_lists_known(tmp_path):
    path = tmp_path / "router.yaml"
    path.write_text(BASE_YAML + """
configurations:
  default: [narrator, embed]
  coding: [narrator, coding, embed]
""")
    cfg = load_router_config(path)

    with pytest.raises(KeyError, match="coding"):
        cfg.configuration_models("nonexistent")


# ------------------------------------------------------------------
# router/process_manager.py: activate_configuration
# ------------------------------------------------------------------

def _config_with_configurations() -> RouterConfig:
    # Built directly rather than via tests/conftest's make_router_config
    # -- that helper doesn't accept configurations/active_configuration.
    return RouterConfig(
        listen=ListenConfig(port=11435),
        models={
            "narrator": ModelConfig(name="narrator", gguf="/fake/narrator.gguf", port=18001, always_on=True),
            "embed": ModelConfig(name="embed", gguf="/fake/embed.gguf", port=18002, embedding=True, always_on=True),
            "import_a": ModelConfig(name="import_a", gguf="/fake/import_a.gguf", port=18003, always_on=True),
            "import_b": ModelConfig(name="import_b", gguf="/fake/import_b.gguf", port=18006, always_on=True),
            "coding": ModelConfig(name="coding", gguf="/fake/coding.gguf", port=18010, cuda_visible_devices="0,1", tensor_split="1,1"),
        },
        llama_server_bin="/fake/llama-server",
        configurations={
            "default": ["narrator", "import_a", "import_b", "embed"],
            "coding": ["narrator", "coding", "embed"],
        },
        active_configuration="default",
    )


@pytest.fixture
def config_with_configurations() -> RouterConfig:
    return _config_with_configurations()


async def test_activate_configuration_loads_every_member(config_with_configurations, spawner, health_checker, clock):
    pm = ProcessManager(config=config_with_configurations, spawner=spawner, health_checker=health_checker, clock=clock, health_poll_interval=0)

    result = await pm.activate_configuration("default")

    assert set(result["models"]) == {"narrator", "import_a", "import_b", "embed"}
    assert pm.loaded_models() and set(pm.loaded_models()) == {"narrator", "import_a", "import_b", "embed"}
    assert pm.active_configuration() == "default"


async def test_activate_configuration_switches_between_configs(config_with_configurations, spawner, health_checker, clock):
    pm = ProcessManager(config=config_with_configurations, spawner=spawner, health_checker=health_checker, clock=clock, health_poll_interval=0)
    await pm.activate_configuration("default")

    result = await pm.activate_configuration("coding")

    # import_a/import_b -- pinned by always_on, and NOT in "coding" --
    # got unpinned and unloaded; narrator/embed (in both) stayed up.
    assert set(result["models"]) == {"narrator", "coding", "embed"}
    assert set(pm.loaded_models()) == {"narrator", "coding", "embed"}
    assert pm.is_pinned("import_a") is False
    assert pm.is_pinned("import_b") is False
    assert pm.get_loaded("import_a") is None
    assert pm.get_loaded("import_b") is None
    assert pm.is_pinned("coding") is True
    assert pm.active_configuration() == "coding"


async def test_activate_configuration_tears_down_a_stray_unpinned_model_too(config_with_configurations, spawner, health_checker, clock):
    # A model loaded by a plain request is never pinned, so a switch must unload every LOADED model, not just the
    # pinned ones, or the new set may not fit.
    pm = ProcessManager(config=config_with_configurations, spawner=spawner, health_checker=health_checker, clock=clock, health_poll_interval=0)
    await pm.activate_configuration("default")
    # Simulates the direct, out-of-band request: ensure_loaded() alone,
    # never through pin()/activate_configuration.
    # (ensure_loaded now refuses this on its own when the GPUs cannot be shared -- see the guard tests at the end of this
    # file -- so the stray load skips that check to keep exercising the sweep.)
    await pm.ensure_loaded("coding", check_conflicts=False)
    assert pm.is_pinned("coding") is False  # confirms it's the unpinned, stray case
    assert pm.get_loaded("coding") is not None

    result = await pm.activate_configuration("default")

    # Re-activating "default" (which never included "coding") must have
    # torn the stray instance down even though it was never pinned.
    assert pm.get_loaded("coding") is None
    assert set(result["models"]) == {"narrator", "import_a", "import_b", "embed"}


async def test_activate_configuration_records_live_progress(config_with_configurations, spawner, health_checker, clock):
    pm = ProcessManager(config=config_with_configurations, spawner=spawner, health_checker=health_checker, clock=clock, health_poll_interval=0)

    assert pm.activation_status() is None  # nothing has run yet

    await pm.activate_configuration("default")

    status = pm.activation_status()
    assert status["configuration"] == "default"
    assert status["status"] == "done"
    assert status["current"] is None
    assert set(status["loaded"]) == {"narrator", "import_a", "import_b", "embed"}
    assert status["error"] is None
    # Elapsed-time-while-loading fields: no longer meaningful once done
    # (nothing is "currently loading"), and the ceiling they're measured
    # against is always reported for the dashboard's progress bar.
    assert status["current_elapsed_seconds"] is None
    assert status["activation_timeout_seconds"] == pm._activation_health_timeout
    # config_with_configurations' models point at fake paths that don't
    # exist on disk -- os.path.getsize() fails and this must degrade to
    # None rather than raise.
    assert status["current_gguf_size_bytes"] is None
    # Internal-only bookkeeping timestamp -- never exposed to a caller.
    assert "current_started_at" not in status


async def test_activation_status_tracks_elapsed_time_and_file_size_while_loading(tmp_path, spawner, clock):
    import asyncio as _asyncio

    fake_gguf = tmp_path / "import_a.gguf"
    fake_gguf.write_bytes(b"x" * 4096)  # real file -- exercises the real os.path.getsize() path, not the "missing file" fallback
    config = RouterConfig(
        listen=ListenConfig(port=11435),
        models={
            "narrator": ModelConfig(name="narrator", gguf="/fake/narrator.gguf", port=18001, always_on=True),
            "import_a": ModelConfig(name="import_a", gguf=str(fake_gguf), port=18003, always_on=True),
        },
        llama_server_bin="/fake/llama-server",
        configurations={"default": ["narrator", "import_a"]},
        active_configuration="default",
    )
    health_checker = FakeHealthChecker()
    # import_a takes 2 extra polls to become healthy -- gives the test
    # window to observe it mid-load before activate_configuration returns.
    health_checker.unhealthy_until_call["http://127.0.0.1:18003"] = 2
    pm = ProcessManager(config=config, spawner=spawner, health_checker=health_checker, clock=clock, health_poll_interval=0)

    task = _asyncio.create_task(pm.activate_configuration("default"))
    for _ in range(50):  # deterministic: is_healthy() call-counting has no real timing, just needs enough event-loop turns
        status = pm.activation_status()
        if status is not None and status["current"] == "import_a":
            break
        await _asyncio.sleep(0)
    else:
        pytest.fail("activation never reached import_a within 50 event-loop turns")

    assert status["current_gguf_size_bytes"] == 4096
    assert status["current_elapsed_seconds"] == 0  # clock hasn't been advanced yet
    clock.advance(37.5)
    assert pm.activation_status()["current_elapsed_seconds"] == 37.5

    await task  # let it finish so no task is left dangling


async def test_activate_configuration_records_error_in_status_on_failure(config_with_configurations, spawner):
    # Deliberately real (wall-clock) clock -- same reasoning as
    # test_ensure_loaded_raises_and_kills_process_if_never_healthy in
    # tests/test_process_manager.py: the health_timeout deadline must
    # actually elapse, which a FakeClock never does on its own.
    health_checker = FakeHealthChecker()
    health_checker.always_unhealthy.add("http://127.0.0.1:18003")  # import_a
    pm = ProcessManager(
        config=config_with_configurations, spawner=spawner, health_checker=health_checker,
        health_poll_interval=0.01, activation_health_timeout=0.05,
    )

    with pytest.raises(ProcessManagerError, match="did not become healthy"):
        await pm.activate_configuration("default")

    status = pm.activation_status()
    assert status["status"] == "error"
    assert "import_a" in status["error"]
    assert "narrator" in status["loaded"]  # loaded before the failing model
    assert "import_a" not in status["loaded"]


async def test_activate_configuration_is_idempotent(config_with_configurations, spawner, health_checker, clock):
    pm = ProcessManager(config=config_with_configurations, spawner=spawner, health_checker=health_checker, clock=clock, health_poll_interval=0)
    await pm.activate_configuration("default")
    first_handle = pm.get_loaded("narrator")

    await pm.activate_configuration("default")

    # Re-activating the same configuration doesn't restart anything
    # already running as part of it.
    assert pm.get_loaded("narrator") is first_handle


async def test_activate_configuration_unknown_name_raises_keyerror(config_with_configurations, spawner, health_checker, clock):
    pm = ProcessManager(config=config_with_configurations, spawner=spawner, health_checker=health_checker, clock=clock, health_poll_interval=0)

    with pytest.raises(KeyError, match="nonexistent"):
        await pm.activate_configuration("nonexistent")


def test_active_configuration_is_none_before_any_switch(config_with_configurations, spawner, health_checker, clock):
    pm = ProcessManager(config=config_with_configurations, spawner=spawner, health_checker=health_checker, clock=clock, health_poll_interval=0)

    assert pm.active_configuration() is None


# ------------------------------------------------------------------
# router/app.py: HTTP surface
# ------------------------------------------------------------------

def _build_app(spawner, health_checker, clock, chat_backend, gpu_status):
    config = _config_with_configurations()
    pm = ProcessManager(config=config, spawner=spawner, health_checker=health_checker, clock=clock, health_poll_interval=0)
    app = create_app(
        process_manager=pm, backend=chat_backend, router_config=config,
        telemetry=Telemetry(clock=clock), gpu_status=gpu_status, dashboard_dir=None,
    )
    return app, pm


def test_router_configurations_lists_declared_sets_and_active(spawner, health_checker, clock, chat_backend, gpu_status):
    app, pm = _build_app(spawner, health_checker, clock, chat_backend, gpu_status)

    with TestClient(app) as client:
        resp = client.get("/router/configurations")

    assert resp.status_code == 200
    body = resp.json()
    by_name = {c["name"]: c["models"] for c in body["configurations"]}
    assert by_name["default"] == ["narrator", "import_a", "import_b", "embed"]
    assert by_name["coding"] == ["narrator", "coding", "embed"]
    # Startup (lifespan) already activated "default" per active_configuration.
    assert body["active"] == "default"
    assert body["activation"]["status"] == "done"
    assert body["activation"]["configuration"] == "default"


def test_activate_configuration_endpoint_switches_active_set(spawner, health_checker, clock, chat_backend, gpu_status):
    app, pm = _build_app(spawner, health_checker, clock, chat_backend, gpu_status)

    with TestClient(app) as client:
        resp = client.post("/router/configurations/coding/activate")

        assert resp.status_code == 200
        assert set(resp.json()["models"]) == {"narrator", "coding", "embed"}
        assert pm.get_loaded("import_a") is None
        assert pm.get_loaded("coding") is not None

        status = client.get("/router/configurations").json()
        assert status["active"] == "coding"


def test_activate_configuration_endpoint_unknown_name_returns_404(spawner, health_checker, clock, chat_backend, gpu_status):
    app, pm = _build_app(spawner, health_checker, clock, chat_backend, gpu_status)

    with TestClient(app) as client:
        resp = client.post("/router/configurations/nonexistent/activate")

    assert resp.status_code == 404
    assert "nonexistent" in resp.json()["error"]


def test_lifespan_activates_configured_configuration_at_startup(spawner, health_checker, clock, chat_backend, gpu_status):
    app, pm = _build_app(spawner, health_checker, clock, chat_backend, gpu_status)

    with TestClient(app):
        assert pm.active_configuration() == "default"
        assert set(pm.loaded_models()) == {"narrator", "import_a", "import_b", "embed"}
        assert pm.get_loaded("coding") is None  # not in "default", never loaded


def test_router_configurations_empty_when_none_declared(app_client):
    client, backend, pm, telemetry = app_client

    resp = client.get("/router/configurations")

    assert resp.status_code == 200
    assert resp.json() == {"configurations": [], "active": None, "activation": None}


class TestConfigurationAliasOverrides:
    YAML = """
listen:
  port: 11435
models:
  narrator:
    gguf: /fake/n.gguf
    port: 18001
    cuda_visible_devices: "2"
  narrator_fast:
    gguf: /fake/n.gguf
    port: 18010
    cuda_visible_devices: "0"
  embed:
    gguf: /fake/e.gguf
    port: 18002
aliases:
  "gemma4:e2b": narrator
configurations:
  default: [narrator, embed]
  fast:
    models: [narrator_fast, embed]
    aliases:
      "gemma4:e2b": narrator_fast
active_configuration: default
llama_server_bin: /fake/llama-server
"""

    def _cfg(self, tmp_path, text=None):
        p = tmp_path / "router.yaml"
        p.write_text(text or self.YAML)
        return load_router_config(p)

    def test_parses_dict_form_and_plain_list_form(self, tmp_path):
        cfg = self._cfg(tmp_path)
        assert cfg.configuration_models("fast") == ["narrator_fast", "embed"]
        assert cfg.configuration_models("default") == ["narrator", "embed"]
        assert cfg.configuration_aliases == {"fast": {"gemma4:e2b": "narrator_fast"}}

    def test_alias_follows_the_applied_configuration(self, tmp_path):
        cfg = self._cfg(tmp_path)
        assert cfg.resolve("gemma4:e2b") == "narrator"
        cfg.apply_configuration_aliases("fast")
        assert cfg.resolve("gemma4:e2b") == "narrator_fast"
        cfg.apply_configuration_aliases("default")  # no overrides -> global alias again
        assert cfg.resolve("gemma4:e2b") == "narrator"

    def test_override_target_must_be_in_the_configuration(self, tmp_path):
        bad = self.YAML.replace("models: [narrator_fast, embed]", "models: [narrator, embed]")
        with pytest.raises(ValueError, match="isn't one of that configuration's models"):
            self._cfg(tmp_path, bad)

    def test_override_target_must_exist(self, tmp_path):
        bad = self.YAML.replace('"gemma4:e2b": narrator_fast', '"gemma4:e2b": nope')
        with pytest.raises(ValueError, match="unknown model"):
            self._cfg(tmp_path, bad)


# ------------------------------------------------------------------
# a model outside the active configuration that cannot share the GPUs is refused
# ------------------------------------------------------------------

async def test_model_outside_active_configuration_is_refused_when_it_cannot_share_the_gpus(spawner, health_checker, clock):
    from router.process_manager import ProcessManagerError
    cfg = _config_with_configurations()
    cfg.models["big"] = ModelConfig(name="big", gguf="/fake/big.gguf", port=18020, cuda_visible_devices="0,1")
    cfg.models["big2"] = ModelConfig(name="big2", gguf="/fake/big2.gguf", port=18021, cuda_visible_devices="0,1")
    cfg.configurations["big"] = ["big", "embed"]
    pm = ProcessManager(config=cfg, spawner=spawner, health_checker=health_checker, clock=clock, health_poll_interval=0)
    await pm.activate_configuration("big")
    spawned = len(spawner.calls)

    with pytest.raises(ProcessManagerError, match="activate the configuration"):
        await pm.ensure_loaded("coding")          # not in "big", spans both GPUs, "big" holds them
    assert len(spawner.calls) == spawned         # nothing was started
    await pm.ensure_loaded("embed")                # in the configuration: fine
    await pm.activate_configuration("coding")      # switching is still how you change over
    assert "big" not in pm.loaded_models() and "coding" in pm.loaded_models()


async def test_small_models_on_separate_gpus_are_not_refused(spawner, health_checker, clock):
    cfg = _config_with_configurations()
    cfg.models["narrator"] = dataclasses.replace(cfg.models["narrator"], cuda_visible_devices="1")
    cfg.models["embed"] = dataclasses.replace(cfg.models["embed"], cuda_visible_devices="")   # CPU only, as in router.yaml
    cfg.models["small"] = ModelConfig(name="small", gguf="/fake/small.gguf", port=18030, cuda_visible_devices="0")
    cfg.configurations["tiny"] = ["narrator", "embed"]
    pm = ProcessManager(config=cfg, spawner=spawner, health_checker=health_checker, clock=clock, health_poll_interval=0)
    await pm.activate_configuration("tiny")

    handle = await pm.ensure_loaded("small")       # outside "tiny" but its own card, neither spans several

    assert handle.is_alive()


async def test_group_process_terminate_stops_the_launchers_children():
    """The real spawner: a launcher that starts a child and waits (like run.sh) must not leave the child behind."""
    import os, signal, tempfile
    from router.process_manager import AsyncioProcessSpawner
    pidfile = tempfile.mktemp()
    proc = await AsyncioProcessSpawner().spawn(["bash", "-c", f"sleep 300 & echo $! > {pidfile}; wait"], dict(os.environ))
    for _ in range(100):
        if os.path.exists(pidfile) and open(pidfile).read().strip():
            break
        await asyncio.sleep(0.05)
    child = int(open(pidfile).read())
    os.kill(child, 0)                              # alive
    proc.terminate()
    await asyncio.wait_for(proc.wait(), 5)
    await asyncio.sleep(0.2)
    with pytest.raises(ProcessLookupError):
        os.kill(child, 0)
    os.unlink(pidfile)


def test_model_env_is_added_to_that_models_environment_only():
    from router.models import load_router_config  # noqa: F401  (parsing is covered below)
    a = ModelConfig(name="a", gguf="/g", port=1, env_vars=(("LLAMA_SPEC_SAMPLE_TEMP", "1.0"),), cuda_visible_devices="0,1")
    b = ModelConfig(name="b", gguf="/g", port=2)
    assert a.env({"X": "1"})["LLAMA_SPEC_SAMPLE_TEMP"] == "1.0" and a.env({})["CUDA_VISIBLE_DEVICES"] == "0,1"
    assert "LLAMA_SPEC_SAMPLE_TEMP" not in b.env({"X": "1"})


def test_env_section_of_router_yaml_is_parsed(tmp_path):
    from router.models import load_router_config
    y = tmp_path / "r.yaml"
    y.write_text('llama_server_bin: /x/llama-server\nmodels:\n  m:\n    gguf: /g.gguf\n    port: 1\n    env:\n      LLAMA_SPEC_SAMPLE_TEMP: "1.0"\n')
    cfg = load_router_config(y)
    assert cfg.models["m"].env({})["LLAMA_SPEC_SAMPLE_TEMP"] == "1.0"
