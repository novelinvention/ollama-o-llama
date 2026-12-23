"""The Config screen's backend: editing router.yaml safely (router/config_admin.py)."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from router.app import create_app
from router.config_admin import ConfigError, ConfigStore
from router.models import load_router_config
from router.process_manager import ProcessManager
from router.telemetry import Telemetry

YAML = """\
# top comment
llama_server_bin: /bin/true

models:
  narrator:
    gguf: /tmp/narrator.gguf    # the small one
    port: 18001
    cuda_visible_devices: "1"
    extra_args: ["-sm", "layer"]
  big:
    gguf: /tmp/big.gguf
    port: 18002
    cuda_visible_devices: "0,1"

aliases:
  story: narrator

configurations:
  default: [narrator]      # the everyday set
  heavy: [big]

active_configuration: default
"""


@pytest.fixture
def store(tmp_path):
    p = tmp_path / "router.yaml"
    p.write_text(YAML)
    return ConfigStore(p)


def test_edit_keeps_comments_and_untouched_lines(store):
    store.put_model("narrator", {"ctx_size": 4096})
    text = store.path.read_text()
    assert "# top comment" in text and "# the small one" in text and "# the everyday set" in text
    assert 'extra_args: ["-sm", "layer"]' in text          # flow style of a line we did not touch
    assert load_router_config(store.path).models["narrator"].ctx_size == 4096


def test_every_save_makes_a_backup_and_restore_brings_the_old_file_back(store):
    before = store.path.read_text()
    store.put_model("narrator", {"ctx_size": 4096})
    assert len(store.backups()) == 1
    store.restore(store.backups()[0])
    assert load_router_config(store.path).models["narrator"].ctx_size == 8192
    assert "# the small one" in store.path.read_text()
    assert before.splitlines()[0] == store.path.read_text().splitlines()[0]


def test_a_bad_change_is_refused_and_the_file_is_untouched(store):
    before = store.path.read_text()
    with pytest.raises(ConfigError, match="split_mode"):
        store.put_model("narrator", {"split_mode": "diagonal"})
    with pytest.raises(ConfigError, match="unknown model field"):
        store.put_model("narrator", {"colour": "red"})
    with pytest.raises(ConfigError, match="gguf path and a port"):
        store.put_model("fresh", {"ctx_size": 1})
    assert store.path.read_text() == before and store.backups() == []


def test_new_model_field_removal_and_gpu_list(store):
    store.put_model("fresh", {"gguf": "/tmp/f.gguf", "port": "18003", "cuda_visible_devices": [0, 1], "jinja": True,
                              "extra_args": "-sm tensor --foo bar"})
    m = load_router_config(store.path).models["fresh"]
    assert (m.port, m.cuda_visible_devices, m.jinja, m.extra_args) == (18003, "0,1", True, ("-sm", "tensor", "--foo", "bar"))
    store.put_model("fresh", {"jinja": None, "extra_args": []})
    m = load_router_config(store.path).models["fresh"]
    assert m.jinja is False and m.extra_args == ()


def test_cpu_only_empty_gpu_string_is_kept(store):
    store.put_model("narrator", {"cuda_visible_devices": ""})
    assert load_router_config(store.path).models["narrator"].cuda_visible_devices == ""


def test_delete_model_refuses_while_it_is_referenced(store):
    with pytest.raises(ConfigError, match="configuration default.*alias story"):
        store.delete_model("narrator")
    with pytest.raises(ConfigError, match="configuration heavy"):
        store.delete_model("big")
    store.put_configuration("heavy", ["narrator"])
    store.delete_model("big")
    assert "big" not in load_router_config(store.path).models


def test_engines_models_use_them_and_they_cannot_be_deleted_in_use(store):
    store.put_engine("kmic", "/bin/true", "the fork", {"LLAMA_SPEC_SAMPLE_TEMP": "1.0"})
    store.put_model("narrator", {"engine": "kmic", "env": {"MINE": "1"}})
    m = load_router_config(store.path).models["narrator"]
    assert m.server_bin == "/bin/true" and m.engine == "kmic"
    assert dict(m.env_vars) == {"LLAMA_SPEC_SAMPLE_TEMP": "1.0", "MINE": "1"}
    with pytest.raises(ConfigError, match="used by: narrator"):
        store.delete_engine("kmic")
    with pytest.raises(ConfigError, match="unknown engine"):
        store.put_model("narrator", {"engine": "nope"})
    store.put_model("narrator", {"engine": None, "env": {}})
    store.delete_engine("kmic")
    assert load_router_config(store.path).engines == {}


def test_configurations_with_alias_overrides_and_the_startup_one_stays(store):
    store.put_configuration("both", ["narrator", "big"])
    assert load_router_config(store.path).configurations["both"] == ["narrator", "big"]
    with pytest.raises(ConfigError, match="startup configuration"):
        store.delete_configuration("default")
    store.delete_configuration("both")
    with pytest.raises(ConfigError, match="unknown model"):
        store.put_configuration("bad", ["ghost"])


def test_view_reports_usage_and_warnings(store):
    store.put_configuration("clash", ["narrator", "big"])           # big spans both cards, narrator is on card 1
    v = store.view()
    assert v["models"]["narrator"]["used_in"] == ["default", "clash"]
    assert v["models"]["narrator"]["aliases"] == ["story"]
    assert v["models"]["big"]["effective"]["split_mode"] == "tensor"   # the policy default for a multi-GPU model
    assert any(w["scope"] == "config:clash" for w in v["warnings"])
    assert any(w["scope"] == "model:big" and "not found" in w["message"] for w in v["warnings"])


# ------------------------------------------------------------------ HTTP

@pytest.fixture
def client(tmp_path, spawner, health_checker, clock, chat_backend, gpu_status):
    p = tmp_path / "router.yaml"
    p.write_text(YAML)
    cfg = load_router_config(p)
    pm = ProcessManager(config=cfg, spawner=spawner, health_checker=health_checker, clock=clock, health_poll_interval=0)
    app = create_app(process_manager=pm, backend=chat_backend, router_config=cfg, telemetry=Telemetry(clock=clock),
                     gpu_status=gpu_status, dashboard_dir=None)
    with TestClient(app) as c:
        yield c, p


def test_http_view_edit_and_validation_error(client):
    c, p = client
    v = c.get("/router/config").json()
    assert v["auth"] == {"mode": "loopback", "can_write": True} and "gpus" in v and v["restart_needed"] is False
    r = c.put("/router/config/models/narrator", json={"fields": {"ctx_size": 2048}})
    assert r.status_code == 200 and r.json()["models"]["narrator"]["fields"]["ctx_size"] == 2048
    assert r.json()["auth"]["can_write"] is True        # a save's reply carries it too, or the page flips to read-only
    assert r.json()["restart_needed"] is True
    bad = c.put("/router/config/models/narrator", json={"fields": {"split_mode": "x"}})
    assert bad.status_code == 400 and "split_mode" in bad.json()["error"]
    assert c.delete("/router/config/models/narrator").status_code == 400


def test_http_writes_need_the_token_when_one_is_configured(client, tmp_path):
    c, p = client
    tok = tmp_path / "tok"
    tok.write_text("s3cret\n")
    p.write_text(p.read_text() + f"\nadmin:\n  token_file: {tok}\n")
    assert c.get("/router/config").json()["auth"] == {"mode": "token", "can_write": False}
    no = c.put("/router/config/models/narrator", json={"fields": {"ctx_size": 1}})
    wrong = c.put("/router/config/models/narrator", json={"fields": {"ctx_size": 1}}, headers={"X-Admin-Token": "nope"})
    ok = c.put("/router/config/models/narrator", json={"fields": {"ctx_size": 1}}, headers={"X-Admin-Token": "s3cret"})
    assert (no.status_code, wrong.status_code, ok.status_code) == (403, 403, 200)
    assert c.post("/router/config/restart", json={}).status_code == 403


def test_http_writes_from_another_machine_are_refused_without_a_token(client, monkeypatch):
    import router.config_admin as ca
    c, p = client
    monkeypatch.setattr(ca, "LOOPBACK", {"127.0.0.1", "::1", "localhost"})      # the test client is "testclient"
    assert c.get("/router/config").json()["auth"]["can_write"] is False
    assert c.put("/router/config/models/narrator", json={"fields": {"ctx_size": 1}}).status_code == 403


def test_http_restart_runs_the_configured_command_and_only_with_permission(client, monkeypatch):
    import subprocess
    c, p = client
    ran = []
    monkeypatch.setattr(subprocess, "Popen", lambda cmd, **kw: ran.append(cmd))
    r = c.post("/router/config/restart", json={})
    assert r.status_code == 200 and r.json()["restarting"] is True
    assert ran == [["systemctl", "--user", "restart", "ollama-o-llama"]]
    p.write_text(p.read_text() + "\nadmin:\n  restart_command: [\"echo\", \"hi\"]\n")
    c.post("/router/config/restart", json={})
    assert ran[-1] == ["echo", "hi"]


def test_log_purge_uses_the_same_gate_as_config_edits(client, monkeypatch):
    import router.config_admin as ca
    c, p = client
    monkeypatch.setattr(ca, "LOOPBACK", {"127.0.0.1", "::1", "localhost"})      # the test client is "testclient"
    assert c.post("/router/logs/purge").status_code == 403


def test_the_machines_own_lan_address_counts_as_this_machine(client, monkeypatch):
    """Opening the page as http://<this machine's LAN address>:11434 must be able to edit, like localhost."""
    import router.config_admin as ca
    import router.cluster.remote as remote
    c, p = client
    monkeypatch.setattr(ca, "LOOPBACK", {"127.0.0.1", "::1", "localhost"})      # the test client is "testclient"
    monkeypatch.setattr(remote, "local_addresses", lambda: {"127.0.0.1", "testclient"})
    # the address set taken at install lacks it; the refresh adds it
    assert c.get("/router/config").json()["auth"]["can_write"] is True
