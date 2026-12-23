"""Cluster: registry state machine, path safety, and a real end-to-end run
(parent + two agents on ephemeral ports, a small file copied between them)."""
from __future__ import annotations

import asyncio
import hashlib
import json
import socket
import sys

import httpx
import pytest
import uvicorn
from fastapi import FastAPI

from router.cluster.agent import AgentState, checkin_loop, create_agent_app, scan_models
from router.cluster.common import TOKEN_HEADER, resolve_in, validate_model_path
from router.cluster.registry import NodeRegistry
from router.cluster.service import ClusterConfig, ClusterService

TOKEN = "s3cret"
H = {TOKEN_HEADER: TOKEN}


class FakeClock:
    def __init__(self): self.t = 1000.0
    def __call__(self): return self.t


class NoGpus:
    async def read(self): return []


# ---- registry ---------------------------------------------------------

def test_node_states_pending_online_suspect_offline():
    clock = FakeClock()
    reg = NodeRegistry(clock=clock, offline_after=3, stale_after=100)
    node = reg.upsert("a", "http://a:1")
    assert reg.state(node) == "pending"           # checked in, never probed
    reg.record_probe("a", True)
    assert reg.state(node) == "online"
    reg.record_probe("a", False)
    assert reg.state(node) == "suspect"
    reg.record_probe("a", False); reg.record_probe("a", False)
    assert reg.state(node) == "offline"
    reg.record_probe("a", True)                    # it came back
    assert reg.state(node) == "online"
    clock.t += 101                                 # silent too long
    assert reg.state(node) == "offline"
    reg.upsert("a", "http://a:1")                  # checks in again
    assert reg.state(node) == "online"


def test_address_change_requires_reprobe():
    reg = NodeRegistry(clock=FakeClock())
    n = reg.upsert("a", "http://a:1"); reg.record_probe("a", True)
    reg.upsert("a", "http://a:2")
    assert reg.state(n) == "pending"


def test_models_aggregate_only_over_usable_nodes():
    reg = NodeRegistry(clock=FakeClock(), offline_after=1)
    reg.upsert("a", "http://a", models=[{"path": "x.gguf", "size_bytes": 5}]); reg.record_probe("a", True)
    reg.upsert("b", "http://b", models=[{"path": "x.gguf", "size_bytes": 5}]); reg.record_probe("b", False)
    assert reg.models() == {"x.gguf": {"size_bytes": 5, "nodes": ["a"]}}


# ---- path safety ------------------------------------------------------

@pytest.mark.parametrize("bad", ["", "/etc/x.gguf", "../x.gguf", "a/../x.gguf", "a\\b.gguf", ".hidden.gguf", "x.bin", "a//b.gguf"])
def test_bad_paths_rejected(bad):
    with pytest.raises(ValueError):
        validate_model_path(bad)


def test_symlink_escape_rejected(tmp_path):
    (tmp_path / "outside").mkdir()
    (tmp_path / "outside" / "s.gguf").write_bytes(b"x")
    root = tmp_path / "models"; root.mkdir()
    (root / "link").symlink_to(tmp_path / "outside")
    with pytest.raises(ValueError):
        resolve_in(root, "link/s.gguf")


def test_scan_ignores_partial_files(tmp_path):
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "ok.gguf").write_bytes(b"abc")
    (tmp_path / "d" / "half.gguf.part").write_bytes(b"ab")
    assert scan_models(tmp_path) == [{"path": "d/ok.gguf", "size_bytes": 3}]


# ---- live end-to-end --------------------------------------------------

def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); return s.getsockname()[1]


async def _serve(app: FastAPI) -> tuple[uvicorn.Server, asyncio.Task, str]:
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    task = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.01)
    return server, task, f"http://127.0.0.1:{port}"


@pytest.fixture
async def cluster(tmp_path):
    parent_app = FastAPI()
    svc = ClusterService(ClusterConfig(token=TOKEN, probe_interval_s=0.2, offline_after=2))
    svc.install(parent_app)
    servers, tasks, loops = [], [], []
    svc.test_states = {}
    srv, t, parent_url = await _serve(parent_app); servers.append(srv); tasks.append(t)

    async def add_agent(name: str, reserve: int = 0):
        d = tmp_path / name; d.mkdir()
        st = AgentState(d, TOKEN, reserve, NoGpus())
        svc.test_states[name] = st
        s, tk, url = await _serve(create_agent_app(st)); servers.append(s); tasks.append(tk)
        loop = asyncio.create_task(checkin_loop(st, parent_url, name, 0, url, 0.2)); loops.append(loop)
        return d, url

    yield svc, parent_url, add_agent
    for lp in loops:
        lp.cancel()
    for s in servers:
        s.should_exit = True
    await asyncio.gather(*tasks, *loops, return_exceptions=True)


async def _wait(cond, timeout=10):
    for _ in range(int(timeout / 0.05)):
        if await cond():
            return
        await asyncio.sleep(0.05)
    raise AssertionError("timed out")


async def test_register_probe_and_copy(cluster):
    svc, parent, add_agent = cluster
    a_dir, _ = await add_agent("a")
    b_dir, _ = await add_agent("b")
    data = b"G" * 3_000_000
    (a_dir / "sub").mkdir(); (a_dir / "sub" / "m.gguf").write_bytes(data)

    async with httpx.AsyncClient() as c:
        async def both_online():
            r = (await c.get(f"{parent}/cluster/nodes")).json()["nodes"]
            return len(r) == 2 and all(n["state"] == "online" for n in r) and \
                any(n["models"] for n in r)
        await _wait(both_online)
        assert (await c.get(f"{parent}/cluster/models")).json()["models"]["sub/m.gguf"]["nodes"] == ["a"]

        assert (await c.post(f"{parent}/cluster/ensure", json={"node_id": "b", "path": "sub/m.gguf"})).status_code == 401
        r = await c.post(f"{parent}/cluster/ensure", headers=H, json={"node_id": "b", "path": "sub/m.gguf"})
        assert r.status_code == 200, r.text
        assert r.json()["source"] == "a"

        async def copied():
            return (b_dir / "sub" / "m.gguf").exists()
        await _wait(copied)
        assert hashlib.sha256((b_dir / "sub" / "m.gguf").read_bytes()).digest() == hashlib.sha256(data).digest()
        assert not list(b_dir.rglob("*.part"))

        async def advertised():
            return (await c.get(f"{parent}/cluster/models")).json()["models"]["sub/m.gguf"]["nodes"] == ["a", "b"]
        await _wait(advertised)
        # Asking again is a no-op.
        r = await c.post(f"{parent}/cluster/ensure", headers=H, json={"node_id": "b", "path": "sub/m.gguf"})
        assert r.json()["already_present"] is True


async def test_copy_refused_when_no_space(cluster):
    svc, parent, add_agent = cluster
    a_dir, _ = await add_agent("a")
    await add_agent("b", reserve=10**15)             # impossible reserve
    (a_dir / "m.gguf").write_bytes(b"x" * 1000)
    async with httpx.AsyncClient() as c:
        async def ready():
            return len(svc.registry.online()) == 2 and svc.registry.models()
        await _wait(ready)
        r = await c.post(f"{parent}/cluster/ensure", headers=H, json={"node_id": "b", "path": "m.gguf"})
        assert r.status_code == 409 and "space" in r.text


async def test_resume_partial_download(cluster):
    svc, parent, add_agent = cluster
    a_dir, _ = await add_agent("a"); b_dir, _ = await add_agent("b")
    data = bytes(range(256)) * 4000
    (a_dir / "m.gguf").write_bytes(data)
    (b_dir / "m.gguf.part").write_bytes(data[:300_000])   # an interrupted copy
    async with httpx.AsyncClient() as c:
        await _wait(lambda: asyncio.sleep(0, result=len(svc.registry.models()) == 1 and len(svc.registry.online()) == 2))
        await c.post(f"{parent}/cluster/ensure", headers=H, json={"node_id": "b", "path": "m.gguf"})
        await _wait(lambda: asyncio.sleep(0, result=(b_dir / "m.gguf").exists()))
    assert (b_dir / "m.gguf").read_bytes() == data


async def test_dead_agent_goes_offline(cluster):
    svc, parent, add_agent = cluster
    await add_agent("a")
    await _wait(lambda: asyncio.sleep(0, result=len(svc.registry.online()) == 1))
    svc.start()                                      # probing loop
    try:
        svc.agents = _Dead()
        await _wait(lambda: asyncio.sleep(0, result=svc.registry.state(svc.registry.get("a")) == "offline"))
    finally:
        await svc.stop()


class _Dead:
    async def health(self, node): return False


async def test_join_script_is_public_but_agent_bundle_needs_token(cluster):
    import io, tarfile
    svc, parent, _ = cluster
    async with httpx.AsyncClient() as c:
        assert (await c.get(parent + "/cluster/agent.tar.gz")).status_code == 401
        script = await c.get(parent + "/cluster/join.sh")      # public: holds no secret
        assert script.text.startswith("#!/usr/bin/env bash")
        assert f'PARENT="{parent}"' in script.text      # master address baked in
        assert TOKEN not in script.text      # the node asks for it instead
        bundle = await c.get(parent + "/cluster/agent.tar.gz", headers=H)
    names = tarfile.open(fileobj=io.BytesIO(bundle.content)).getnames()
    assert "router/cluster/agent.py" in names and "router/gpu_status.py" in names


def test_agent_bundle_runs_standalone(tmp_path):
    """The tarball alone (plus pip deps) must be enough to import the agent."""
    import io, subprocess, sys, tarfile
    from router.cluster.service import build_agent_tarball
    tarfile.open(fileobj=io.BytesIO(build_agent_tarball())).extractall(tmp_path)
    r = subprocess.run([sys.executable, "-I", "-c", f"import sys; sys.path.insert(0, {str(tmp_path)!r}); import router.cluster.agent"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


# ---- auto-distribution ------------------------------------------------

class FakeAgents:
    def __init__(self): self.fetches = []; self.active = {}
    async def health(self, node): return True
    async def fetch(self, node, path, size, url): self.fetches.append((node.node_id, path)); return 200, {"state": "downloading"}
    async def transfers(self, node): return self.active.get(node.node_id, [])


def _sync_svc(**cfg):
    reg = NodeRegistry(clock=lambda: 1000.0)
    svc = ClusterService(ClusterConfig(token=TOKEN, sync_reserve_bytes=100, **cfg), registry=reg, agents=FakeAgents())
    def node(nid, free, models=()):
        reg.upsert(nid, f"http://{nid}", models=[{"path": p, "size_bytes": s} for p, s in models], disk_free_bytes=free)
        reg.record_probe(nid, True)
    return svc, node


async def test_sync_copies_one_model_that_fits_and_skips_ones_that_do_not():
    svc, node = _sync_svc(sync_models=("big.gguf", "small.gguf"))
    node("parent", 10_000, [("big.gguf", 5000), ("small.gguf", 50)])
    node("child", 1000)                       # room for small (50+100) but not big (5000)
    r = await svc.sync_once()
    assert svc.agents.fetches == [("child", "small.gguf")]
    assert r["nodes"]["child"]["no_space"] == ["big.gguf"] and r["nodes"]["child"]["started"] == "small.gguf"


async def test_sync_never_starts_a_second_copy_while_one_runs():
    svc, node = _sync_svc(sync_models=("*.gguf",))
    node("parent", 10_000, [("a.gguf", 10), ("b.gguf", 10)]); node("child", 10_000)
    svc.agents.active["child"] = [{"id": "x", "path": "a.gguf", "state": "downloading"}]
    r = await svc.sync_once()
    assert svc.agents.fetches == [] and r["nodes"]["child"]["status"] == "copying"


async def test_sync_does_nothing_unless_models_are_listed_and_respects_node_filter():
    svc, node = _sync_svc()
    node("parent", 10_000, [("a.gguf", 10)]); node("child", 10_000)
    await svc.sync_once(); assert svc.agents.fetches == []
    svc2, node2 = _sync_svc(sync_models=("*.gguf",), sync_nodes=("other",))
    node2("parent", 10_000, [("a.gguf", 10)]); node2("child", 10_000)
    await svc2.sync_once(); assert svc2.agents.fetches == []


async def test_sync_backs_off_after_a_failed_copy():
    svc, node = _sync_svc(sync_models=("a.gguf",))
    node("parent", 10_000, [("a.gguf", 10)]); node("child", 10_000)
    svc.agents.active["child"] = [{"id": "f1", "path": "a.gguf", "state": "failed"}]
    r = await svc.sync_once()
    assert svc.agents.fetches == [] and r["nodes"]["child"]["backing_off"] == ["a.gguf"]


# ---- usage tracking and pruning -----------------------------------------

def test_usage_tracker_sees_open_models_and_starts_idle_clock_at_first_sight(tmp_path):
    from router.cluster.agent import UsageTracker
    models = tmp_path / "models"; (models / "d").mkdir(parents=True)
    (models / "d" / "m.gguf").write_bytes(b"x")
    proc = tmp_path / "proc"; (proc / "42").mkdir(parents=True); (proc / "42" / "fd").mkdir()
    (proc / "42" / "maps").write_text(f"7f00-7f01 r--p 00000000 00:00 1 {models.resolve()}/d/m.gguf\n7f02 r-xp 0 0 0 /usr/lib/x.so\n")
    clock = FakeClock()
    t = UsageTracker(models, models / ".u.json", proc_root=proc, clock=clock)
    assert t.open_models() == {"d/m.gguf"}
    t.scan_once(["d/m.gguf"])                       # in use now
    assert t.last_used["d/m.gguf"] == 1000.0
    (proc / "42" / "maps").write_text("")           # llama-server stopped
    clock.t += 5000
    t.scan_once(["d/m.gguf", "new.gguf"])
    assert t.idle_since("d/m.gguf") == 1000.0       # idle since last use
    assert t.idle_since("new.gguf") == 6000.0       # a file first seen now is not idle yet
    assert UsageTracker(models, models / ".u.json", proc_root=proc, clock=clock).idle_since("d/m.gguf") == 1000.0  # persisted


class PruneAgents(FakeAgents):
    def __init__(self): super().__init__(); self.deleted = []
    async def delete(self, node, path):
        self.deleted.append((node.node_id, path)); return 200, {"deleted": path}


def _prune_svc(now=1_000_000.0, **cfg):
    reg = NodeRegistry(clock=lambda: now)
    cfg = {"prune_nodes": ("child",), **cfg}
    svc = ClusterService(ClusterConfig(token=TOKEN, prune_enabled=True, prune_idle_s=100, prune_dry_run=False, **cfg),
                         registry=reg, agents=PruneAgents(), clock=lambda: now)
    def node(nid, models, free=0):
        reg.upsert(nid, f"http://{nid}", disk_free_bytes=free, models=[
            {"path": p, "size_bytes": s, "idle_since": idle, "in_use": use} for p, s, idle, use in models]); reg.record_probe(nid, True)
    return svc, node


OLD = 1_000_000 - 500


async def test_prune_deletes_idle_model_when_another_copy_exists():
    svc, node = _prune_svc()
    node("parent", [("a.gguf", 10, 0, False)])
    node("child", [("a.gguf", 10, OLD, False)])
    await svc.prune_once()
    assert svc.agents.deleted == [("child", "a.gguf")]


async def test_prune_never_deletes_the_last_copy_even_across_many_nodes():
    svc, node = _prune_svc(prune_nodes=None)           # every node is prunable
    node("a", [("m.gguf", 10, OLD, False)]); node("b", [("m.gguf", 10, OLD - 1, False)])
    await svc.prune_once()
    assert len(svc.agents.deleted) == 1                 # one copy always survives


async def test_prune_skips_in_use_recent_protected_and_sole_copies():
    svc, node = _prune_svc(sync_models=("keep*.gguf",))
    node("parent", [("busy.gguf", 10, 0, False), ("recent.gguf", 10, 0, False), ("keep1.gguf", 10, 0, False)])
    node("child", [("busy.gguf", 10, OLD, True), ("recent.gguf", 10, 1_000_000 - 5, False),
                   ("keep1.gguf", 10, OLD, False), ("sole.gguf", 10, OLD, False)])
    await svc.prune_once()
    assert svc.agents.deleted == []


async def test_prune_dry_run_deletes_nothing_and_threshold_stops_when_enough():
    svc, node = _prune_svc(prune_free_below_bytes=25)
    node("parent", [("a.gguf", 10, 0, False), ("b.gguf", 10, 0, False), ("c.gguf", 10, 0, False)])
    node("child", [("a.gguf", 10, OLD, False), ("b.gguf", 10, OLD - 1, False), ("c.gguf", 10, OLD - 2, False)], free=10)
    r = await svc.prune_once(dry_run=True)
    assert svc.agents.deleted == []
    assert r["nodes"]["child"]["would_delete"] == ["c.gguf", "b.gguf"]   # oldest first; 20 freed >= 15 needed


async def test_agent_delete_removes_file_and_refuses_while_served_or_unsafe(tmp_path):
    st = AgentState(tmp_path, TOKEN, 0, NoGpus())
    (tmp_path / "d").mkdir(); (tmp_path / "d" / "m.gguf").write_bytes(b"x" * 10)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_agent_app(st)), base_url="http://a") as c:
        assert (await c.post("/agent/delete", json={"path": "d/m.gguf"})).status_code == 401
        assert (await c.post("/agent/delete", headers=H, json={"path": "../x.gguf"})).status_code == 400
        st.serving["d/m.gguf"] = 1                       # a peer is copying it
        assert (await c.post("/agent/delete", headers=H, json={"path": "d/m.gguf"})).status_code == 409
        st.serving["d/m.gguf"] = 0
        r = await c.post("/agent/delete", headers=H, json={"path": "d/m.gguf"})
        assert r.status_code == 200 and r.json()["freed_bytes"] == 10
    assert not (tmp_path / "d").exists()                 # emptied folder tidied


# ---- versioned bundle, pushed policy, self-update ----------------------------

def test_bundle_version_is_stable_and_matches_bundle():
    import io, tarfile
    from router.cluster.service import agent_version, build_agent_tarball
    assert build_agent_tarball() == build_agent_tarball()          # deterministic bytes
    tar = tarfile.open(fileobj=io.BytesIO(build_agent_tarball()))
    assert tar.extractfile("VERSION").read().decode() == agent_version()
    assert {"requirements.txt", "router/cluster/agent.py"} <= set(tar.getnames())


async def test_checkin_reply_carries_desired_version_and_per_node_policy(cluster):
    from router.cluster.service import agent_version
    svc, parent, _ = cluster
    svc.config = ClusterConfig(token=TOKEN, agent_policy={"reserve_gb": 30, "checkin_interval_s": 20},
                               agent_policy_nodes={"special": {"reserve_gb": 5}})
    async with httpx.AsyncClient() as c:
        body = lambda nid: {"node_id": nid, "agent_url": "http://127.0.0.1:1", "models": []}
        r = (await c.post(parent + "/cluster/checkin", headers=H, json=body("plain"))).json()
        assert r["desired_version"] == agent_version() and r["policy"] == {"reserve_gb": 30, "checkin_interval_s": 20}
        r = (await c.post(parent + "/cluster/checkin", headers=H, json=body("special"))).json()
        assert r["policy"]["reserve_gb"] == 5 and r["policy"]["checkin_interval_s"] == 20
        svc.config = ClusterConfig(token=TOKEN, auto_update=False)
        assert (await c.post(parent + "/cluster/checkin", headers=H, json=body("plain"))).json()["desired_version"] is None


def test_apply_policy_ignores_unknown_keys_and_floors_interval(tmp_path):
    from router.cluster.agent import apply_policy
    st = AgentState(tmp_path, TOKEN, 0, NoGpus())
    apply_policy(st, {"reserve_gb": 1, "checkin_interval_s": 1, "future_setting": True})
    assert st.reserve_bytes == 1024**3 and st.checkin_interval == 5.0


async def test_self_update_installs_new_release_keeps_previous_and_restarts(cluster, tmp_path):
    from router.cluster.agent import self_update
    from router.cluster.service import agent_version
    svc, parent, _ = cluster
    home = tmp_path / "home"; (home / "releases" / "old").mkdir(parents=True)
    (home / "releases" / "old" / "requirements.txt").write_text(open("requirements-agent.txt").read())  # unchanged: no pip run
    (home / "current").symlink_to(home / "releases" / "old")
    restarted = []
    await self_update(TOKEN, parent, agent_version(), home, restart=lambda: restarted.append(1))
    assert (home / "current").resolve() == (home / "releases" / agent_version()).resolve()
    assert (home / "previous").resolve() == (home / "releases" / "old").resolve()
    assert (home / "current" / "VERSION").read_text() == agent_version() and restarted == [1]
    assert (home / "current" / "router" / "cluster" / "agent.py").exists()


async def test_self_update_failure_leaves_running_release_alone(cluster, tmp_path):
    from router.cluster.agent import self_update
    svc, parent, _ = cluster
    home = tmp_path / "home"; (home / "releases" / "old").mkdir(parents=True)
    (home / "current").symlink_to(home / "releases" / "old")
    with pytest.raises(RuntimeError, match="expected"):
        await self_update(TOKEN, parent, "not-the-masters-version", home, restart=lambda: pytest.fail("must not restart"))
    with pytest.raises(httpx.HTTPStatusError):
        await self_update("wrong-token", parent, "x", home, restart=lambda: None)
    assert (home / "current").resolve() == (home / "releases" / "old").resolve()
    assert not any(p.name.startswith(".") for p in (home / "releases").iterdir())     # no half-installed leftovers


# ---- running models on nodes ---------------------------------------------------
from router.cluster.llama_host import LlamaHost, pick_bin
from router.cluster.remote import RemoteProcess, RoutingSpawner
from router.process_manager import ProcessManagerError

FAKE_SERVER = """#!{py}
import sys, http.server
a = sys.argv[1:]
port, host = int(a[a.index("--port") + 1]), a[a.index("--host") + 1]
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(s):
        s.send_response(200); s.end_headers(); s.wfile.write(b"ok")
    def log_message(*x): pass
http.server.HTTPServer((host, port), H).serve_forever()
"""


def test_pick_bin_prefers_matching_arch_then_generic():
    bins = {"60": "/b60", "70": "/b70", "any": "/gen"}
    caps = {0: "70", 1: "60"}
    assert pick_bin(bins, "0", caps) == "/b70" and pick_bin(bins, "1", caps) == "/b60"
    assert pick_bin(bins, "0,1", caps) == "/gen"          # mixed cards: the generic build
    assert pick_bin({"60": "/b60"}, "0", caps) == "/b60"  # older-arch build still usable
    assert pick_bin({}, "0", caps) is None


async def test_llama_host_refuses_unsafe_requests(tmp_path):
    h = LlamaHost(tmp_path / "models", home=tmp_path, proc_root=tmp_path / "noproc")
    (tmp_path / "models").mkdir(); (tmp_path / "outside.gguf").write_bytes(b"x")
    with pytest.raises(ValueError):
        await h.start(["-m", str(tmp_path / "outside.gguf"), "--port", "1"], {})      # model outside models dir
    with pytest.raises(ValueError):
        await h.start(["--port", "1"], {})                                              # no model
    (tmp_path / "models" / "m.gguf").write_bytes(b"x")
    with pytest.raises(FileNotFoundError):
        await h.start(["-m", str(tmp_path / "models" / "m.gguf"), "--port", "1"], {})   # no llama-server installed


async def test_model_runs_on_a_node_through_the_routing_spawner(cluster, tmp_path):
    svc, parent, add_agent = cluster
    d, url = await add_agent("gpu1")
    (d / "m.gguf").write_bytes(b"x")
    fake = tmp_path / "fake-llama-server"
    fake.write_text(FAKE_SERVER.format(py=sys.executable)); fake.chmod(0o755)
    svc.test_states["gpu1"].llama.bin_override = str(fake)
    await _wait(lambda: asyncio.sleep(0, result=len(svc.registry.online()) == 1))

    class Local:
        async def spawn(self, cmd, env): raise AssertionError("must not start locally")
    spawner = RoutingSpawner(Local(), svc)
    spawner._local_addrs = set()                       # the test node lives on 127.0.0.1 too
    port = _free_port()
    cmd = ["/master/llama-server", "-m", str(d / "m.gguf"), "--host", "127.0.0.1", "--port", str(port)]
    proc = await spawner.spawn(cmd, {"CUDA_VISIBLE_DEVICES": "0", "PATH": "/ignored"})
    try:
        assert isinstance(proc, RemoteProcess) and proc.returncode is None
        async def healthy():
            try:
                return (await httpx.AsyncClient().get(f"http://127.0.0.1:{port}/health")).status_code == 200
            except httpx.HTTPError:
                return False
        await _wait(healthy)                           # the node really started a server for us
        again = await spawner.spawn(cmd, {})           # router restart: same model, same port -> reused
        assert again._sid == proc._sid
    finally:
        proc.terminate()
    assert await asyncio.wait_for(proc.wait(), 20) == 0
    assert proc.returncode == 0
    await _wait(lambda: asyncio.sleep(0, result=not svc.test_states["gpu1"].llama.running()))   # and it is really gone


async def test_routing_spawner_rejects_unknown_offline_or_hot_hosts(cluster):
    svc, parent, add_agent = cluster
    spawner = RoutingSpawner(type("L", (), {"spawn": lambda *a: None})(), svc)
    spawner._local_addrs = set()
    with pytest.raises(ProcessManagerError, match="not a registered cluster node"):
        await spawner.spawn(["x", "--host", "10.9.9.9", "--port", "1"], {})


def test_finds_llama_server_from_a_running_process(tmp_path):
    from router.cluster.llama_host import discover_bins, external_servers
    binary = tmp_path / "opt" / "llama-server"; binary.parent.mkdir(); binary.write_text("x")
    proc = tmp_path / "proc"
    (proc / "77").mkdir(parents=True); (proc / "78").mkdir()
    (proc / "77" / "cmdline").write_bytes(f"{binary}\0-m\0/m/x.gguf\0--port\08080\0".encode())
    (proc / "78" / "cmdline").write_bytes(b"/usr/bin/python3\0app.py\0")
    ext = external_servers(proc)
    assert [(e["pid"], e["args"]) for e in ext] == [(77, ["-m", "/m/x.gguf", "--port", "8080"])]
    assert discover_bins(tmp_path / "nohome", proc_root=proc)["any"] == str(binary)


# ---- diagnostics, config, adoption -----------------------------------------------
from router.cluster import diag


@pytest.mark.parametrize("cmd", [["ps", "aux"], ["docker", "ps"], ["nvidia-smi", "-L"], ["systemctl", "status", "x.service"],
                                 ["find", "/opt", "-name", "llama-server"], ["ollama", "list"], ["ip", "-br", "addr"],
                                 ["cat", "/etc/os-release"], ["ls", "-la", "/mnt"]])
def test_diag_allows_read_only_inspection(cmd):
    diag.check_command(cmd)


@pytest.mark.parametrize("cmd", [["rm", "-rf", "x"], ["bash", "-c", "id"], ["/bin/ls"], ["docker", "run", "x"], ["docker", "rm", "x"],
                                 ["nvidia-smi", "-pl", "100"], ["nvidia-smi", "--gpu-reset"], ["systemctl", "restart", "x"],
                                 ["find", "/", "-delete"], ["find", ".", "-exec", "id", ";"], ["ip", "link", "set", "eth0", "down"],
                                 ["cat", "/root/.ssh/id_rsa"], ["cat", "/opt/agent/token"], ["ollama", "pull", "x"], [], ["ls", "x\0y"]])
def test_diag_refuses_anything_that_changes_state_or_reads_secrets(cmd):
    with pytest.raises(ValueError):
        diag.check_command(cmd)


def test_diag_run_reports_missing_programs_and_caps_nothing_dangerous():
    r = diag.run_readonly(["ollama", "--version"])
    assert r["found"] in (True, False)                      # either way: no exception, no shell
    assert diag.run_readonly(["uname"])["returncode"] == 0


def test_diag_find_locates_files_by_name(tmp_path):
    (tmp_path / "a" / "b").mkdir(parents=True); (tmp_path / "a" / "b" / "llama-server").write_text("x")
    assert diag.find_files(["llama-server"], roots=[tmp_path]) == [str(tmp_path / "a" / "b" / "llama-server")]


def test_diag_probe_only_reaches_this_machine():
    with pytest.raises(ValueError):
        diag.probe_local("http://169.254.169.254/latest/meta-data")
    with pytest.raises(ValueError):
        diag.probe_local("file:///etc/passwd")


async def test_agent_diag_and_config_routes(tmp_path):
    st = AgentState(tmp_path, TOKEN, 0, NoGpus())
    fake = tmp_path / "bin" / "llama-server"; fake.parent.mkdir(); fake.write_text("#!/bin/sh\n"); fake.chmod(0o755)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_agent_app(st)), base_url="http://a") as c:
        assert (await c.get("/agent/diag")).status_code == 401
        snap = (await c.get("/agent/diag", headers=H)).json()
        assert snap["hostname"] and "llama_server_processes" in snap and "docker" in snap
        assert (await c.post("/agent/diag/run", headers=H, json={"cmd": ["rm", "-rf", "/"]})).status_code == 400
        assert (await c.post("/agent/config", headers=H, json={"llama_server_bin": "/bin/ls"})).status_code == 400   # not named llama-server
        assert (await c.post("/agent/config", headers=H, json={"llama_server_bin": str(fake)})).status_code == 200
    assert st.llama.bin_override == str(fake)
    assert AgentState(tmp_path, TOKEN, 0, NoGpus()).llama.bin_override == str(fake)       # survives a restart


async def test_llama_host_adopts_a_running_server_and_never_kills_it(tmp_path):
    models = tmp_path / "models"; models.mkdir(); (models / "m.gguf").write_bytes(b"x")
    proc = tmp_path / "proc"; (proc / "55").mkdir(parents=True)
    (proc / "55" / "cmdline").write_bytes(f"/opt/llama-server\0-m\0{models / 'm.gguf'}\0--port\08123\0".encode())
    h = LlamaHost(models, home=tmp_path, proc_root=proc)
    d = await h.start(["-m", str(models / "m.gguf"), "--host", "10.0.0.5", "--port", "8123"], {})
    assert d["adopted"] and d["running"] and d["id"] == "ext55"
    assert h.running()[0]["id"] == "ext55"
    out = await h.stop("ext55")                              # detach only
    assert out["detached"] and h.get("ext55") is None


async def test_llama_host_accepts_models_from_approved_extra_folders(tmp_path):
    models, extra = tmp_path / "models", tmp_path / "other"; models.mkdir(); extra.mkdir()
    (extra / "big.gguf").write_bytes(b"x")
    h = LlamaHost(models, home=tmp_path, proc_root=tmp_path / "noproc")
    with pytest.raises(ValueError, match="inside one of"):
        await h.start(["-m", str(extra / "big.gguf"), "--port", "1"], {})
    h.extra_model_dirs = [extra.resolve()]
    with pytest.raises(FileNotFoundError, match="no llama-server"):      # now passes validation, stops at "no binary"
        await h.start(["-m", str(extra / "big.gguf"), "--port", "1"], {})


async def test_agent_config_sets_extra_model_dirs_and_rejects_bad_ones(tmp_path):
    (tmp_path / "ok").mkdir()
    st = AgentState(tmp_path / "m", TOKEN, 0, NoGpus()); (tmp_path / "m").mkdir()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_agent_app(st)), base_url="http://a") as c:
        assert (await c.post("/agent/config", headers=H, json={"extra_model_dirs": ["/"]})).status_code == 400
        assert (await c.post("/agent/config", headers=H, json={"extra_model_dirs": [str(tmp_path / "nope")]})).status_code == 400
        r = await c.post("/agent/config", headers=H, json={"extra_model_dirs": [str(tmp_path / "ok")]})
        assert r.status_code == 200 and r.json()["extra_model_dirs"] == [str((tmp_path / "ok").resolve())]
    assert AgentState(tmp_path / "m", TOKEN, 0, NoGpus()).llama.extra_model_dirs == [(tmp_path / "ok").resolve()]


async def test_agent_config_node_env_is_validated_persisted_and_wins(tmp_path):
    (tmp_path / "m").mkdir()
    st = AgentState(tmp_path / "m", TOKEN, 0, NoGpus())
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_agent_app(st)), base_url="http://a") as c:
        assert (await c.post("/agent/config", headers=H, json={"llama_env": {"LD_PRELOAD": "/x.so"}})).status_code == 400
        assert (await c.post("/agent/config", headers=H, json={"llama_env": {"GGML_CUDA_P2P": "1; rm -rf"}})).status_code == 400
        r = await c.post("/agent/config", headers=H, json={"llama_env": {"GGML_CUDA_P2P": "1", "LLAMA_SPEC_DRAFT_TOPK": "20"}})
        assert r.status_code == 200 and r.json()["llama_env"]["GGML_CUDA_P2P"] == "1"
    assert AgentState(tmp_path / "m", TOKEN, 0, NoGpus()).llama.default_env == {"GGML_CUDA_P2P": "1", "LLAMA_SPEC_DRAFT_TOPK": "20"}


# ---- warm-up of remote models and live llama status -------------------------------
from router.cluster.remote import WarmupHealthChecker, WarmupState


class _Health:
    def __init__(self): self.up = True; self.calls = 0
    async def is_healthy(self, url): self.calls += 1; return self.up


async def _settle(): await asyncio.sleep(0.05)


async def test_remote_model_is_held_back_until_warm_up_succeeds_then_not_repeated():
    posts = []
    async def post(url): posts.append(url)
    warm, inner = WarmupState(post=post), _Health()
    checker = WarmupHealthChecker(inner, warm)
    url = "http://node:1"
    assert await checker.is_healthy(url) is True and posts == []        # not a remote model: untouched
    warm.reset(url)                                                      # the spawner started it remotely
    assert await checker.is_healthy(url) is False                        # healthy, but warm-up now running
    await _settle()
    assert await checker.is_healthy(url) is True and posts == [url]      # warm
    assert await checker.is_healthy(url) is True and posts == [url]      # not warmed twice
    warm.reset(url)                                                      # restarted: warm again
    assert await checker.is_healthy(url) is False
    await _settle(); assert await checker.is_healthy(url) is True and posts == [url, url]


async def test_warm_up_failure_keeps_the_model_unready_and_retries():
    attempts = []
    async def post(url):
        attempts.append(url)
        if len(attempts) == 1: raise httpx.RemoteProtocolError("server crashed")
    warm = WarmupState(post=post); checker = WarmupHealthChecker(_Health(), warm)
    warm.reset("http://n:1")
    assert await checker.is_healthy("http://n:1") is False; await _settle()
    assert await checker.is_healthy("http://n:1") is False; await _settle()    # retry started
    assert await checker.is_healthy("http://n:1") is True and len(attempts) == 2


async def test_unhealthy_server_is_never_warmed_and_embedding_models_skip_warm_up():
    posts = []
    async def post(url): posts.append(url)
    warm, inner = WarmupState(post=post), _Health()
    checker = WarmupHealthChecker(inner, warm)
    warm.reset("http://n:1"); inner.up = False
    assert await checker.is_healthy("http://n:1") is False and posts == []
    inner.up = True
    warm.reset("http://n:2", skip=True)
    assert await checker.is_healthy("http://n:2") is True and posts == []


def test_warm_up_prompt_is_longer_than_the_prompt_that_crashed_the_fork():
    from router.cluster.remote import WARMUP_PROMPT
    assert len(WARMUP_PROMPT.split()) >= 30          # ~50 tokens; the crash was at ~10


async def test_cluster_llama_status_is_live_and_marks_unreachable_nodes_stale():
    from fastapi import FastAPI
    class Agents(FakeAgents):
        async def request(self, node, method, path, json=None, timeout=30):
            if node.node_id == "down": raise httpx.ConnectError("x")
            return 200, {"running": [], "bins": {}}
    reg = NodeRegistry(clock=lambda: 1000.0)
    svc = ClusterService(ClusterConfig(token=TOKEN), registry=reg, agents=Agents())
    reg.upsert("up", "http://up", info={"llama": {"running": [{"id": "old"}]}}); reg.upsert("down", "http://down", info={"llama": {"running": [{"id": "old"}]}})
    app = FastAPI(); svc.install(app)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://m") as c:
        nodes = (await c.get("/cluster/llama")).json()["nodes"]
    assert nodes["up"] == {"running": [], "bins": {}, "stale": False}                 # fresh answer, not the old check-in
    assert nodes["down"]["running"] == [{"id": "old"}] and nodes["down"]["stale"] is True


# ---- tool-calling warm-up: the model reports on its own node ------------------------
from router.cluster.remote import run_tool_warmup, TOOLS


class _ToolAgents:
    def __init__(self): self.calls = []
    async def request(self, node, method, path, json=None, timeout=30):
        self.calls.append((method, path, json))
        if path == "/agent/diag": return 200, {"hostname": "node1", "os": "Linux Mint", "nvidia": {"gpus": ["V100"]}, "listening": [{"local": f"0.0.0.0:{i}"} for i in range(30)], "secret_extra": "x"}
        if path == "/agent/diag/run": return (400, {"detail": "not allowed"}) if json["cmd"][0] == "rm" else (200, {"stdout": "ok", "stderr": "", "returncode": 0})
        return 404, {}


def _llm(replies, seen):
    """A fake llama-server /v1/chat/completions that returns `replies` in order."""
    it = iter(replies)
    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": next(it)}]})
    return httpx.MockTransport(handler)


def _call(i, name, args): return {"id": f"c{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


async def test_tool_warmup_runs_the_models_tool_calls_and_records_its_report():
    seen, agents, got = [], _ToolAgents(), []
    node = NodeRegistry().upsert("n", "http://n")
    llm = _llm([{"content": "", "tool_calls": [_call(1, "get_system_snapshot", {}), _call(2, "run_diagnostic", {"cmd": ["df", "-h"]})]},
                {"content": "node1: Linux Mint, one V100."}], seen)
    await run_tool_warmup("http://x", node, agents, got.append, transport=llm)
    assert got == ["node1: Linux Mint, one V100."]
    assert seen[0]["tools"] == TOOLS and seen[0]["messages"][0]["role"] == "system"
    tool_msgs = [m for m in seen[1]["messages"] if m["role"] == "tool"]
    assert len(tool_msgs) == 2 and "node1" in tool_msgs[0]["content"]
    assert "secret_extra" not in tool_msgs[0]["content"]                       # only the chosen snapshot fields
    assert tool_msgs[0]["content"].count("0.0.0.0") == 12                      # ports capped
    assert [c[1] for c in agents.calls] == ["/agent/diag", "/agent/diag/run"]


async def test_tool_warmup_cannot_be_used_to_run_anything_but_allowed_diagnostics():
    seen, agents, got = [], _ToolAgents(), []
    node = NodeRegistry().upsert("n", "http://n")
    llm = _llm([{"content": "", "tool_calls": [_call(1, "run_diagnostic", {"cmd": ["rm", "-rf", "/"]}), _call(2, "format_disk", {})]},
                {"content": "done"}], seen)
    await run_tool_warmup("http://x", node, agents, got.append, transport=llm)
    results = [m["content"] for m in seen[1]["messages"] if m["role"] == "tool"]
    assert "not allowed" in results[0] and "unknown tool" in results[1]         # refused by the agent / not a tool at all


async def test_tool_warmup_stops_after_max_rounds_without_looping_forever():
    seen, got = [], []
    node = NodeRegistry().upsert("n", "http://n")
    llm = _llm([{"content": "", "tool_calls": [_call(i, "get_system_snapshot", {})]} for i in range(10)], seen)
    await run_tool_warmup("http://x", node, _ToolAgents(), got.append, transport=llm, max_rounds=3)
    assert len(seen) == 3 and "did not finish" in got[0]


async def test_default_warmup_falls_back_to_plain_when_the_server_rejects_tools(monkeypatch):
    plain, recorded = [], []
    class W(WarmupState):
        @staticmethod
        async def _plain_post(base_url): plain.append(base_url)
    async def reject(*a, **k): raise httpx.HTTPStatusError("no tools", request=httpx.Request("POST", "http://x"), response=httpx.Response(400))
    monkeypatch.setattr("router.cluster.remote.run_tool_warmup", reject)
    w = W(agents=_ToolAgents(), record=lambda *a: recorded.append(a), mode="report")
    w.reset("http://n:1", node=NodeRegistry().upsert("n", "http://n"))
    await w._default_post("http://n:1")
    assert plain == ["http://n:1"] and recorded == []


def test_cluster_stores_and_serves_node_reports():
    reg = NodeRegistry(); svc = ClusterService(ClusterConfig(token=TOKEN), registry=reg)
    node = reg.upsert("n", "http://n")
    assert svc.node_view(node)["model_report"] is None
    svc.record_node_report("n", "all good", "http://n:1")
    assert svc.node_view(node)["model_report"]["text"] == "all good"


def test_warmup_is_off_by_default_and_only_valid_modes_are_accepted(tmp_path):
    from router.cluster.service import load_cluster_config
    f = tmp_path / "r.yaml"
    tok = tmp_path / "t"; tok.write_text("tok")
    for extra, want in (("", "off"), (", warmup: report", "report"), (", warmup: plain", "plain"), (", warmup: nonsense", "off")):
        f.write_text(f"cluster: {{token_file: {tok}{extra}}}")
        assert load_cluster_config(f, {}).warmup == want


async def test_warmup_off_means_the_spawner_never_asks_for_one():
    warm = WarmupState(mode="off")
    class Agents(FakeAgents):
        async def llama_start(self, node, args, env): return 200, {"id": "x"}
    reg = NodeRegistry(clock=lambda: 1000.0)
    svc = ClusterService(ClusterConfig(token=TOKEN), registry=reg, agents=Agents())
    reg.upsert("n", "http://10.0.0.7:18500"); reg.record_probe("n", True)
    spawner = RoutingSpawner(type("L", (), {})(), svc, warm); spawner._local_addrs = set()
    proc = await spawner.spawn(["x", "-m", "m.gguf", "--host", "10.0.0.7", "--port", "18101"], {})
    assert not warm.tracked("http://10.0.0.7:18101")                 # untouched: health checks pass straight through
    proc._task.cancel()


# ---- excluding a GPU from tensor-split pairing ----------------------------------------
async def test_tensor_split_that_pairs_an_excluded_gpu_is_refused_but_layer_split_and_single_cards_are_fine(tmp_path):
    models = tmp_path / "m"; models.mkdir(); (models / "x.gguf").write_bytes(b"x")
    h = LlamaHost(models, home=tmp_path, proc_root=tmp_path / "noproc", gpu_caps=lambda: {0: "70", 1: "60"})
    h.no_tensor_split_gpus = {0}
    base = ["-m", str(models / "x.gguf"), "--port", "1"]
    for args, env in ((base + ["-sm", "tensor"], {"CUDA_VISIBLE_DEVICES": "0,1"}), (base + ["--split-mode", "tensor"], {})):
        with pytest.raises(ValueError, match="excluded from paired tensor"):
            h._validate(args, env)                                      # explicit pair, or no restriction = all GPUs
    h._validate(base + ["-sm", "layer"], {"CUDA_VISIBLE_DEVICES": "0,1"})          # layer split may use both
    h._validate(base + ["-sm", "tensor"], {"CUDA_VISIBLE_DEVICES": "0"})           # the first card on its own
    h._validate(base + ["-sm", "tensor"], {"CUDA_VISIBLE_DEVICES": "1"})           # the second card on its own


async def test_agent_config_persists_the_excluded_gpus(tmp_path):
    (tmp_path / "m").mkdir()
    st = AgentState(tmp_path / "m", TOKEN, 0, NoGpus())
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_agent_app(st)), base_url="http://a") as c:
        assert (await c.post("/agent/config", headers=H, json={"no_tensor_split_gpus": ["x"]})).status_code == 400
        r = await c.post("/agent/config", headers=H, json={"no_tensor_split_gpus": [0]})
        assert r.json()["no_tensor_split_gpus"] == [0]
    assert AgentState(tmp_path / "m", TOKEN, 0, NoGpus()).llama.no_tensor_split_gpus == {0}
