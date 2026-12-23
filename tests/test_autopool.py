"""Auto-pool: nodes that can run a group's template model join the group by themselves (router/cluster/autopool.py)."""
from __future__ import annotations

import asyncio

import pytest

from router.cluster.autopool import AutoPool, PoolRule, load_autopool_rules
from router.cluster.registry import NodeRegistry
from router.models import ModelConfig
from router.process_manager import ProcessManager
from tests.conftest import make_router_config

TEMPLATE_GGUF = "/srv/models/q/Q.gguf"
ENGINE = {"llama": {"bins": {"any": "/usr/local/bin/llama-server"}}}
GPUS = [{"index": 0, "memory_total_mib": 16384}, {"index": 1, "memory_total_mib": 16384}]


class FakeCluster:
    def __init__(self) -> None:
        self.registry = NodeRegistry()
        self.ensured: list[tuple[str, str]] = []

    async def ensure(self, node_id: str, path: str) -> dict:
        self.ensured.append((node_id, path))
        return {"started": True}

    def add(self, node_id: str, ip: str, *, models=None, gpus=GPUS, info=ENGINE, models_dir="/srv/models"):
        self.registry.upsert(node_id, f"http://{ip}:18500", models=[{"path": "q/Q.gguf", "size_bytes": 1}] if models is None else models,
                             gpus=gpus, models_dir=models_dir, info=info)
        self.registry.record_probe(node_id, True)

    def drop(self, node_id: str) -> None:
        for _ in range(3):
            self.registry.record_probe(node_id, False)


def build(spawner, health_checker, clock, **rule_kw):
    config = make_router_config(
        extra_models={
            "import-a": ModelConfig(name="import-a", gguf=TEMPLATE_GGUF, port=18015, cuda_visible_devices="0", ctx_size=32768),
            "import-b": ModelConfig(name="import-b", gguf=TEMPLATE_GGUF, port=18016, cuda_visible_devices="1"),
        },
        groups={"import": ["import-a", "import-b"]},
    )
    cluster = FakeCluster()
    pm = ProcessManager(config=config, spawner=spawner, health_checker=health_checker, clock=clock, health_poll_interval=0)
    pool = AutoPool(config, cluster, pm, [PoolRule(group="import", template="import-a", **rule_kw)], clock=clock,
                    local_addrs={"127.0.0.1", "10.0.0.1"})
    return config, cluster, pm, pool


async def settle(pool: AutoPool) -> None:
    await pool.reconcile()
    await asyncio.gather(*list(pool._loading.values()), return_exceptions=True)


async def test_node_with_engine_and_model_joins_with_one_member_per_gpu(spawner, health_checker, clock):
    config, cluster, pm, pool = build(spawner, health_checker, clock)
    cluster.add("node-a", "10.0.0.9")
    await settle(pool)

    assert config.groups["import"] == ["import-a", "import-b", "import-node-a-g0", "import-node-a-g1"]
    g1 = config.models["import-node-a-g1"]
    assert (g1.host, g1.port, g1.cuda_visible_devices, g1.gguf, g1.ctx_size) == ("10.0.0.9", 18016, "1", TEMPLATE_GGUF, 32768)
    assert not g1.always_on and not g1.preload
    assert pm.is_pinned("import-node-a-g0") and pm.get_loaded("import-node-a-g0") is not None


async def test_member_uses_the_nodes_own_models_dir(spawner, health_checker, clock):
    config, cluster, pm, pool = build(spawner, health_checker, clock)
    cluster.add("node-a", "10.0.0.9", models_dir="/srv/data/Models")
    await settle(pool)
    assert config.models["import-node-a-g0"].gguf == "/srv/data/Models/q/Q.gguf"


async def test_node_without_engine_or_model_or_that_is_this_machine_is_ignored(spawner, health_checker, clock):
    config, cluster, pm, pool = build(spawner, health_checker, clock)
    cluster.add("no-engine", "10.0.0.2", info={"llama": {"bins": {}}})
    cluster.add("no-model", "10.0.0.3", models=[{"path": "other/x.gguf", "size_bytes": 1}])
    cluster.add("this-box", "127.0.0.1")
    await settle(pool)
    assert config.groups["import"] == ["import-a", "import-b"]
    assert cluster.ensured == []          # fetch_model is off by default: nothing is ever copied on its own


async def test_fetch_model_asks_the_cluster_to_copy_once(spawner, health_checker, clock):
    config, cluster, pm, pool = build(spawner, health_checker, clock, fetch_model=True)
    cluster.add("this-box", "10.0.0.1", models=[{"path": "q/Q.gguf", "size_bytes": 1}], info={})       # the master's own agent
    cluster.add("no-model", "10.0.0.3", models=[])
    await pool.reconcile()
    await pool.reconcile()
    await asyncio.sleep(0)
    assert cluster.ensured == [("no-model", "q/Q.gguf")]      # once, however many passes
    assert config.groups["import"] == ["import-a", "import-b"]


async def test_min_vram_skips_small_cards(spawner, health_checker, clock):
    config, cluster, pm, pool = build(spawner, health_checker, clock, min_vram_mib=12 * 1024)
    cluster.add("node-a", "10.0.0.9", gpus=[{"index": 0, "memory_total_mib": 16384}, {"index": 1, "memory_total_mib": 8192}])
    await settle(pool)
    assert config.groups["import"] == ["import-a", "import-b", "import-node-a-g0"]


async def test_offline_node_leaves_the_pool_and_returns_by_itself(spawner, health_checker, clock):
    config, cluster, pm, pool = build(spawner, health_checker, clock)
    cluster.add("node-a", "10.0.0.9")
    await settle(pool)
    assert "import-node-a-g0" in config.groups["import"]

    cluster.drop("node-a")
    await settle(pool)
    assert config.groups["import"] == ["import-a", "import-b"]
    assert not pm.is_pinned("import-node-a-g0") and pm.get_loaded("import-node-a-g0") is None

    cluster.add("node-a", "10.0.0.9")          # check-in + probe again
    await settle(pool)
    assert "import-node-a-g0" in config.groups["import"] and "import-node-a-g1" in config.groups["import"]


async def test_a_member_that_fails_to_load_is_not_admitted_and_is_retried_later(spawner, health_checker, clock):
    config, cluster, pm, pool = build(spawner, health_checker, clock)
    spawner._fail_for = {TEMPLATE_GGUF}        # every spawn of this file fails
    cluster.add("node-a", "10.0.0.9")
    await settle(pool)
    assert config.groups["import"] == ["import-a", "import-b"]          # never admitted, so no request can reach it
    assert "import-node-a-g0" in pool.status()["errors"]

    spawns = len(spawner.calls)
    await settle(pool)
    assert len(spawner.calls) == spawns                                   # still inside the back-off window

    spawner._fail_for = set()
    clock.advance(61)
    await settle(pool)
    assert config.groups["import"] == ["import-a", "import-b", "import-node-a-g0", "import-node-a-g1"]


async def test_pool_switches_off_while_a_configuration_without_the_template_is_active(spawner, health_checker, clock):
    config, cluster, pm, pool = build(spawner, health_checker, clock)
    object.__setattr__(config, "configurations", {"imports": ["import-a", "import-b"], "coding": ["narrator"]})
    cluster.add("node-a", "10.0.0.9")
    await settle(pool)
    assert "import-node-a-g0" in config.groups["import"]

    pm._active_configuration = "coding"
    await settle(pool)
    assert config.groups["import"] == ["import-a", "import-b"]

    pm._active_configuration = "imports"
    await settle(pool)
    assert "import-node-a-g0" in config.groups["import"]


async def test_load_balancer_can_pick_a_pool_member(spawner, health_checker, clock, gpu_status):
    from router.load_balancer import pick_member
    from router.telemetry import Telemetry
    config, cluster, pm, pool = build(spawner, health_checker, clock)
    cluster.add("node-a", "10.0.0.9")
    await settle(pool)
    telemetry = Telemetry(clock=clock)
    # the two declared members are busy; the remote ones are idle
    for m in ("import-a", "import-b"):
        telemetry.start_request(m, m, [])
    picked = await pick_member(config.groups["import"], telemetry, pm, config, gpu_status)
    assert picked.startswith("import-node-a-g")


def test_rules_are_read_and_validated_from_router_yaml(tmp_path):
    config = make_router_config(
        extra_models={"import-a": ModelConfig(name="import-a", gguf="/x.gguf", port=18015, cuda_visible_devices="0"),
                      "big": ModelConfig(name="big", gguf="/y.gguf", port=18020, cuda_visible_devices="0,1")},
        groups={"import": ["import-a"]})
    f = tmp_path / "router.yaml"
    f.write_text("cluster:\n  autopool:\n    - {group: import, template: import-a, nodes: [n1, n2], min_vram_gb: 15, fetch_model: true}\n")
    (rule,) = load_autopool_rules(f, config)
    assert (rule.group, rule.template, rule.nodes, rule.min_vram_mib, rule.fetch_model) == ("import", "import-a", ("n1", "n2"), 15360, True)

    for bad in ("{group: nope, template: import-a}", "{group: import, template: nope}", "{group: import, template: big}"):
        f.write_text(f"cluster:\n  autopool:\n    - {bad}\n")
        with pytest.raises(ValueError):
            load_autopool_rules(f, config)
    f.write_text("cluster: {}\n")
    assert load_autopool_rules(f, config) == []


def test_local_addresses_include_the_machines_interface_addresses():
    from router.cluster.remote import local_addresses
    assert "127.0.0.1" in local_addresses()
    import subprocess
    lan = subprocess.run(["hostname", "-I"], capture_output=True, text=True).stdout.split()
    assert set(lan) <= local_addresses()


async def test_machines_own_address_that_appears_late_is_not_treated_as_a_remote_node(monkeypatch):
    """At boot the LAN address can be assigned after the router starts; the pool must not make members for this machine."""
    import router.cluster.autopool as ap
    import router.cluster.remote as remote
    known = {"127.0.0.1"}
    state: dict = {}
    monkeypatch.setattr(remote, "local_addresses", lambda: {"127.0.0.1", "192.0.2.200"})
    assert "192.0.2.200" not in known
    remote.refresh_local_addresses(known, state)
    assert "192.0.2.200" in known
    known.discard("192.0.2.200")
    remote.refresh_local_addresses(known, state)        # within 10 s: not asked again
    assert "192.0.2.200" not in known
