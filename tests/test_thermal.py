import pytest

from router.cluster.thermal import CRITICAL, HOT, OK, ThermalPolicy, ThermalTracker, load_thermal_policy


def _t():
    return ThermalTracker(ThermalPolicy(warn_c=80, critical_c=87, resume_c=75))


def test_states_escalate_and_recover_with_hysteresis():
    t = _t()
    assert t.update("n:0", 60) == OK
    assert t.update("n:0", 80) == HOT
    assert t.update("n:0", 78) == HOT          # below warn but above resume: still hot, no flapping
    assert t.update("n:0", 75) == OK
    assert t.update("n:0", 90) == CRITICAL
    assert t.update("n:0", 84) == HOT          # cooled below critical: hot, not ok
    assert t.update("n:0", 70) == OK


def test_missing_reading_changes_nothing():
    t = _t(); t.update("n:0", 90)
    assert t.update("n:0", None) == CRITICAL


def test_worst_and_bad_policy():
    assert _t().worst([OK, HOT, OK]) == HOT and _t().worst([]) == OK
    with pytest.raises(ValueError):
        ThermalPolicy(warn_c=90, critical_c=85, resume_c=70)


def test_load_policy_from_yaml(tmp_path):
    f = tmp_path / "r.yaml"; f.write_text("thermal:\n  warn_c: 78\n  critical_c: 85\n  resume_c: 70\n")
    assert load_thermal_policy(f) == ThermalPolicy(78, 85, 70)
    f.write_text("models: {}\n"); assert load_thermal_policy(f) is None


# ---- load balancer and cluster integration ----------------------------------
from router.cluster.service import ClusterConfig, ClusterService
from router.cluster.registry import NodeRegistry
from router.load_balancer import pick_member
from router.models import ListenConfig, ModelConfig, RouterConfig
from router.telemetry import Telemetry


class _PM:
    def describe_loaded(self): return []


class _Gpus:
    def __init__(self, temps): self.temps = temps
    async def read(self):
        return [{"index": i, "utilization_pct": 50, "temperature_c": t} for i, t in self.temps.items()]


def _cfg():
    def m(dev): return ModelConfig(name="n", gguf="x.gguf", port=1, cuda_visible_devices=dev)
    return RouterConfig(listen=ListenConfig(), models={"a": m("0"), "b": m("1")}, llama_server_bin="x")


async def test_load_balancer_avoids_hot_and_skips_critical_gpus():
    th = _t()
    pick = lambda temps, tr=th: pick_member(["a", "b"], Telemetry(), _PM(), _cfg(), _Gpus(temps), tr)
    assert await pick({0: 60, 1: 60}) == "a"            # all cool: normal tie-break
    assert await pick({0: 82, 1: 60}) == "b"            # a is hot: prefer b
    assert await pick({0: 60, 1: 90}) == "a"            # b critical: skipped
    t2 = _t()
    assert await pick({0: 90, 1: 91}, t2) in ("a", "b") # everything critical: still routable


def test_cluster_load_factor_follows_gpu_temperature():
    th = _t()
    reg = NodeRegistry(clock=lambda: 1000.0)
    svc = ClusterService(ClusterConfig(token="t"), registry=reg, thermal=th)
    reg.upsert("n", "http://n", gpus=[{"index": 0, "temperature_c": 60}, {"index": 1, "temperature_c": 60}]); reg.record_probe("n", True)
    def report(t0, t1):
        reg.upsert("n", "http://n", gpus=[{"index": 0, "temperature_c": t0}, {"index": 1, "temperature_c": t1}])
        th.update("n:0", t0); th.update("n:1", t1)
        return svc.load_factor("n")
    assert report(60, 60) == 1.0
    assert report(60, 82) == 0.5            # one hot card halves the node's share
    assert report(88, 60) == 0.0            # one critical card takes the node out
    assert report(76, 60) == 0.5            # still cooling (above resume): not back to full yet
    assert report(70, 60) == 1.0
    assert svc.load_factor("missing") == 0.0
