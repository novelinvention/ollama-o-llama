"""Production entrypoint: wires create_app() to the REAL components
(AsyncioProcessSpawner, HttpHealthChecker, HttpChatBackend,
NvidiaSmiGpuStatusProvider -- everything tests replace with fakes) and
runs it with uvicorn.

    python -m router.main [path/to/router.yaml]

Defaults to router.yaml in the current directory. This is deliberately
the ONLY place in the repo that constructs the real (non-fake)
ProcessSpawner/HealthChecker/ChatBackend/GpuStatusProvider together --
router/app.py and router/process_manager.py stay agnostic of which set
they're given, which is what makes the whole test suite fast and
hermetic.
"""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import uvicorn

from router.app import create_app
from router.backend import HttpChatBackend
from router.check import check, render
from router.cluster.autopool import AutoPool, load_autopool_rules
from router.cluster.service import ClusterService, load_cluster_config
from router.cluster.thermal import ThermalTracker, load_thermal_policy
from router.gpu_status import NvidiaSmiGpuStatusProvider
from router.models import load_router_config
from router.cluster.remote import RoutingSpawner, WarmupHealthChecker, WarmupState
from router.process_manager import AsyncioProcessSpawner, HttpHealthChecker, ProcessManager
from router.telemetry import Telemetry


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    config_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("router.yaml")
    if not config_path.is_file():
        raise SystemExit(render(check(config_path)))

    for level, what, fix in check(config_path):
        logging.getLogger("router.check").warning("%s: %s -- fix: %s", level, what, fix)
    try:
        router_config = load_router_config(config_path)
    except Exception:
        raise SystemExit(render(check(config_path))) from None
    backend = HttpChatBackend()
    # 10MB per file, 5 rotated backups kept -> ~60MB worst-case total for
    # this audit log, regardless of how long the router runs or how many
    # requests it sees. The in-memory dashboard (max_records, Telemetry's
    # other bound) is unaffected either way -- this only caps the
    # on-disk JSONL sink, which has no size limit at all if left unset.
    telemetry = Telemetry(
        jsonl_path=Path("logs/telemetry.jsonl"),
        jsonl_max_bytes=10 * 1024 * 1024,
        jsonl_backup_count=5,
    )
    gpu_status = NvidiaSmiGpuStatusProvider()

    cluster_config = load_cluster_config(config_path, dict(os.environ))
    thermal_policy = load_thermal_policy(config_path)
    thermal = ThermalTracker(thermal_policy) if thermal_policy else None
    cluster = ClusterService(cluster_config, thermal=thermal) if cluster_config else None
    # Models whose `host:` is a cluster node start on that node; the rest start here, as before.
    warm = (WarmupState(agents=cluster.agents, record=cluster.record_node_report, mode=cluster_config.warmup)
            if cluster else WarmupState(mode="off"))
    process_manager = ProcessManager(config=router_config, spawner=RoutingSpawner(AsyncioProcessSpawner(), cluster, warm),
                                     health_checker=WarmupHealthChecker(HttpHealthChecker(), warm),
                                     health_timeout=90.0,    # a cold remote load plus its tool-calling warm-up can pass 45 s
                                     # A configuration switch can cold-load a large model from a slow disk: allow well over the default.
                                     activation_health_timeout=600.0)

    # `cluster.autopool` in router.yaml: nodes that can run a group's template model join that group by themselves
    pool_rules = load_autopool_rules(config_path, router_config) if cluster else []
    autopool = AutoPool(router_config, cluster, process_manager, pool_rules) if pool_rules else None

    app = create_app(
        process_manager=process_manager,
        backend=backend,
        router_config=router_config,
        telemetry=telemetry,
        gpu_status=gpu_status,
        cluster=cluster,
        thermal=thermal,
        autopool=autopool,
    )

    uvicorn.run(app, host=router_config.listen.host, port=router_config.listen.port, log_level="info")


if __name__ == "__main__":
    main()
