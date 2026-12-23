"""Picks which model serves a request made against a load-balancer group (router.yaml's `groups:`). It only reads
state that already exists (requests in progress, last-used times, GPU utilization).

Strategy: fewest requests in progress first; ties go to the member unused for longest (a never-loaded one counts as
oldest). A member that looks stuck is skipped: see _is_stuck.
"""
from __future__ import annotations

from router.cluster.thermal import CRITICAL, ThermalTracker, _RANK
from router.gpu_status import GpuStatusProvider
from router.models import RouterConfig
from router.process_manager import ProcessManager
from router.telemetry import Telemetry

# Long enough not to flag a slow but working request, short enough to catch a hang.
_STUCK_DURATION_THRESHOLD_SECONDS = 90.0
# nvidia-smi's utilization.gpu is a coarse instantaneous sample, not an
# average -- a couple percent of jitter/noise is normal even at genuine
# idle, so this isn't a strict "== 0" check.
_IDLE_UTILIZATION_PCT = 2


async def _is_stuck(name: str, telemetry: Telemetry, router_config: RouterConfig, gpu_status: GpuStatusProvider) -> bool:
    """A member counts as stuck only when BOTH hold:

    1. its oldest request has run longer than _STUCK_DURATION_THRESHOLD_SECONDS, and
    2. the GPUs it runs on are at about idle.

    Duration alone would misfire on a long prompt that is still computing, and /health can keep answering while a
    request is hung. A member without `cuda_visible_devices` cannot be checked and is never treated as stuck.
    """
    duration = telemetry.longest_running_seconds(name)
    if duration is None or duration < _STUCK_DURATION_THRESHOLD_SECONDS:
        return False

    cuda_visible_devices = router_config.models[name].cuda_visible_devices
    if not cuda_visible_devices:
        return False
    try:
        indices = {int(i.strip()) for i in cuda_visible_devices.split(",")}
    except ValueError:
        return False

    gpus = await gpu_status.read()
    utilization_by_index = {g["index"]: g["utilization_pct"] for g in gpus}
    member_utilizations = [utilization_by_index[i] for i in indices if i in utilization_by_index]
    # A GPU this member is supposedly on but that nvidia-smi didn't
    # report at all is itself suspicious, not reassuring -- don't treat
    # missing data as "must be busy, leave it alone".
    if len(member_utilizations) != len(indices):
        return True
    return all(u <= _IDLE_UTILIZATION_PCT for u in member_utilizations)


def _gpu_indices(cuda_visible_devices: str | None) -> list[int]:
    try:
        return [int(i) for i in (cuda_visible_devices or "").split(",") if i.strip()]
    except ValueError:
        return []


async def pick_member(
    members: list[str],
    telemetry: Telemetry,
    process_manager: ProcessManager,
    router_config: RouterConfig,
    gpu_status: GpuStatusProvider,
    thermal: ThermalTracker | None = None,
    cluster=None,
) -> str:
    if not members:
        raise ValueError("pick_member() called with an empty member list")

    last_used_by_name = {d["model"]: d["last_used"] for d in process_manager.describe_loaded()}

    # Thermal: a member on a hot GPU goes after cooler ones; one on a critical
    # GPU is skipped outright unless every member is critical (see below).
    thermal_of: dict[str, str] = {}
    if thermal is not None:
        temps = {g["index"]: g.get("temperature_c") for g in await gpu_status.read()}
        for m in members:
            cfg = router_config.models[m]
            idx = _gpu_indices(cfg.cuda_visible_devices)
            node = cluster.node_for_host(cfg.host) if cluster is not None and cfg.host not in ("127.0.0.1", "localhost") else None
            if node is not None:     # a model on a cluster node: use that node's own readings
                thermal_of[m] = thermal.worst([thermal.state(f"{node.node_id}:{i}") for i in idx] or [thermal.state(f"{node.node_id}:0")])
            else:
                thermal_of[m] = thermal.worst([thermal.update(f"local:{i}", temps.get(i)) for i in idx])

    def sort_key(name: str) -> tuple[int, int, float]:
        in_flight = telemetry.in_flight_count(name)
        # A member that isn't currently loaded has no last_used entry --
        # treat it as infinitely idle (picked first among equally-busy
        # members) rather than arbitrarily last.
        last_used = last_used_by_name.get(name, float("-inf"))
        return (_RANK[thermal_of.get(name, "ok")], in_flight, last_used)

    candidates = [m for m in members if not await _is_stuck(m, telemetry, router_config, gpu_status)]
    cool = [m for m in (candidates or members) if thermal_of.get(m) != CRITICAL]
    # Never leave a group unroutable just because everything is hot: if every
    # member is critical, fall through and pick the least bad.
    candidates = cool or candidates
    # If EVERY member looks stuck, still route somewhere -- a real (if
    # slow, if failing) attempt beats refusing outright, and a false-
    # positive "everything's stuck" read (e.g. gpu_status itself
    # temporarily failing -- see NvidiaSmiGpuStatusProvider.read's own
    # empty-list-on-failure fallback) must never leave a group
    # unroutable.
    return min(candidates or members, key=sort_key)
