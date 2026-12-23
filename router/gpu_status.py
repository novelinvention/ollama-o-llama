"""Read per-GPU VRAM usage for the /router/status dashboard endpoint, by
shelling out to `nvidia-smi`.

The actual subprocess call is behind a CommandRunner protocol (same
inject-for-testability pattern as process_manager.py's ProcessSpawner)
so this is unit-testable without real GPUs. AsyncioCommandRunner /
NvidiaSmiGpuStatusProvider are the real implementation.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Protocol

logger = logging.getLogger(__name__)

_QUERY_FIELDS = "index,name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw,power.limit"


class CommandRunner(Protocol):
    async def run(self, cmd: list[str]) -> str: ...


class GpuStatusProvider(Protocol):
    async def read(self) -> list[dict]: ...


class AsyncioCommandRunner:
    async def run(self, cmd: list[str]) -> str:
        proc = await asyncio.create_subprocess_exec(
            *cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        stdout, _stderr = await proc.communicate()
        return stdout.decode()


class NvidiaSmiGpuStatusProvider:
    """Real GPU status provider. Not exercised by tests -- see
    tests/test_gpu_status.py, which uses a fake CommandRunner instead so
    this whole module is testable without real GPUs or nvidia-smi."""

    def __init__(self, runner: CommandRunner | None = None) -> None:
        self._runner = runner or AsyncioCommandRunner()

    async def read(self) -> list[dict]:
        try:
            output = await self._runner.run(
                ["nvidia-smi", f"--query-gpu={_QUERY_FIELDS}", "--format=csv,noheader,nounits"]
            )
        except Exception:
            logger.warning("nvidia-smi query failed -- reporting no GPUs", exc_info=True)
            return []
        return _parse_csv(output)


def _num(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:
        return None        # "[N/A]" or "[Not Supported]"


def _parse_csv(output: str) -> list[dict]:
    gpus = []
    for line in output.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) not in (5, 8):   # 5 = older nvidia-smi output without temperature/power
            continue
        index, name, used, total, util = parts[:5]
        try:
            gpus.append({
                "index": int(index),
                "name": name,
                "memory_used_mib": int(used),
                "memory_total_mib": int(total),
                # Compute utilization, not memory: a loaded model can be idle. load_balancer.py uses it to tell a
                # hung member from a busy one.
                "utilization_pct": int(util),
            })
            if len(parts) == 8:
                gpus[-1].update(temperature_c=_num(parts[5]), power_w=_num(parts[6]), power_limit_w=_num(parts[7]))
        except ValueError:
            continue
    return gpus
