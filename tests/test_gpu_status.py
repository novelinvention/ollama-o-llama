from __future__ import annotations

from router.gpu_status import NvidiaSmiGpuStatusProvider


class FakeCommandRunner:
    def __init__(self, output: str = "", raises: Exception | None = None) -> None:
        self.output = output
        self.raises = raises
        self.calls: list[list[str]] = []

    async def run(self, cmd: list[str]) -> str:
        self.calls.append(cmd)
        if self.raises is not None:
            raise self.raises
        return self.output


async def test_read_parses_nvidia_smi_csv_output():
    runner = FakeCommandRunner(
        output=(
            "0, Tesla P100-PCIE-16GB, 512, 16384, 85\n"
            "1, Tesla P100-PCIE-16GB, 256, 16384, 0\n"
            "2, Tesla P4, 0, 8192, 0\n"
        )
    )
    provider = NvidiaSmiGpuStatusProvider(runner=runner)

    gpus = await provider.read()

    assert gpus == [
        {"index": 0, "name": "Tesla P100-PCIE-16GB", "memory_used_mib": 512, "memory_total_mib": 16384, "utilization_pct": 85},
        {"index": 1, "name": "Tesla P100-PCIE-16GB", "memory_used_mib": 256, "memory_total_mib": 16384, "utilization_pct": 0},
        {"index": 2, "name": "Tesla P4", "memory_used_mib": 0, "memory_total_mib": 8192, "utilization_pct": 0},
    ]
    assert runner.calls[0][0] == "nvidia-smi"


async def test_read_skips_malformed_lines():
    runner = FakeCommandRunner(output="0, Tesla P100, 512, 16384, 12\nnot,enough,fields\n\n")
    provider = NvidiaSmiGpuStatusProvider(runner=runner)

    gpus = await provider.read()

    assert len(gpus) == 1
    assert gpus[0]["name"] == "Tesla P100"


async def test_read_returns_empty_list_when_runner_fails():
    runner = FakeCommandRunner(raises=FileNotFoundError("nvidia-smi not found"))
    provider = NvidiaSmiGpuStatusProvider(runner=runner)

    gpus = await provider.read()

    assert gpus == []


async def test_read_returns_empty_list_for_empty_output():
    provider = NvidiaSmiGpuStatusProvider(runner=FakeCommandRunner(output=""))

    assert await provider.read() == []


async def test_read_parses_temperature_and_power_when_present():
    runner = FakeCommandRunner(output="0, Tesla P100, 512, 16384, 85, 71, 142.5, 150.0\n1, Tesla P4, 0, 8192, 0, [N/A], [N/A], 75.0\n")
    gpus = await NvidiaSmiGpuStatusProvider(runner=runner).read()
    assert gpus[0]["temperature_c"] == 71.0 and gpus[0]["power_w"] == 142.5 and gpus[0]["power_limit_w"] == 150.0
    assert gpus[1]["temperature_c"] is None and gpus[1]["power_limit_w"] == 75.0
