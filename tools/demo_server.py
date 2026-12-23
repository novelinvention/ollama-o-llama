"""Dev-only: boots router/app.py's FastAPI app against fakes (no
llama.cpp, no real GPU, no real subprocess) with a few seeded requests,
so the dashboard can be eyeballed in a browser during development.

    python tools/demo_server.py

Not part of the test suite or any production path -- just a manual
smoke-test harness for dashboard/index.html.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import uvicorn

from router.app import create_app
from router.models import ListenConfig, ModelConfig, RouterConfig
from router.process_manager import ProcessManager
from router.telemetry import Telemetry


class DemoProcess:
    returncode = None

    def terminate(self): pass
    def kill(self): pass
    async def wait(self): return 0


class DemoSpawner:
    async def spawn(self, cmd, env):
        return DemoProcess()


class DemoHealthChecker:
    async def is_healthy(self, base_url):
        return True


class DemoChatBackend:
    async def chat_completions(self, base_url, payload):
        return {"choices": [{"message": {"content": "demo response"}}]}

    async def stream_chat_completions(self, base_url, payload):
        import asyncio
        for word in ["The ", "tavern ", "door ", "creaks ", "open."]:
            await asyncio.sleep(0.15)  # real inter-token latency, for a realistic tok/s
            chunk = {"choices": [{"delta": {"content": word}, "finish_reason": None}]}
            yield f"data: {json.dumps(chunk)}"
        yield 'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}'

    async def embeddings(self, base_url, payload):
        return {"data": [{"embedding": [0.1, 0.2, 0.3]}]}


class DemoGpuStatus:
    async def read(self):
        return [
            {"index": 0, "name": "Tesla P100-PCIE-16GB", "memory_used_mib": 9200, "memory_total_mib": 16384},
            {"index": 1, "name": "Tesla P100-PCIE-16GB", "memory_used_mib": 1024, "memory_total_mib": 16384},
            {"index": 2, "name": "Tesla P4", "memory_used_mib": 0, "memory_total_mib": 8192},
        ]


def seed(telemetry: Telemetry) -> None:
    # Real chunks arrive with real gaps between them (generation +
    # network latency) -- record_chunk-ing all of them in the same
    # instant makes tokens_per_second divide by ~0 and produce a
    # nonsense six-digit number, which is a demo-data artifact, not a
    # telemetry bug. Small real sleeps here keep the seeded data honest.
    r1 = telemetry.start_request("chat_stream", "narrator", [{"role": "user", "content": "I open the tavern door."}])
    for word in ["The ", "tavern ", "door ", "creaks ", "open."]:
        time.sleep(0.08)
        telemetry.record_chunk(r1, word)
    telemetry.finish_request(r1, status="done")

    r2 = telemetry.start_request("embeddings", "embed", "index this passage")
    telemetry.finish_request(r2, status="done")

    r3 = telemetry.start_request("chat", "import", [{"role": "user", "content": "extract encounter"}])
    telemetry.finish_request(r3, status="error", error="model 'import' did not become healthy within 30s")

    r4 = telemetry.start_request("chat_stream", "narrator", [{"role": "user", "content": "I draw my sword."}])
    time.sleep(0.08)
    telemetry.record_chunk(r4, "Steel ")
    time.sleep(0.08)
    telemetry.record_chunk(r4, "rings ")
    # left running/in-flight on purpose, to show the dashboard's live
    # "running" state + cursor


def main() -> None:
    models = {
        "narrator": ModelConfig(name="narrator", gguf="/fake/narrator.gguf", port=18001, idle_timeout_seconds=600),
        "import": ModelConfig(name="import", gguf="/fake/import.gguf", port=18003, idle_timeout_seconds=600),
        "embed": ModelConfig(name="embed", gguf="/fake/embed.gguf", port=18002, embedding=True, always_on=True),
    }
    router_config = RouterConfig(listen=ListenConfig(port=11499), models=models, llama_server_bin="/fake/llama-server")
    pm = ProcessManager(config=router_config, spawner=DemoSpawner(), health_checker=DemoHealthChecker(), health_poll_interval=0)
    telemetry = Telemetry(clock=time.time)
    seed(telemetry)

    app = create_app(
        process_manager=pm,
        backend=DemoChatBackend(),
        router_config=router_config,
        telemetry=telemetry,
        gpu_status=DemoGpuStatus(),
    )

    import asyncio

    async def preload():
        await pm.ensure_loaded("narrator")
        await pm.ensure_loaded("embed")

    asyncio.run(preload())

    uvicorn.run(app, host="127.0.0.1", port=11499, log_level="warning")


if __name__ == "__main__":
    main()
