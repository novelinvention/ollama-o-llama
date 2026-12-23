"""Shared fakes for testing router.process_manager with no llama-server, GPU or llama.cpp installation."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

import pytest

from router.models import ListenConfig, ModelConfig, RouterConfig


@dataclass
class FakeProcess:
    """Stands in for asyncio.subprocess.Process. `alive` starts True;
    tests flip it (or call .kill()/.terminate()) to simulate exit."""
    pid: int
    _alive: bool = True
    terminated: bool = False
    killed: bool = False

    @property
    def returncode(self) -> int | None:
        return None if self._alive else 0

    def terminate(self) -> None:
        self.terminated = True
        self._alive = False

    def kill(self) -> None:
        self.killed = True
        self._alive = False

    async def wait(self) -> int:
        while self._alive:
            await asyncio.sleep(0)
        return 0

    def die(self) -> None:
        """Test helper: simulate the process crashing on its own."""
        self._alive = False


class FakeSpawner:
    """Records every spawn() call; hands back a fresh FakeProcess each
    time. `fail_for` names models whose spawn should raise, simulating a
    bad binary path / missing GGUF."""

    def __init__(self, fail_for: set[str] | None = None) -> None:
        self.calls: list[tuple[list[str], dict[str, str]]] = []
        self._next_pid = 1000
        self._fail_for = fail_for or set()

    async def spawn(self, cmd: list[str], env: dict[str, str]) -> FakeProcess:
        self.calls.append((cmd, env))
        # cmd[2] is the gguf path (-m <path>) -- good enough to identify
        # which model this spawn was for without threading model_name
        # through the spawner interface itself.
        if any(bad in cmd for bad in self._fail_for):
            raise OSError(f"fake spawn failure for command: {cmd}")
        self._next_pid += 1
        return FakeProcess(pid=self._next_pid)


class FakeHealthChecker:
    """Healthy immediately by default. `unhealthy_until_call` lets a test
    simulate a model that takes N polls to come up; `always_unhealthy`
    simulates one that never does."""

    def __init__(self) -> None:
        self.calls = 0
        self.unhealthy_until_call: dict[str, int] = {}
        self.always_unhealthy: set[str] = set()

    async def is_healthy(self, base_url: str) -> bool:
        self.calls += 1
        if base_url in self.always_unhealthy:
            return False
        threshold = self.unhealthy_until_call.get(base_url, 0)
        return self.calls > threshold


class FakeClock:
    """Manually-advanced clock so idle-eviction tests don't need real
    sleeps."""

    def __init__(self, start: float = 0.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def make_router_config(**model_overrides) -> RouterConfig:
    """A RouterConfig with two models (a normal one, an always_on
    embedder) -- covers the eviction-skip case without every test having
    to build its own config from scratch."""
    models = {
        "narrator": ModelConfig(
            name="narrator",
            gguf="/fake/narrator.gguf",
            port=18001,
            idle_timeout_seconds=model_overrides.get("narrator_idle_timeout", 600),
        ),
        "embed": ModelConfig(
            name="embed",
            gguf="/fake/embed.gguf",
            port=18002,
            embedding=True,
            always_on=True,
        ),
    }
    models.update(model_overrides.get("extra_models", {}))
    return RouterConfig(
        listen=ListenConfig(host="0.0.0.0", port=11435),
        models=models,
        llama_server_bin="/fake/llama-server",
        aliases=model_overrides.get("aliases", {}),
        groups=model_overrides.get("groups", {}),
    )


@pytest.fixture
def router_config() -> RouterConfig:
    return make_router_config()


@pytest.fixture
def spawner() -> FakeSpawner:
    return FakeSpawner()


@pytest.fixture
def health_checker() -> FakeHealthChecker:
    return FakeHealthChecker()


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


class FakeChatBackend:
    """Stands in for router.backend.ChatBackend -- records every call and
    returns canned OpenAI-shaped responses a test can override. Used by
    tests/test_app.py to exercise the full HTTP translation layer with no
    llama.cpp installed and no real network call, per the original plan's standing
    constraint."""

    def __init__(self) -> None:
        self.chat_calls: list[tuple[str, dict]] = []
        self.embeddings_calls: list[tuple[str, dict]] = []
        self.chat_response: dict = {"choices": [{"message": {"content": "hello"}}]}
        self.embeddings_response: dict = {"data": [{"embedding": [0.1, 0.2]}]}
        # Set to a BackendError instance to make the corresponding method
        # raise it instead of returning a canned response -- exercises
        # router/app.py's BackendError -> OllamaHTTPError conversion
        # (tests/test_app.py's TestBackendErrorBecomesOllamaHttpError)
        # without needing a real backend to actually reject anything.
        self.chat_error: Exception | None = None
        self.embeddings_error: Exception | None = None
        # Raw SSE lines (as llama-server would actually send them) for
        # stream_chat_completions to yield -- a test sets this per case.
        self.stream_chunks: list[str] = [
            'data: {"choices":[{"delta":{"content":"hi"},"finish_reason":"stop"}]}',
        ]
        # Real await between yielded chunks, for tests that need a window
        # to disconnect mid-stream -- 0 by default (instant, like every
        # other test in this repo), only set >0 where that window matters.
        self.stream_delay: float = 0.0

    async def chat_completions(self, base_url: str, payload: dict) -> dict:
        self.chat_calls.append((base_url, payload))
        if self.chat_error is not None:
            raise self.chat_error
        return self.chat_response

    async def stream_chat_completions(self, base_url: str, payload: dict):
        self.chat_calls.append((base_url, payload))
        if self.chat_error is not None:
            raise self.chat_error
        for line in self.stream_chunks:
            if self.stream_delay:
                await asyncio.sleep(self.stream_delay)
            yield line

    async def embeddings(self, base_url: str, payload: dict) -> dict:
        self.embeddings_calls.append((base_url, payload))
        if self.embeddings_error is not None:
            raise self.embeddings_error
        return self.embeddings_response


@pytest.fixture
def chat_backend() -> FakeChatBackend:
    return FakeChatBackend()


class FakeGpuStatusProvider:
    """Stands in for router.gpu_status.GpuStatusProvider with canned readings, so /router/status needs no GPU."""

    def __init__(self) -> None:
        self.gpus: list[dict] = [
            {"index": 0, "name": "Tesla P100-PCIE-16GB", "memory_used_mib": 512, "memory_total_mib": 16384, "utilization_pct": 0},
            {"index": 1, "name": "Tesla P100-PCIE-16GB", "memory_used_mib": 256, "memory_total_mib": 16384, "utilization_pct": 0},
            {"index": 2, "name": "Tesla P4", "memory_used_mib": 0, "memory_total_mib": 8192, "utilization_pct": 0},
        ]

    async def read(self) -> list[dict]:
        return self.gpus


@pytest.fixture
def gpu_status() -> FakeGpuStatusProvider:
    return FakeGpuStatusProvider()
