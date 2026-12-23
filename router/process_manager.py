"""Own the llama-server subprocess lifecycle: spawn on demand, health-check
before handing a model back to a caller, evict idle models to free VRAM.

llama-server loads exactly one model per process (unlike Ollama's
multi-model daemon) -- this module is what makes "ask for model X" work
the way an Ollama client expects, by spawning/reusing/killing
llama-server processes underneath that request.

Spawning and health-checking are injected (ProcessSpawner / HealthChecker
protocols) rather than hardcoded to asyncio.subprocess + httpx, so this
whole module is unit-testable with fakes -- see the README
constraint that llama.cpp isn't installed on the development machine yet. The real
implementations (AsyncioProcessSpawner, HttpHealthChecker) are what
production wiring (router/app.py, once it exists) uses.
"""
from __future__ import annotations

import asyncio
import logging
import os
import signal
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Protocol

import httpx

from router.models import ModelConfig, RouterConfig

logger = logging.getLogger(__name__)


class ProcessManagerError(RuntimeError):
    """A model failed to spawn or never became healthy."""


# ----------------------------------------------------------------------
# Spawning / health-checking -- protocols + real implementations
# ----------------------------------------------------------------------

class SpawnedProcess(Protocol):
    """The subset of asyncio.subprocess.Process this module relies on --
    named explicitly so fakes in tests don't need to be real Processes."""

    @property
    def returncode(self) -> int | None: ...

    def terminate(self) -> None: ...

    def kill(self) -> None: ...

    async def wait(self) -> int: ...


class ProcessSpawner(Protocol):
    async def spawn(self, cmd: list[str], env: dict[str, str]) -> SpawnedProcess: ...


class HealthChecker(Protocol):
    async def is_healthy(self, base_url: str) -> bool: ...


async def _drain_stdout(process: asyncio.subprocess.Process, label: str) -> None:
    """Continuously reads and logs a spawned llama-server's output until the pipe closes. It must exist: an unread pipe
    fills up, and llama-server then blocks on its next log line and stops answering.

    Runs as a background task for the life of the process and never raises.
    """
    try:
        assert process.stdout is not None  # always PIPE per spawn() below
        while True:
            try:
                line = await process.stdout.readline()
            except ValueError:
                # A line longer than the reader's 64KB limit (a failed request's whole body). That chunk is already
                # discarded; keep draining, or the pipe fills and llama-server blocks.
                logger.warning(
                    "llama-server[%s]: dropped an over-long log line (longer than the 64KB read limit)", label
                )
                continue
            if not line:
                break  # EOF -- the process exited, pipe closed
            logger.info("llama-server[%s]: %s", label, line.decode(errors="replace").rstrip())
    except Exception:
        logger.warning("log drain for llama-server[%s] stopped unexpectedly", label, exc_info=True)


def _label_from_cmd(cmd: list[str]) -> str:
    """A short, useful tag for _drain_stdout's log lines -- the port
    (`--port N`, always present per ModelConfig.command_line) if findable,
    else the raw command as a fallback that's still better than nothing."""
    if "--port" in cmd:
        idx = cmd.index("--port")
        if idx + 1 < len(cmd):
            return f"port {cmd[idx + 1]}"
    return " ".join(cmd)


class _GroupProcess:
    """A spawned model server plus everything it started. The child gets its own session (so its process group is its
    own), and terminate()/kill() signal the whole group: a launcher script (the ink2 engine's run.sh) starts a server and
    an engine of its own, and signalling only the launcher left them running after an unload -- an orphan still listening
    on the model's port, with no engine behind it."""

    def __init__(self, process: asyncio.subprocess.Process) -> None:
        self._process = process
        self.pid = process.pid

    def __getattr__(self, name: str):
        return getattr(self._process, name)

    @property
    def returncode(self) -> int | None:
        return self._process.returncode

    def _signal_group(self, sig: int) -> None:
        try:
            os.killpg(self.pid, sig)
        except (ProcessLookupError, PermissionError):
            pass

    def terminate(self) -> None:
        self._signal_group(signal.SIGTERM)

    def kill(self) -> None:
        self._signal_group(signal.SIGKILL)

    async def wait(self) -> int:
        code = await self._process.wait()
        # the launcher is gone; whatever of its group is left goes with it
        self._signal_group(signal.SIGKILL)
        return code


class AsyncioProcessSpawner:
    """Real spawner: asyncio.create_subprocess_exec. Not exercised by
    tests until llama.cpp is installed (see the README."""

    async def spawn(self, cmd: list[str], env: dict[str, str]) -> SpawnedProcess:
        logger.info("spawning: %s", " ".join(cmd))
        process = await asyncio.create_subprocess_exec(
            *cmd,
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            start_new_session=True,
        )
        # Background for the process's whole lifetime -- see _drain_stdout's
        # own docstring for why this must exist at all, not just what it
        # does. Self-terminating (the loop ends at EOF, i.e. process exit),
        # so nothing needs to cancel it on eviction/shutdown.
        asyncio.create_task(_drain_stdout(process, _label_from_cmd(cmd)))
        return _GroupProcess(process)


class HttpHealthChecker:
    """Real health checker: GET <base_url>/health, llama-server's own
    readiness endpoint. Not exercised by tests until llama.cpp is
    installed."""

    async def is_healthy(self, base_url: str) -> bool:
        try:
            async with httpx.AsyncClient(timeout=2.0) as client:
                resp = await client.get(f"{base_url}/health")
                return resp.status_code == 200
        except httpx.HTTPError:
            return False


# ----------------------------------------------------------------------
# The manager itself
# ----------------------------------------------------------------------

@dataclass
class ServerHandle:
    model_name: str
    config: ModelConfig
    process: SpawnedProcess
    last_used: float
    started_at: float = field(default_factory=time.monotonic)
    # False from the moment the process is spawned until its FIRST
    # passing /health check -- distinct from is_alive() (just "the OS
    # process hasn't exited"). Without this, describe_loaded()/
    # /router/models had no way to tell a caller "still loading weights,
    # not ready yet" from "up and serving requests": a handle is added
    # to ProcessManager._handles (so is_alive() is already True)
    # BEFORE _wait_until_healthy even starts polling. The dashboard uses
    # this to show a real loading indicator instead of a premature
    # "loaded" chip during the seconds-to-tens-of-seconds a big model
    # (or one competing for GPU/disk with something else) takes to
    # actually become able to serve a request.
    healthy: bool = False

    @property
    def base_url(self) -> str:
        return self.config.base_url

    def is_alive(self) -> bool:
        return self.process.returncode is None


class ProcessManager:
    def __init__(
        self,
        config: RouterConfig,
        spawner: ProcessSpawner | None = None,
        health_checker: HealthChecker | None = None,
        clock=time.monotonic,
        health_timeout: float = 45.0,
        # A configuration switch gets a longer timeout than a normal load: it competes for disk and GPU with what it
        # just unloaded, and a cold load of a large file from a slow disk can take minutes.
        activation_health_timeout: float = 240.0,
        health_poll_interval: float = 0.25,
        eviction_check_interval: float = 30.0,
        process_kill_timeout: float = 5.0,
    ) -> None:
        self._config = config
        self._spawner = spawner or AsyncioProcessSpawner()
        self._health_checker = health_checker or HttpHealthChecker()
        self._clock = clock
        self._health_timeout = health_timeout
        self._activation_health_timeout = activation_health_timeout
        self._health_poll_interval = health_poll_interval
        self._eviction_check_interval = eviction_check_interval
        self._process_kill_timeout = process_kill_timeout

        self._handles: dict[str, ServerHandle] = {}
        # Per-model lock so two concurrent requests for the same
        # not-yet-loaded model don't race to spawn it twice.
        self._locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)
        self._eviction_task: asyncio.Task | None = None

        # Runtime, mutable pin state -- deliberately NOT the same thing as
        # ModelConfig.always_on/preload, which are the static config
        # defaults. Seeded from those defaults here, but pin()/unpin()
        # (called from router/app.py's /router/models/* endpoints) can
        # change this live, with no config edit or restart, which is the
        # whole point: a model kept on slow storage should stay resident
        # by default, but a caller can still override that at runtime.
        self._pinned: set[str] = {
            name for name, cfg in config.models.items() if cfg.always_on or cfg.preload
        }
        # Which configuration (router/models.py's RouterConfig.
        # configurations) this machine currently believes it's running, for
        # /router/configurations to report -- None if the feature isn't
        # in use (no `configurations:` in router.yaml) or no
        # activate_configuration() call has happened yet this process.
        # Not itself authoritative over what's actually loaded -- the
        # pinned/loaded state from activate_configuration() is; this is
        # just a label for it.
        self._active_configuration: str | None = None
        # Serializes activate_configuration() calls (a second switch
        # arriving mid-switch waits for the first to finish rather than
        # interleaving their unload/load steps against each other) and
        # backs /router/configurations' live progress reporting -- see
        # activation_status()/activate_configuration().
        self._activation_lock = asyncio.Lock()
        self._activation_status: dict | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @staticmethod
    def _gpu_set(cfg) -> set[str] | None:
        """The GPUs a model uses: None = every GPU (cuda_visible_devices not set), an empty set = CPU only."""
        if cfg.cuda_visible_devices is None:
            return None
        return {d.strip() for d in str(cfg.cuda_visible_devices).split(",") if d.strip()}

    def _spans_gpus(self, cfg) -> bool:
        gpus = self._gpu_set(cfg)
        return gpus is None or len(gpus) > 1

    def _gpu_conflict(self, model_name: str) -> str | None:
        """A reason this model must not start now, or None. A model outside the active configuration that shares a GPU
        with a loaded model, where either one spans several GPUs, will not fit: it died with a CUDA out-of-memory while
        loading (qwen38 held both cards when a client asked for bigmodel). Small models on separate cards are left alone."""
        active = self._active_configuration
        if active is None or model_name in self._config.configuration_models(active):
            return None
        cfg = self._config.model(model_name)
        mine = self._gpu_set(cfg)
        for other_name, handle in self._handles.items():
            if other_name == model_name or not handle.is_alive():
                continue
            theirs = self._gpu_set(handle.config)
            overlap = mine is None or theirs is None or bool(mine & theirs)
            if overlap and (self._spans_gpus(cfg) or self._spans_gpus(handle.config)):
                return (f"model {model_name!r} is not in the active configuration {active!r} and needs GPUs that "
                        f"{other_name!r} is using; activate the configuration that contains {model_name!r} first")
        return None

    async def ensure_loaded(self, model_name: str, *, health_timeout: float | None = None,
                            check_conflicts: bool = True) -> ServerHandle:
        """Return a healthy ServerHandle for `model_name`, spawning it if
        it isn't already running. Safe to call concurrently for the same
        model -- only one spawn happens. `health_timeout` overrides this
        manager's default just for this call -- activate_configuration()
        uses its own, more generous timeout (see __init__'s
        activation_health_timeout)."""
        cfg = self._config.model(model_name)  # raises KeyError with a clear message if unknown

        async with self._locks[model_name]:
            existing = self._handles.get(model_name)
            if existing is not None and existing.is_alive():
                existing.last_used = self._clock()
                return existing

            if existing is not None and not existing.is_alive():
                logger.warning("model %r process died (returncode=%s); respawning", model_name, existing.process.returncode)
                del self._handles[model_name]

            if check_conflicts:
                conflict = self._gpu_conflict(model_name)
                if conflict:
                    raise ProcessManagerError(conflict)

            process = await self._spawner.spawn(cfg.command_line(self._config.llama_server_bin), cfg.env(os.environ.copy()))
            handle = ServerHandle(model_name=model_name, config=cfg, process=process, last_used=self._clock())
            self._handles[model_name] = handle

            try:
                await self._wait_until_healthy(handle, timeout=health_timeout if health_timeout is not None else self._health_timeout)
            except ProcessManagerError:
                del self._handles[model_name]
                await self._kill(handle)
                raise

            handle.healthy = True
            return handle

    def get_loaded(self, model_name: str) -> ServerHandle | None:
        """Non-spawning lookup -- for status endpoints that just want to
        know what's currently running."""
        handle = self._handles.get(model_name)
        return handle if handle is not None and handle.is_alive() else None

    def loaded_models(self) -> list[str]:
        return [name for name, h in self._handles.items() if h.is_alive()]

    # ------------------------------------------------------------------
    # Pinning -- runtime override of "should this model stay loaded"
    # ------------------------------------------------------------------

    def pin(self, model_name: str) -> None:
        """Protect `model_name` from idle eviction from now on. Does not
        load it -- callers that want "pin and load right now" (e.g. the
        /router/models/{name}/pin endpoint) call ensure_loaded()
        afterward. Raises KeyError (same message as ensure_loaded) if
        `model_name` isn't declared in router.yaml at all."""
        self._config.model(model_name)  # validates; raises KeyError if unknown
        self._pinned.add(model_name)

    def unpin(self, model_name: str) -> None:
        """Stop protecting `model_name` from idle eviction. Does not kill
        it immediately if it's currently loaded -- it simply becomes
        eligible for the next evict_idle() pass once it goes idle, same
        as any other non-pinned model. Use unload() for an immediate
        kill regardless of idle time. No-op, not an error, if the model
        wasn't pinned (or doesn't exist) -- unpinning is idempotent."""
        self._pinned.discard(model_name)

    def is_pinned(self, model_name: str) -> bool:
        return model_name in self._pinned

    def pinned_models(self) -> list[str]:
        return sorted(self._pinned)

    async def preload_pinned(self) -> list[str]:
        """Eagerly load every model configured with preload=True. Meant
        to be called once, from the app's startup lifespan (router/app.py)
        -- so the first real request never pays a cold-load cost for
        whichever model this machine is meant to keep hot. Sequential, not
        concurrent: loading multiple large models' worth of weights onto
        shared GPUs at the same time competes for the same PCIe/disk
        bandwidth for no benefit, and sequential keeps failure attribution
        unambiguous (which model failed to load, not "one of these two").
        Returns the names actually preloaded."""
        preloaded: list[str] = []
        for name, cfg in self._config.models.items():
            if cfg.preload:
                await self.ensure_loaded(name, check_conflicts=False)
                preloaded.append(name)
        return preloaded

    def active_configuration(self) -> str | None:
        return self._active_configuration

    def activation_status(self) -> dict | None:
        """Live progress of the most recent activate_configuration() call
        -- None if none has run yet this process. Stays at its final
        "done"/"error" state until the NEXT activate_configuration()
        call overwrites it, so a poller (the dashboard) that missed the
        transition can still see the outcome. Returns a fresh dict copy
        each call -- activate_configuration mutates its own dict in
        place as it progresses, and a caller must not see those
        in-progress mutations reflected in a reference it's holding.

        While a model is actively loading, also computes
        "current_elapsed_seconds" (time since THIS model's load started,
        computed fresh on every call rather than stored, so it's always
        current as of the moment a caller asks) alongside the static
        "activation_timeout_seconds" ceiling and "current_gguf_size_bytes"
        -- llama-server's own /health gives no real load percentage (its
        503-while-loading body is a static message, confirmed by reading
        tools/server/server-http.cpp -- no byte-level progress reaches
        this router at all), so elapsed-time-against-the-timeout-budget
        is the most honest progress signal actually available. The
        dashboard uses these three together to show e.g. "42s elapsed
        (18.6GB model, up to 240s)" instead of a bare, unmoving
        "loading..." for however long a big cold-disk load takes."""
        if self._activation_status is None:
            return None
        status = dict(self._activation_status)
        if status["status"] == "activating" and status.get("current_started_at") is not None:
            status["current_elapsed_seconds"] = self._clock() - status["current_started_at"]
        else:
            status["current_elapsed_seconds"] = None
        status.pop("current_started_at", None)  # internal bookkeeping only, not a stable timestamp callers should read
        return status

    async def activate_configuration(self, name: str) -> dict:
        """Switch the whole active set to configuration `name`: unload every LOADED model that is not in it (not just
        pinned ones, since a model can be loaded by a plain request without being pinned), then pin and load each model
        in it, in router.yaml order. Raises KeyError if `name` is not declared.

        One switch at a time (_activation_lock). Progress is recorded in activation_status(). Uses
        activation_health_timeout, which is longer than a normal load's. Loads are sequential, so a failure names one
        model. Returns the models now active."""
        target_models = self._config.configuration_models(name)  # raises KeyError if unknown, before touching anything
        target_set = set(target_models)

        async with self._activation_lock:
            self._activation_status = {
                "configuration": name,
                "status": "activating",
                "target_models": target_models,
                "unloaded": [],
                "loaded": [],
                "current": None,
                "current_started_at": None,
                "current_gguf_size_bytes": None,
                "activation_timeout_seconds": self._activation_health_timeout,
                "error": None,
            }
            try:
                for model_name in self.loaded_models():
                    if model_name not in target_set:
                        self._activation_status["current"] = f"unloading {model_name}"
                        self.unpin(model_name)
                        await self.unload(model_name)
                        self._activation_status["unloaded"].append(model_name)

                for model_name in target_models:
                    self._activation_status["current"] = model_name
                    # Only meaningful (and only set) for a model actually
                    # about to spawn -- an already-loaded model (e.g.
                    # narrator, common to both "default" and "coding")
                    # returns from ensure_loaded almost instantly, and a
                    # stale elapsed-time readout for it would misreport
                    # "loading" against a model that was never touched
                    # this call.
                    already_loaded = self.get_loaded(model_name) is not None
                    if not already_loaded:
                        self._activation_status["current_started_at"] = self._clock()
                        try:
                            self._activation_status["current_gguf_size_bytes"] = os.path.getsize(self._config.model(model_name).gguf)
                        except OSError:
                            self._activation_status["current_gguf_size_bytes"] = None
                    else:
                        self._activation_status["current_started_at"] = None
                        self._activation_status["current_gguf_size_bytes"] = None
                    self.pin(model_name)
                    await self.ensure_loaded(model_name, health_timeout=self._activation_health_timeout, check_conflicts=False)
                    self._activation_status["loaded"].append(model_name)

                self._activation_status["current"] = None
                self._activation_status["status"] = "done"
                self._active_configuration = name
                self._config.apply_configuration_aliases(name)
                return {"configuration": name, "models": list(self._activation_status["loaded"])}
            except Exception as exc:
                self._activation_status["status"] = "error"
                self._activation_status["error"] = str(exc)
                raise

    async def unload(self, model_name: str) -> bool:
        """Kill `model_name` right now if it's loaded, regardless of pin
        state -- an explicit, immediate override distinct from unpin()
        (which only stops protecting a model from the *next* idle-eviction
        pass). Does not change pin state: an unloaded-but-still-pinned
        model will simply be reloaded on its next request, or by the next
        preload_pinned() call after a restart. Returns whether anything
        was actually running to kill."""
        async with self._locks[model_name]:
            handle = self._handles.get(model_name)
            if handle is None:
                return False
            del self._handles[model_name]
            await self._kill(handle)
            return True

    def describe_loaded(self) -> list[dict]:
        """Loaded-model detail for the /router/status dashboard endpoint
        (router/app.py) -- base URL, how long each has been running, how
        long it's been idle, and its own eviction timeout so a viewer can
        see how close it is to being freed."""
        now = self._clock()
        out = []
        for name, handle in self._handles.items():
            if not handle.is_alive():
                continue
            out.append({
                "model": name,
                "base_url": handle.base_url,
                "started_at": handle.started_at,
                "last_used": handle.last_used,
                "idle_for_seconds": now - handle.last_used,
                "idle_timeout_seconds": handle.config.idle_timeout_seconds,
                "always_on": handle.config.always_on,
                # Live state -- may differ from always_on/preload's static
                # config defaults if a caller has since pinned/unpinned
                # this model at runtime via /router/models/*.
                "pinned": name in self._pinned,
                # False while still loading weights / not yet passing its
                # first /health check -- see ServerHandle.healthy's own
                # docstring. The dashboard shows a distinct "loading"
                # state for loaded-but-not-yet-healthy, instead of
                # treating "process exists" as "ready to serve".
                "healthy": handle.healthy,
            })
        return out

    async def evict_idle(self) -> list[str]:
        """Kill any non-pinned model whose idle_timeout_seconds has
        elapsed since its last use. "Pinned" is the live, mutable state
        from pin()/unpin() (seeded at construction from always_on/preload
        config defaults, but overridable at runtime) -- NOT
        handle.config.always_on directly, so a runtime unpin() actually
        takes effect here instead of being silently ignored. Returns the
        names evicted. Public (not just the background loop) so tests and
        a manual admin endpoint can both drive it deterministically."""
        now = self._clock()
        evicted: list[str] = []
        for name in list(self._handles):
            handle = self._handles[name]
            if name in self._pinned:
                continue
            if now - handle.last_used >= handle.config.idle_timeout_seconds:
                logger.info("evicting idle model %r (idle for %.0fs)", name, now - handle.last_used)
                async with self._locks[name]:
                    current = self._handles.get(name)
                    if current is not None and current is handle:
                        del self._handles[name]
                        await self._kill(handle)
                        evicted.append(name)
        return evicted

    def start_eviction_loop(self) -> None:
        if self._eviction_task is not None:
            return
        self._eviction_task = asyncio.create_task(self._eviction_loop())

    async def shutdown(self) -> None:
        """Kill every running llama-server subprocess. Call on router
        shutdown (SIGTERM) -- never touches anything outside processes
        this manager itself spawned, i.e. never the host's Ollama."""
        if self._eviction_task is not None:
            self._eviction_task.cancel()
            try:
                await self._eviction_task
            except asyncio.CancelledError:
                pass
            self._eviction_task = None

        for name in list(self._handles):
            handle = self._handles.pop(name)
            await self._kill(handle)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    async def _wait_until_healthy(self, handle: ServerHandle, timeout: float) -> None:
        deadline = self._clock() + timeout
        while self._clock() < deadline:
            if not handle.is_alive():
                raise ProcessManagerError(
                    f"model {handle.model_name!r} process exited during startup (returncode={handle.process.returncode}); run: python -m router.check router.yaml"
                )
            if await self._health_checker.is_healthy(handle.base_url):
                return
            await asyncio.sleep(self._health_poll_interval)
        raise ProcessManagerError(f"model {handle.model_name!r} did not become healthy within {timeout}s")

    async def _kill(self, handle: ServerHandle) -> None:
        if not handle.is_alive():
            return
        handle.process.terminate()
        try:
            await asyncio.wait_for(handle.process.wait(), timeout=self._process_kill_timeout)
        except asyncio.TimeoutError:
            logger.warning("model %r did not exit after terminate(); killing", handle.model_name)
            handle.process.kill()
            await handle.process.wait()

    async def _eviction_loop(self) -> None:
        try:
            while True:
                await asyncio.sleep(self._eviction_check_interval)
                await self.evict_idle()
        except asyncio.CancelledError:
            raise
