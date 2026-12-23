"""Run models on cluster nodes.

A model whose `host:` in router.yaml is a cluster node's address is started on
that node (by its agent) instead of locally. Everything else in the router --
process manager, load balancer, request translation -- is unchanged: it only
sees a "process" and an http://host:port to talk to.

    models:
      qwen-v100:
        host: 192.0.2.186            # the node's address
        port: 18101
        gguf: /srv/models/...     # the path ON THE NODE
        cuda_visible_devices: "0"      # the node's GPU numbering
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
import socket
import subprocess
from urllib.parse import urlparse

import httpx

from router.cluster.registry import Node
from router.process_manager import ProcessManagerError, ProcessSpawner, SpawnedProcess

logger = logging.getLogger(__name__)

_LOCAL = {"127.0.0.1", "localhost", "::1", "0.0.0.0", ""}
_ENV_FORWARDED = ("CUDA_VISIBLE_DEVICES", "GGML_CUDA_P2P", "GGML_CUDA_FORCE_MMQ", "GGML_CUDA_GRAPHS_PRE_VOLTA",
                  "LLAMA_SPEC_SAMPLE_TEMP", "LLAMA_SPEC_DRAFT_TOPK")


def local_addresses() -> set[str]:
    addrs = set(_LOCAL)
    try:
        addrs |= set(socket.gethostbyname_ex(socket.gethostname())[2])
    except OSError:
        pass
    # Ubuntu maps the hostname to 127.0.1.1, so the LAN address (what a node's agent_url says when it is this
    # very machine) has to come from the interfaces themselves.
    try:
        out = subprocess.run(["ip", "-o", "addr", "show"], capture_output=True, text=True, timeout=3).stdout
        for line in out.splitlines():
            parts = line.split()
            if len(parts) > 3 and parts[2] in ("inet", "inet6"):
                addrs.add(parts[3].split("/")[0])
    except (OSError, subprocess.SubprocessError):
        pass
    return addrs


def refresh_local_addresses(known: set[str], state: dict, every: float = 10.0) -> set[str]:
    """Add this machine's addresses that appeared since `known` was taken. At boot the router can start before the LAN
    address is assigned, and a set taken once then lacks it for good: the machine's own agent looked like a remote node
    and the pool made members pointing back at itself."""
    now = time.monotonic()
    if now - state.get("at", -1e9) >= every:
        state["at"] = now
        known |= local_addresses() - _LOCAL
    return known


class RemoteProcess:
    """Looks like an asyncio subprocess to the process manager: `returncode`
    is None while the node's llama-server runs, and a number once it has
    exited or its node has been unreachable for ~15 s (so the manager respawns
    it rather than trusting a model it can no longer reach)."""

    def __init__(self, agents, node: Node, sid: str, poll_s: float = 3.0, max_misses: int = 5) -> None:
        self._agents, self._node, self._sid = agents, node, sid
        self._poll_s, self._max_misses = poll_s, max_misses
        self.returncode: int | None = None
        self._exited = asyncio.Event()
        self._task = asyncio.create_task(self._watch())

    async def _watch(self) -> None:
        misses = 0
        while self.returncode is None:
            await asyncio.sleep(self._poll_s)
            try:
                st = await self._agents.llama_status(self._node, self._sid)
                misses = 0
                if not st["running"]:
                    self._finish(st.get("returncode") if st.get("returncode") is not None else -1)
            except Exception:  # noqa: BLE001
                misses += 1
                if misses >= self._max_misses:
                    logger.warning("lost contact with llama-server %s on %s", self._sid, self._node.node_id)
                    self._finish(-1)

    def _finish(self, rc: int) -> None:
        self.returncode = rc
        self._exited.set()

    def terminate(self) -> None:
        asyncio.get_running_loop().create_task(self._stop())

    kill = terminate

    async def _stop(self) -> None:
        try:
            await self._agents.llama_stop(self._node, self._sid)
        except Exception:  # noqa: BLE001
            logger.warning("could not stop llama-server %s on %s", self._sid, self._node.node_id, exc_info=True)
        self._finish(0)

    async def wait(self) -> int:
        await self._exited.wait()
        return self.returncode or 0


# About 50 tokens once the chat template is applied. The KMIC fork's server crashed on a first prompt of
# roughly 10 tokens, but not on ones of 35+, so this stays comfortably above that.
WARMUP_PROMPT = ("You are a careful assistant that is being started up. Please read this short note, which only "
                 "exists to exercise the model once before real work begins, and then reply with the single word: ready.")


SYSTEM_PROMPT = ("You are the assistant running on one GPU node of a cluster. Use the tools to look at this machine, then "
                 "reply with a short plain-text report: hostname, OS, GPUs (name, memory, temperature), free disk space, and "
                 "which model servers are running. Do not guess; use the tools.")
TOOLS = [
    {"type": "function", "function": {
        "name": "get_system_snapshot",
        "description": "Facts about this machine: OS, kernel, CPUs, memory, GPUs and driver, disk space, open ports, "
                       "running llama-server / ollama processes, containers.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "run_diagnostic",
        "description": 'Run ONE read-only inspection program, e.g. ["nvidia-smi", "-L"], ["df", "-h"], ["ps", "aux"]. Changes nothing.',
        "parameters": {"type": "object", "properties": {"cmd": {"type": "array", "items": {"type": "string"}}}, "required": ["cmd"]}}},
]
_SNAPSHOT_KEYS = ("hostname", "os", "kernel", "cpus", "memory", "uptime", "nvidia", "disk", "llama_server_processes",
                  "ollama_processes", "listening", "docker")


async def _run_tool(agents, node: Node, name: str, args: dict) -> str:
    """Execute one tool call for the model. Only the agent's read-only diagnostics are reachable."""
    try:
        if name == "get_system_snapshot":
            status, body = await agents.request(node, "GET", "/agent/diag", None, 60)
            if status == 200:
                body = {k: body.get(k) for k in _SNAPSHOT_KEYS}
                body["listening"] = (body.get("listening") or [])[:12]
        elif name == "run_diagnostic":
            status, body = await agents.request(node, "POST", "/agent/diag/run", {"cmd": args.get("cmd")}, 30)
            if status == 200:
                body = {"stdout": (body.get("stdout") or "")[:2500], "stderr": (body.get("stderr") or "")[:300], "returncode": body.get("returncode")}
        else:
            return f"unknown tool {name!r}"
        return json.dumps(body if status == 200 else {"error": body.get("detail", body)})[:3500]
    except Exception as e:  # noqa: BLE001
        return json.dumps({"error": f"{type(e).__name__}: {e}"})


async def run_tool_warmup(base_url: str, node: Node, agents, record, transport=None, max_rounds: int = 4) -> None:
    """Warm a model up by having it describe its own node through tools, and hand the
    report to `record(text)`. Raises on connection failures (a crashed server); an HTTP
    error from the server (e.g. no tool support) is raised as HTTPStatusError for the
    caller to fall back from."""
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "Please report on this node."}]
    async with httpx.AsyncClient(timeout=180, transport=transport) as c:
        for _ in range(max_rounds):
            r = await c.post(f"{base_url}/v1/chat/completions",
                             json={"messages": msgs, "tools": TOOLS, "max_tokens": 500, "temperature": 0})
            r.raise_for_status()
            msg = r.json()["choices"][0]["message"]
            calls = msg.get("tool_calls")
            if not calls:
                record((msg.get("content") or "").strip())
                return
            msgs.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls})
            for tc in calls[:4]:
                fn = tc.get("function", {})
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except ValueError:
                    args = {}
                msgs.append({"role": "tool", "tool_call_id": tc.get("id", ""), "content": await _run_tool(agents, node, fn.get("name", ""), args)})
    record("(the model did not finish its report)")


class WarmupState:
    """Which remote model servers have been warmed up since they last started.

    Shared by RoutingSpawner (which resets an entry whenever it starts a model) and
    WarmupHealthChecker (which holds a model back as "not ready" until it has answered
    one decent-length request)."""

    def __init__(self, post=None, agents=None, record=None, mode: str = "report") -> None:
        self.mode = mode                              # "off" | "plain" | "report" (see ClusterConfig.warmup)
        self._state: dict[str, str] = {}              # base_url -> "pending" | "warming" | "warm" | "skip"
        self._tasks: dict[str, asyncio.Task] = {}
        self._nodes: dict[str, Node] = {}
        self._agents, self._record = agents, record   # set: warm-up is a tool-calling report (see run_tool_warmup)
        self._post = post or self._default_post

    @staticmethod
    async def _plain_post(base_url: str) -> None:
        async with httpx.AsyncClient(timeout=120) as c:
            r = await c.post(f"{base_url}/v1/chat/completions", json={
                "messages": [{"role": "user", "content": WARMUP_PROMPT}], "max_tokens": 8, "temperature": 0})
            r.raise_for_status()

    async def _default_post(self, base_url: str) -> None:
        node = self._nodes.get(base_url)
        if self.mode == "plain" or node is None or self._agents is None or self._record is None:
            return await self._plain_post(base_url)
        try:
            await run_tool_warmup(base_url, node, self._agents, lambda text: self._record(node.node_id, text, base_url))
        except httpx.HTTPStatusError as e:             # this model/server can't do tool calls: warm it up plainly
            logger.info("tool warm-up of %s not possible (%s); using a plain one", base_url, e.response.status_code)
            await self._plain_post(base_url)

    def reset(self, base_url: str, skip: bool = False, node: Node | None = None) -> None:
        task = self._tasks.pop(base_url, None)
        if task:
            task.cancel()
        self._state[base_url] = "skip" if skip else "pending"
        if node is not None:
            self._nodes[base_url] = node

    def tracked(self, base_url: str) -> bool:
        return base_url in self._state

    async def _run(self, base_url: str) -> None:
        try:
            await self._post(base_url)
            self._state[base_url] = "warm"
            logger.info("warmed up %s", base_url)
        except Exception as e:  # noqa: BLE001
            self._state[base_url] = "pending"         # server crashed or refused: stay unready and try again
            logger.warning("warm-up of %s failed: %s", base_url, e)
        finally:
            self._tasks.pop(base_url, None)

    def ready(self, base_url: str) -> bool:
        """Called once the server answers /health. True when warm-up is finished (or not wanted)."""
        if self._state.get(base_url) in ("warm", "skip"):
            return True
        if base_url not in self._tasks:
            self._state[base_url] = "warming"
            self._tasks[base_url] = asyncio.create_task(self._run(base_url))
        return False


class WarmupHealthChecker:
    """Wraps the normal health check: a remote model only counts as healthy after its warm-up
    request has succeeded, so the first real request never meets a cold server. Models this
    spawner did not start remotely (local ones) pass straight through."""

    def __init__(self, inner, warm: WarmupState) -> None:
        self._inner, self._warm = inner, warm

    async def is_healthy(self, base_url: str) -> bool:
        if not self._warm.tracked(base_url):
            return await self._inner.is_healthy(base_url)
        if not await self._inner.is_healthy(base_url):
            return False
        return self._warm.ready(base_url)


class RoutingSpawner:
    """Starts a model where its `--host` says: locally, or through a node's agent."""

    def __init__(self, local: ProcessSpawner, cluster, warm: WarmupState | None = None) -> None:
        self._local, self._cluster = local, cluster
        self._warm = warm
        self._local_addrs = local_addresses()
        self._local_state: dict = {}

    async def spawn(self, cmd: list[str], env: dict[str, str]) -> SpawnedProcess:
        host = cmd[cmd.index("--host") + 1] if "--host" in cmd else ""
        refresh_local_addresses(self._local_addrs, self._local_state)
        if host in self._local_addrs or self._cluster is None:
            return await self._local.spawn(cmd, env)
        node = self._cluster.node_for_host(host)
        if node is None:
            raise ProcessManagerError(f"host {host} is not a registered cluster node (see /cluster/nodes)")
        if self._cluster.registry.state(node) != "online":
            raise ProcessManagerError(f"cluster node {node.node_id} is {self._cluster.registry.state(node)}")
        if self._cluster.load_factor(node.node_id) == 0.0:
            raise ProcessManagerError(f"cluster node {node.node_id} is too hot to take work")
        status, body = await self._cluster.agents.llama_start(
            node, cmd[1:], {k: env[k] for k in _ENV_FORWARDED if k in env})
        if status != 200:
            raise ProcessManagerError(f"{node.node_id} refused to start the model: {body.get('detail', body)}")
        logger.info("started model on %s: %s", node.node_id, " ".join(cmd[1:6]))
        if self._warm is not None and self._warm.mode != "off":
            port = cmd[cmd.index("--port") + 1] if "--port" in cmd else ""
            self._warm.reset(f"http://{host}:{port}", skip="--embedding" in cmd, node=node)   # fresh server: needs warming again
        return RemoteProcess(self._cluster.agents, node, body["id"])


def host_of(agent_url: str) -> str:
    return urlparse(agent_url).hostname or ""
