"""Parent side of the cluster: the routes agents check in to, the loop that
probes every node, and the "make sure node X has model Y" transfer broker.

Reads (GET /cluster/*) are open like the other /router/* routes; anything
that changes state needs the shared token.
"""
from __future__ import annotations

import asyncio
import fnmatch
import hashlib
import io
import logging
import tarfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import httpx
import yaml
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import PlainTextResponse, Response

from router.cluster.common import TOKEN_HEADER, tokens_match, validate_model_path
from router.cluster.registry import Node, NodeRegistry
from router.cluster.thermal import LOAD_FACTOR, OK, ThermalTracker

logger = logging.getLogger(__name__)

_REPO = Path(__file__).resolve().parents[2]
# The only files a node needs to run the agent.
_AGENT_FILES = ["router/__init__.py", "router/gpu_status.py", "router/cluster/__init__.py",
                "router/cluster/common.py", "router/cluster/agent.py", "router/cluster/llama_host.py", "router/cluster/diag.py"]
# (published name, source path); the version is a hash over all of these.
_BUNDLE = [(f, f) for f in _AGENT_FILES] + [("requirements.txt", "requirements-agent.txt")]


def agent_version() -> str:
    """Content hash of everything an agent runs. Changes exactly when the code
    or its requirements do, so nodes update when -- and only when -- needed."""
    h = hashlib.sha256()
    for name, src in sorted(_BUNDLE):
        h.update(name.encode() + b"\0" + (_REPO / src).read_bytes() + b"\0")
    return h.hexdigest()[:16]


def build_agent_tarball() -> bytes:
    """The release a node installs: the files above plus a VERSION file. Built
    with fixed timestamps so the same code always yields the same bytes."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        def add(name: str, data: bytes) -> None:
            info = tarfile.TarInfo(name)
            info.size, info.mtime, info.mode = len(data), 0, 0o644
            tar.addfile(info, io.BytesIO(data))
        for name, src in _BUNDLE:
            add(name, (_REPO / src).read_bytes())
        add("VERSION", agent_version().encode())
    return buf.getvalue()


@dataclass(frozen=True)
class ClusterConfig:
    token: str
    probe_interval_s: float = 15.0
    offline_after: int = 3
    stale_after_s: float = 120.0
    # Auto-distribution ("sync"): which models every node should hold. Empty
    # sync_models means nothing is ever copied automatically.
    sync_models: tuple[str, ...] = ()               # glob patterns, in priority order
    sync_nodes: tuple[str, ...] | None = None       # None = every node
    sync_reserve_bytes: int = 50 * 1024**3          # free space that must remain after a copy
    sync_interval_s: float = 60.0
    sync_retry_after_s: float = 600.0               # wait before retrying a failed copy
    # Auto-prune of idle models on nodes. Off unless `prune:` names its nodes.
    prune_enabled: bool = False
    prune_nodes: tuple[str, ...] | None = ()        # None = every node
    prune_idle_s: float = 30 * 86400.0              # unused for this long
    prune_min_other_copies: int = 1                 # online peers that must still hold it
    prune_free_below_bytes: int | None = None       # if set, only prune a node short on space
    prune_keep: tuple[str, ...] = ()                # patterns never pruned (sync models are always kept)
    prune_dry_run: bool = True                      # report only, until you turn this off
    prune_interval_s: float = 3600.0
    # Settings the master pushes to agents on every check-in (applied live, no
    # restart). `agent_policy` is for all nodes; `agent_policy_nodes[name]` overrides.
    agent_policy: dict = field(default_factory=dict)
    agent_policy_nodes: dict = field(default_factory=dict)
    # Turn off to freeze nodes on whatever version they run.
    auto_update: bool = True
    # What happens to a model on a node after it reports healthy, before real requests reach it:
    # "off" (default), "plain" (one ~100-token request), "report" (the model describes its node
    # using read-only tools; the master keeps the text). Off by default: the KMIC fork crashed
    # on these warm-up prompts (see CLUSTER.md, "Known issue").
    warmup: str = "off"


def load_cluster_config(router_yaml: Path, env: dict[str, str]) -> ClusterConfig | None:
    """The `cluster:` section of router.yaml, or None when absent/disabled.
    The token comes from `token_file` (preferred) or $CLUSTER_TOKEN, never
    from the yaml itself, which is committed/copied around."""
    raw = (yaml.safe_load(router_yaml.read_text()) or {}).get("cluster")
    if not raw or not raw.get("enabled", True):
        return None
    if raw.get("token_file"):
        token = Path(raw["token_file"]).expanduser().read_text().strip()
    else:
        token = env.get("CLUSTER_TOKEN", "")
    if not token:
        raise ValueError("cluster is enabled but has no token: set cluster.token_file or $CLUSTER_TOKEN")
    agent = dict(raw.get("agent") or {})
    per_node = agent.pop("nodes", {}) or {}
    auto_update = agent.pop("auto_update", True)
    sync = raw.get("sync") or {}
    nodes = sync.get("nodes")
    prune = raw.get("prune") or {}
    pnodes = prune.get("nodes")
    below = prune.get("only_when_free_below_gb")
    return ClusterConfig(
        token=token,
        agent_policy=agent, agent_policy_nodes=per_node, auto_update=bool(auto_update),
        warmup=str(raw.get("warmup", "off")) if str(raw.get("warmup", "off")) in ("off", "plain", "report") else "off",
        sync_models=tuple(sync.get("models") or ()),
        sync_nodes=None if nodes in (None, "all") else tuple(nodes),
        sync_reserve_bytes=int(float(sync.get("reserve_gb", 50)) * 1024**3),
        sync_interval_s=float(sync.get("interval_s", 60)),
        sync_retry_after_s=float(sync.get("retry_after_s", 600)),
        prune_enabled=bool(prune) and prune.get("enabled", True) and pnodes is not None,
        prune_nodes=None if pnodes == "all" else tuple(pnodes or ()),
        prune_idle_s=float(prune.get("idle_days", 30)) * 86400,
        prune_min_other_copies=int(prune.get("min_other_copies", 1)),
        prune_free_below_bytes=None if below is None else int(float(below) * 1024**3),
        prune_keep=tuple(prune.get("keep") or ()),
        prune_dry_run=bool(prune.get("dry_run", True)),
        prune_interval_s=float(prune.get("interval_s", 3600)),
        probe_interval_s=float(raw.get("probe_interval_s", 15)),
        offline_after=int(raw.get("offline_after", 3)),
        stale_after_s=float(raw.get("stale_after_s", 120)),
    )


class AgentClient(Protocol):
    async def health(self, node: Node) -> bool: ...
    async def fetch(self, node: Node, path: str, size_bytes: int, source_url: str) -> tuple[int, dict]: ...
    async def transfers(self, node: Node) -> list[dict]: ...
    async def delete(self, node: Node, path: str) -> tuple[int, dict]: ...
    async def poke(self, node: Node) -> bool: ...
    async def llama_start(self, node: Node, args: list[str], env: dict[str, str]) -> tuple[int, dict]: ...
    async def llama_status(self, node: Node, sid: str) -> dict: ...
    async def llama_stop(self, node: Node, sid: str) -> dict: ...
    async def build_llama(self, node: Node, archs: list[str] | None) -> tuple[int, dict]: ...
    async def request(self, node: Node, method: str, path: str, json: dict | None = None, timeout: float = 30) -> tuple[int, dict]: ...


class HttpAgentClient:
    def __init__(self, token: str) -> None:
        self._headers = {TOKEN_HEADER: token}

    async def health(self, node: Node) -> bool:
        try:
            async with httpx.AsyncClient(timeout=5) as c:
                r = await c.get(f"{node.agent_url}/agent/health", headers=self._headers)
            return r.status_code == 200 and r.json().get("ok") is True
        except Exception:  # noqa: BLE001 - any failure to answer means "not up"
            return False

    async def fetch(self, node: Node, path: str, size_bytes: int, source_url: str) -> tuple[int, dict]:
        async with httpx.AsyncClient(timeout=30) as c:
            r = await c.post(f"{node.agent_url}/agent/fetch", headers=self._headers,
                             json={"path": path, "size_bytes": size_bytes, "source_url": source_url})
        return r.status_code, r.json()

    async def llama_start(self, node: Node, args: list[str], env: dict[str, str]) -> tuple[int, dict]:
        async with httpx.AsyncClient(timeout=30) as c:
            r = await c.post(f"{node.agent_url}/agent/llama/start", headers=self._headers, json={"args": args, "env": env})
        return r.status_code, r.json()

    async def llama_status(self, node: Node, sid: str) -> dict:
        async with httpx.AsyncClient(timeout=10) as c:
            r = await c.get(f"{node.agent_url}/agent/llama/{sid}", headers=self._headers)
        r.raise_for_status()
        return r.json()

    async def llama_stop(self, node: Node, sid: str) -> dict:
        async with httpx.AsyncClient(timeout=30) as c:
            r = await c.post(f"{node.agent_url}/agent/llama/{sid}/stop", headers=self._headers)
        r.raise_for_status()
        return r.json()

    async def build_llama(self, node: Node, archs: list[str] | None) -> tuple[int, dict]:
        async with httpx.AsyncClient(timeout=30) as c:
            r = await c.post(f"{node.agent_url}/agent/build-llama", headers=self._headers, json={"archs": archs} if archs else {})
        return r.status_code, r.json()

    async def request(self, node: Node, method: str, path: str, json: dict | None = None, timeout: float = 30) -> tuple[int, dict]:
        async with httpx.AsyncClient(timeout=timeout) as c:
            r = await c.request(method, f"{node.agent_url}{path}", headers=self._headers, json=json)
        try:
            return r.status_code, r.json()
        except ValueError:
            return r.status_code, {"detail": r.text[:500]}

    async def poke(self, node: Node) -> bool:
        try:
            async with httpx.AsyncClient(timeout=5) as c:
                return (await c.post(f"{node.agent_url}/agent/poke", headers=self._headers)).status_code == 200
        except Exception:  # noqa: BLE001
            return False

    async def delete(self, node: Node, path: str) -> tuple[int, dict]:
        async with httpx.AsyncClient(timeout=60) as c:
            r = await c.post(f"{node.agent_url}/agent/delete", headers=self._headers, json={"path": path})
        return r.status_code, r.json()

    async def transfers(self, node: Node) -> list[dict]:
        async with httpx.AsyncClient(timeout=10) as c:
            r = await c.get(f"{node.agent_url}/agent/transfers", headers=self._headers)
        r.raise_for_status()
        return r.json()["transfers"]


class ClusterService:
    def __init__(self, config: ClusterConfig, registry: NodeRegistry | None = None, agents: AgentClient | None = None,
                 clock=time.time, thermal: ThermalTracker | None = None) -> None:
        self.config = config
        self.thermal = thermal
        self._clock = clock
        self.registry = registry or NodeRegistry(
            offline_after=config.offline_after, stale_after=config.stale_after_s)
        self.agents = agents or HttpAgentClient(config.token)
        self._task: asyncio.Task | None = None
        self._sync_task: asyncio.Task | None = None
        self._failed_at: dict[tuple[str, str], float] = {}
        self._seen_failed: set[str] = set()
        self.sync_report: dict = {"at": None, "nodes": {}}
        self._prune_task: asyncio.Task | None = None
        self.node_reports: dict[str, dict] = {}       # node_id -> what its model said about the node when it loaded
        self.prune_report: dict = {"at": None, "dry_run": config.prune_dry_run, "nodes": {}}

    # ---- probing -------------------------------------------------------
    async def probe_all(self) -> None:
        nodes = self.registry.all()
        results = await asyncio.gather(*(self.agents.health(n) for n in nodes))
        for node, ok in zip(nodes, results):
            was = self.registry.state(node)
            self.registry.record_probe(node.node_id, ok)
            now = self.registry.state(node)
            if now != was:
                logger.info("cluster node %s: %s -> %s", node.node_id, was, now)

    async def _probe_loop(self) -> None:
        while True:
            try:
                await self.probe_all()
            except Exception:  # noqa: BLE001
                logger.exception("cluster probe pass failed")
            await asyncio.sleep(self.config.probe_interval_s)

    def start(self) -> None:
        self._task = asyncio.create_task(self._probe_loop())
        if self.config.sync_models:
            self._sync_task = asyncio.create_task(self._sync_loop())
        if self.config.prune_enabled:
            self._prune_task = asyncio.create_task(self._prune_loop())

    async def stop(self) -> None:
        for t in (self._task, self._sync_task, self._prune_task):
            if t:
                t.cancel()

    # ---- auto-distribution ---------------------------------------------
    async def _sync_loop(self) -> None:
        while True:
            try:
                await self.sync_once()
            except Exception:  # noqa: BLE001
                logger.exception("cluster sync pass failed")
            await asyncio.sleep(self.config.sync_interval_s)

    # ---- auto-prune ----------------------------------------------------
    async def _prune_loop(self) -> None:
        while True:
            try:
                await self.prune_once()
            except Exception:  # noqa: BLE001
                logger.exception("cluster prune pass failed")
            await asyncio.sleep(self.config.prune_interval_s)

    async def prune_once(self, dry_run: bool | None = None) -> dict:
        """Delete models nobody has used for `idle_days` from nodes in scope, so
        long as (all must hold, re-checked before every single delete):
          * no process on the node has the file open, and no peer is copying it;
          * at least `min_other_copies` OTHER online nodes still hold it, so the
            cluster never loses its last copy;
          * it is not a sync model or a `keep` pattern (sync would only copy it back);
          * if `only_when_free_below_gb` is set, the node is short on space, and
            deletion stops as soon as it has enough, oldest-idle first."""
        cfg = self.config
        dry = cfg.prune_dry_run if dry_run is None else dry_run
        now = self._clock()
        report: dict[str, dict] = {}
        holders: dict[str, set[str]] = {}
        for n in self.registry.online():
            for m in n.models:
                holders.setdefault(m["path"], set()).add(n.node_id)
        protected = cfg.sync_models + cfg.prune_keep
        for node in self.registry.online():
            if not cfg.prune_enabled or (cfg.prune_nodes is not None and node.node_id not in cfg.prune_nodes):
                continue
            need = None
            if cfg.prune_free_below_bytes is not None:
                need = cfg.prune_free_below_bytes - node.disk_free_bytes
                if need <= 0:
                    report[node.node_id] = {"status": "enough free space"}
                    continue
            idle = sorted(
                (m for m in node.models
                 if not m.get("in_use") and m.get("idle_since") is not None
                 and now - m["idle_since"] >= cfg.prune_idle_s
                 and not any(fnmatch.fnmatchcase(m["path"], pat) for pat in protected)),
                key=lambda m: m["idle_since"])
            status: dict = {"idle_models": len(idle), "deleted": [], "would_delete": [], "errors": []}
            freed = 0
            for m in idle:
                if need is not None and freed >= need:
                    break
                if len(holders.get(m["path"], set()) - {node.node_id}) < cfg.prune_min_other_copies:
                    status.setdefault("kept_last_copy", []).append(m["path"])
                    continue
                if dry:
                    status["would_delete"].append(m["path"])
                    freed += m["size_bytes"]
                    continue
                code, body = await self.agents.delete(node, m["path"])
                if code == 200:
                    status["deleted"].append(m["path"])
                    freed += m["size_bytes"]
                    holders[m["path"]].discard(node.node_id)
                    logger.info("cluster prune: deleted idle %s from %s", m["path"], node.node_id)
                else:
                    status["errors"].append(f"{m['path']}: {body.get('detail', code)}")
            status["freed_bytes"] = freed
            report[node.node_id] = status
        self.prune_report = {"at": now, "dry_run": dry, "nodes": report}
        return self.prune_report

    async def sync_once(self) -> dict:
        """One pass: for each online target node, start at most ONE copy of a
        wanted model it lacks, and only if the file fits with the configured
        reserve left over. Never deletes, never copies to a node that already
        has a copy running, and backs off after a failure."""
        cfg = self.config
        if not cfg.sync_models:
            return self.sync_report
        catalog = self.registry.models()
        wanted: list[str] = []
        for pattern in cfg.sync_models:
            wanted += [p for p in sorted(catalog) if fnmatch.fnmatchcase(p, pattern) and p not in wanted]
        now = self._clock()
        report: dict[str, dict] = {}
        for node in self.registry.online():
            if cfg.sync_nodes is not None and node.node_id not in cfg.sync_nodes:
                continue
            try:
                transfers = await self.agents.transfers(node)
            except Exception:  # noqa: BLE001
                report[node.node_id] = {"status": "unreachable"}
                continue
            for t in transfers:
                if t["state"] == "failed" and t["id"] not in self._seen_failed:
                    self._seen_failed.add(t["id"])
                    self._failed_at[(node.node_id, t["path"])] = now
            if any(t["state"] in ("queued", "downloading", "verifying") for t in transfers):
                report[node.node_id] = {"status": "copying"}
                continue
            have = {m["path"] for m in node.models}
            missing = [p for p in wanted if p not in have]
            status: dict = {"status": "up to date" if not missing else "pending", "missing": missing}
            budget = node.disk_free_bytes - cfg.sync_reserve_bytes
            for path in missing:
                if now - self._failed_at.get((node.node_id, path), -1e18) < cfg.sync_retry_after_s:
                    status.setdefault("backing_off", []).append(path)
                    continue
                if catalog[path]["size_bytes"] > budget:
                    status.setdefault("no_space", []).append(path)
                    continue
                try:
                    await self.ensure(node.node_id, path)
                    status["started"] = path
                    logger.info("cluster sync: copying %s to %s", path, node.node_id)
                    break
                except (LookupError, RuntimeError) as e:
                    self._failed_at[(node.node_id, path)] = now
                    status["error"] = f"{path}: {e}"
            report[node.node_id] = status
        self.sync_report = {"at": now, "nodes": report}
        return self.sync_report

    # ---- transfers -----------------------------------------------------
    def pick_source(self, path: str, target_id: str) -> Node | None:
        """An online node, other than the target, that holds `path`. Prefers
        the one with the most free disk (it is the least likely to be in the
        middle of filling up)."""
        holders = [n for n in self.registry.online()
                   if n.node_id != target_id and any(m["path"] == path for m in n.models)]
        return max(holders, key=lambda n: n.disk_free_bytes, default=None)

    async def ensure(self, target_id: str, path: str) -> dict:
        """Make `target_id` hold `path`, copying it from a peer if needed.
        Returns a status dict; raises KeyError/LookupError/RuntimeError with a
        plain message for the route to turn into an HTTP error."""
        path = validate_model_path(path)
        target = self.registry.get(target_id)
        if target is None:
            raise KeyError(f"unknown node {target_id!r}")
        if self.registry.state(target) != "online":
            raise RuntimeError(f"node {target_id!r} is {self.registry.state(target)}, not online")
        if any(m["path"] == path for m in target.models):
            return {"state": "done", "already_present": True, "node": target_id, "path": path}
        source = self.pick_source(path, target_id)
        if source is None:
            raise LookupError(f"no online node holds {path!r}")
        size = next(m["size_bytes"] for m in source.models if m["path"] == path)
        status, body = await self.agents.fetch(target, path, size, f"{source.agent_url}/agent/files/{path}")
        if status == 507:
            raise RuntimeError(f"{target_id}: {body.get('detail', 'not enough disk space')}")
        if status >= 400:
            raise RuntimeError(f"{target_id}: copy refused ({status}): {body}")
        return {**body, "node": target_id, "source": source.node_id, "path": path}

    async def all_transfers(self) -> list[dict]:
        out = []
        for n in self.registry.all():
            if self.registry.state(n) not in ("online", "suspect"):
                continue
            try:
                out += [{**t, "node": n.node_id} for t in await self.agents.transfers(n)]
            except Exception:  # noqa: BLE001
                logger.warning("could not read transfers from %s", n.node_id)
        return out

    # ---- HTTP ----------------------------------------------------------
    def record_node_report(self, node_id: str, text: str, base_url: str = "") -> None:
        self.node_reports[node_id] = {"text": text, "at": time.time(), "server": base_url}
        logger.info("model report from %s: %s", node_id, text[:200].replace("\n", " "))

    def node_for_host(self, host: str) -> Node | None:
        """The registered node reachable at `host` (an IP or name), if any."""
        from urllib.parse import urlparse
        return next((n for n in self.registry.all() if urlparse(n.agent_url).hostname == host or n.node_id == host), None)

    # ---- thermal -------------------------------------------------------
    def node_thermal(self, n: Node) -> dict:
        """Worst GPU state on a node from its latest check-in (hysteresis is kept
        in the shared ThermalTracker). All "ok" when no thermal policy is set."""
        temps = [g.get("temperature_c") for g in n.gpus]
        if self.thermal is None:
            return {"state": OK, "max_temp_c": max((t for t in temps if t is not None), default=None), "policy": None}
        states = [self.thermal.state(f"{n.node_id}:{g['index']}") for g in n.gpus]
        p = self.thermal.policy
        return {"state": self.thermal.worst(states), "policy": {"warn_c": p.warn_c, "critical_c": p.critical_c, "resume_c": p.resume_c},
                "max_temp_c": max((t for t in temps if t is not None), default=None)}

    def load_factor(self, node_id: str) -> float:
        """Share of normal work a placement decision may give this node: 1.0
        cool, 0.5 hot, 0.0 critical (or not online). Remote inference routing
        must go through this so the master never pushes load onto a hot card."""
        n = self.registry.get(node_id)
        if n is None or self.registry.state(n) != "online":
            return 0.0
        return LOAD_FACTOR[self.node_thermal(n)["state"]]

    def node_view(self, n: Node) -> dict:
        return {
            "node_id": n.node_id, "agent_url": n.agent_url, "state": self.registry.state(n),
            "last_checkin": n.last_checkin, "last_probe_ok": n.last_probe_ok,
            "consecutive_failures": n.consecutive_failures, "gpus": n.gpus, "models": n.models,
            "disk_free_bytes": n.disk_free_bytes, "disk_total_bytes": n.disk_total_bytes,
            "models_dir": n.models_dir, "info": n.info, "thermal": self.node_thermal(n),
            "model_report": self.node_reports.get(n.node_id),
            "load_factor": self.load_factor(n.node_id),
        }

    def install(self, app: FastAPI) -> None:
        def authed(request: Request) -> None:
            if not tokens_match(self.config.token, request.headers.get(TOKEN_HEADER)):
                raise HTTPException(401, "bad or missing cluster token")

        @app.post("/cluster/checkin")
        async def checkin(request: Request):
            authed(request)
            body = await request.json()
            try:
                node_id = str(body["node_id"])
                url = body.get("agent_url") or f"http://{request.client.host}:{int(body['agent_port'])}"
            except (KeyError, ValueError, TypeError) as e:
                raise HTTPException(400, f"bad check-in: {e}") from None
            if not node_id.replace("-", "").replace("_", "").replace(".", "").isalnum():
                raise HTTPException(400, "node_id must be letters, digits, '-', '_' or '.'")
            if self.thermal is not None:
                for g in body.get("gpus") or []:
                    self.thermal.update(f"{node_id}:{g.get('index')}", g.get("temperature_c"))
            known = self.registry.get(node_id) is not None
            node = self.registry.upsert(
                node_id, url.rstrip("/"),
                models=[{"path": m["path"], "size_bytes": int(m["size_bytes"]), "last_used": m.get("last_used"),
                         "idle_since": m.get("idle_since"), "in_use": bool(m.get("in_use"))} for m in body.get("models", [])],
                gpus=body.get("gpus"), disk_free_bytes=body.get("disk_free_bytes"),
                disk_total_bytes=body.get("disk_total_bytes"), models_dir=body.get("models_dir"),
                info=body.get("info"))
            if not known:
                logger.info("cluster node %s registered at %s", node_id, node.agent_url)
                # Verify we can reach it right away instead of waiting a probe interval.
                self.registry.record_probe(node_id, await self.agents.health(node))
            return {"registered": True, "node_id": node_id, "state": self.registry.state(node),
                    "desired_version": agent_version() if self.config.auto_update else None,
                    "policy": {**self.config.agent_policy, **self.config.agent_policy_nodes.get(node_id, {}),
                               # agents check in fast once within 5 C of the warning level
                               **({"thermal_watch_c": self.thermal.policy.warn_c - 5} if self.thermal else {})}}

        @app.get("/cluster/nodes")
        async def nodes():
            return {"agent_version": agent_version(), "auto_update": self.config.auto_update,
                    "nodes": [self.node_view(n) for n in self.registry.all()]}

        @app.post("/cluster/nodes/{node_id}/build-llama")
        async def build_llama(node_id: str, request: Request):
            """Have a node build the KMIC llama.cpp for its own GPU types (needs git,
            cmake and the CUDA toolkit there). Body: {"archs": ["60","70"]} (optional)."""
            authed(request)
            node = self.registry.get(node_id)
            if node is None or self.registry.state(node) != "online":
                raise HTTPException(404, "node unknown or not online")
            body = await request.json() if await request.body() else {}
            status, out = await self.agents.build_llama(node, body.get("archs"))
            if status >= 400:
                raise HTTPException(status, out.get("detail", out))
            return out

        async def _to_node(node_id: str, request: Request, method: str, path: str, json=None, timeout: float = 30):
            authed(request)
            node = self.registry.get(node_id)
            if node is None or self.registry.state(node) not in ("online", "suspect"):
                raise HTTPException(404, "node unknown or not reachable")
            status, body = await self.agents.request(node, method, path, json, timeout)
            if status >= 400:
                raise HTTPException(status, body.get("detail", body))
            return body

        @app.get("/cluster/nodes/{node_id}/diag")
        async def node_diag(node_id: str, request: Request):
            """What is this node? OS, GPUs/driver, ports, containers, services, running llama/ollama."""
            return await _to_node(node_id, request, "GET", "/agent/diag", timeout=60)

        @app.post("/cluster/nodes/{node_id}/diag/run")
        async def node_diag_run(node_id: str, request: Request):
            """Run one read-only inspection program, e.g. {"cmd": ["docker", "ps"]}."""
            return await _to_node(node_id, request, "POST", "/agent/diag/run", await request.json(), timeout=30)

        @app.get("/cluster/nodes/{node_id}/diag/find")
        async def node_diag_find(node_id: str, request: Request, name: str = "llama-server"):
            return await _to_node(node_id, request, "GET", f"/agent/diag/find?name={name}", timeout=60)

        @app.post("/cluster/nodes/{node_id}/diag/probe")
        async def node_diag_probe(node_id: str, request: Request):
            return await _to_node(node_id, request, "POST", "/agent/diag/probe", await request.json(), timeout=15)

        @app.post("/cluster/nodes/{node_id}/config")
        async def node_config(node_id: str, request: Request):
            """Set where llama-server is on the node: {"llama_server_bin": "/path/to/llama-server"}."""
            return await _to_node(node_id, request, "POST", "/agent/config", await request.json())

        @app.post("/cluster/nodes/{node_id}/restart")
        async def node_restart(node_id: str, request: Request):
            return await _to_node(node_id, request, "POST", "/agent/restart")

        @app.get("/cluster/nodes/{node_id}/report")
        async def node_report(node_id: str):
            """The report a node's own model wrote about its machine (via tools) the last time it loaded."""
            r = self.node_reports.get(node_id)
            if r is None:
                raise HTTPException(404, "no report yet: it is written when a model first loads on that node")
            return r

        @app.get("/cluster/llama")
        async def llama_status():
            """What each node's llama-server setup looks like RIGHT NOW: asks every reachable node
            directly (a check-in is up to 30 s old). A node that cannot be asked falls back to its
            last check-in and is marked `stale`."""
            async def ask(n: Node):
                try:
                    status, body = await self.agents.request(n, "GET", "/agent/llama", None, 5)
                    if status == 200:
                        return n.node_id, {**body, "stale": False}
                except Exception:  # noqa: BLE001
                    pass
                return n.node_id, {**((n.info or {}).get("llama") or {}), "stale": True}
            return {"nodes": dict(await asyncio.gather(*(ask(n) for n in self.registry.all())))}

        @app.get("/cluster/thermal")
        async def thermal_status():
            return {"nodes": {n.node_id: {**self.node_thermal(n), "load_factor": self.load_factor(n.node_id),
                                          "gpus": [{"index": g["index"], "name": g.get("name"), "temperature_c": g.get("temperature_c"),
                                                    "utilization_pct": g.get("utilization_pct"), "power_w": g.get("power_w"),
                                                    "power_limit_w": g.get("power_limit_w")} for g in n.gpus]}
                              for n in self.registry.all()}}

        @app.post("/cluster/agents/poke")
        async def poke(request: Request):
            """Ask every agent to check in now, so a new version or policy lands
            immediately instead of at its next 30 s check-in."""
            authed(request)
            targets = [n for n in self.registry.all() if self.registry.state(n) in ("online", "suspect")]
            results = await asyncio.gather(*(self.agents.poke(n) for n in targets))
            return {"poked": [n.node_id for n, ok in zip(targets, results) if ok],
                    "failed": [n.node_id for n, ok in zip(targets, results) if not ok]}

        @app.delete("/cluster/nodes/{node_id}")
        async def forget(node_id: str, request: Request):
            authed(request)
            if not self.registry.forget(node_id):
                raise HTTPException(404, "unknown node")
            return {"forgot": node_id}

        @app.get("/cluster/models")
        async def models():
            return {"models": self.registry.models()}

        @app.post("/cluster/ensure")
        async def ensure(request: Request):
            authed(request)
            body = await request.json()
            try:
                return await self.ensure(str(body["node_id"]), str(body["path"]))
            except KeyError as e:
                raise HTTPException(404, str(e).strip("'\"")) from None
            except LookupError as e:
                raise HTTPException(404, str(e)) from None
            except ValueError as e:
                raise HTTPException(400, str(e)) from None
            except RuntimeError as e:
                raise HTTPException(409, str(e)) from None

        @app.get("/cluster/sync")
        async def sync_status():
            return {"enabled": bool(self.config.sync_models), "models": list(self.config.sync_models),
                    "reserve_bytes": self.config.sync_reserve_bytes, **self.sync_report}

        @app.post("/cluster/sync/run")
        async def sync_run(request: Request):
            authed(request)
            return await self.sync_once()

        @app.get("/cluster/prune")
        async def prune_status():
            c = self.config
            return {"enabled": c.prune_enabled, "idle_days": c.prune_idle_s / 86400, "scope": "all" if c.prune_nodes is None else list(c.prune_nodes),
                    "min_other_copies": c.prune_min_other_copies, **self.prune_report}

        @app.post("/cluster/prune/run")
        async def prune_run(request: Request):
            authed(request)
            body = await request.json() if (await request.body()) else {}
            return await self.prune_once(dry_run=body.get("dry_run"))

        @app.get("/cluster/transfers")
        async def transfers():
            return {"transfers": await self.all_transfers()}

        @app.get("/cluster/join.sh")
        async def join_script(request: Request):
            # No auth on this route, so it holds no secret.
            # Bake in the address the client used to reach us, so the node needs no --parent.
            host = request.headers.get("host", "")
            text = (_REPO / "scripts" / "join_cluster.sh").read_text()
            if host and all(c.isalnum() or c in ".-:[]" for c in host):
                text = text.replace("__MASTER_URL__", f"{request.url.scheme}://{host}")
            # The token is NOT filled in: this route has no login, so the script asks for it (or takes $CLUSTER_TOKEN).
            return PlainTextResponse(text)

        @app.get("/cluster/agent.tar.gz")
        async def agent_tarball(request: Request):
            authed(request)
            return Response(build_agent_tarball(), media_type="application/gzip")

        app.state.cluster = self
