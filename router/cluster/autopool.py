"""Auto-pool: every cluster node that can run a model joins that model's load-balancer group by itself.

Config (router.yaml, under `cluster:`), one entry per group to grow:

    cluster:
      autopool:
        - group: import          # an existing `groups:` entry; its declared members stay as they are
          template: import-a     # a declared single-GPU model whose settings every generated member copies
          nodes: all             # or a list of node ids
          min_vram_gb: 15        # optional: skip cards smaller than this
          fetch_model: false     # true: copy the template's GGUF to a node that lacks it (through /cluster/ensure)
          interval_s: 10
          health_timeout_s: 300  # a member joins the group only after it has loaded and answered /health

What it does, every `interval_s`:
  * For each ONLINE node that is not this machine, has a llama-server (reported in its check-in) and holds the
    template's GGUF, it wants one member per GPU: `<group>-<node>-g<gpu>` = a copy of the template with `host`,
    `port` (template port + gpu index), `gguf` (the node's own path), `cuda_visible_devices` set.
  * A wanted member is loaded in the background (long timeout, pinned so idle eviction leaves it alone) and only
    then added to the group, so a cold load never lands on a request.
  * A member whose node went offline (or lost the engine/model/GPU) is removed from the group, unpinned and unloaded;
    it comes back by itself when the node does.
  * While a configuration that does not contain the template is active, the pool is switched off (its members
    would otherwise fight the configuration switch).
Nothing here edits router.yaml or deletes any file: members are runtime-only. `GET /cluster/autopool` shows the state.
"""
from __future__ import annotations

import asyncio
import dataclasses
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import yaml

from router.cluster.remote import local_addresses, refresh_local_addresses
from router.models import ModelConfig, RouterConfig

logger = logging.getLogger(__name__)

RETRY_AFTER_S = 60.0     # wait before trying a member that failed to load again


@dataclass(frozen=True)
class PoolRule:
    group: str
    template: str
    nodes: tuple[str, ...] | None = None      # None = every node
    min_vram_mib: int = 0
    fetch_model: bool = False
    interval_s: float = 10.0
    health_timeout_s: float = 300.0


def load_autopool_rules(router_yaml: Path, config: RouterConfig) -> list[PoolRule]:
    """The `cluster.autopool` entries, validated against the declared groups and models. [] when absent."""
    raw = ((yaml.safe_load(Path(router_yaml).read_text()) or {}).get("cluster") or {}).get("autopool") or []
    if isinstance(raw, dict):
        raw = [raw]
    rules: list[PoolRule] = []
    for r in raw:
        group, template = str(r.get("group", "")), str(r.get("template", ""))
        if group not in config.groups:
            raise ValueError(f"cluster.autopool: group {group!r} is not declared under `groups:`")
        if template not in config.models:
            raise ValueError(f"cluster.autopool: template {template!r} is not a declared model")
        if "," in (config.models[template].cuda_visible_devices or ""):
            raise ValueError(f"cluster.autopool: template {template!r} spans several GPUs; use a single-GPU template")
        nodes = r.get("nodes", "all")
        rules.append(PoolRule(
            group=group, template=template,
            nodes=None if nodes in (None, "all") else tuple(str(n) for n in nodes),
            min_vram_mib=int(float(r.get("min_vram_gb", 0)) * 1024),
            fetch_model=bool(r.get("fetch_model", False)),
            interval_s=float(r.get("interval_s", 10)),
            health_timeout_s=float(r.get("health_timeout_s", 300)),
        ))
    return rules


def _safe(text: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "-" for c in text)


class AutoPool:
    def __init__(self, config: RouterConfig, cluster, process_manager, rules: list[PoolRule],
                 clock=time.monotonic, local_addrs: set[str] | None = None) -> None:
        self._config, self._cluster, self._pm, self._rules = config, cluster, process_manager, rules
        self._clock = clock
        self._local = local_addrs if local_addrs is not None else local_addresses()
        self._local_auto = local_addrs is None     # a set handed in (tests) is taken as given
        self._local_state: dict = {}
        # the members the group was declared with in router.yaml; the pool only ever adds to / removes from the rest
        self._base = {r.group: list(config.groups[r.group]) for r in rules}
        self._admitted: dict[str, dict[str, str]] = {r.group: {} for r in rules}    # group -> {member: node_id}
        self._loading: dict[str, asyncio.Task] = {}
        self._failed_at: dict[str, float] = {}
        self._last_error: dict[str, str] = {}
        self._fetching: set[tuple[str, str]] = set()
        self._task: asyncio.Task | None = None
        self.last_pass: float | None = None

    # ---- what is wanted -------------------------------------------------
    @staticmethod
    def _has_engine(node) -> bool:
        return bool(((node.info or {}).get("llama") or {}).get("bins"))

    @staticmethod
    def _node_path(node, template_gguf: str) -> str | None:
        """The template's file as the node holds it (the node reports paths relative to its models dir)."""
        t = Path(template_gguf).as_posix()
        for m in node.models or []:
            p = m.get("path", "")
            if p and (t == p or t.endswith("/" + p)):
                return p
        return None

    def _rule_active(self, rule: PoolRule) -> bool:
        active = self._pm.active_configuration()
        if not active or not self._config.configurations:
            return True
        return rule.template in self._config.configurations.get(active, [])

    def wanted(self, rule: PoolRule) -> dict[str, tuple[str, ModelConfig]]:
        """member name -> (node id, its ModelConfig) for every GPU that should be in the pool right now."""
        out: dict[str, tuple[str, ModelConfig]] = {}
        if self._local_auto:
            refresh_local_addresses(self._local, self._local_state)
        tpl = self._config.models[rule.template]
        for node in self._cluster.registry.online():
            host = urlparse(node.agent_url).hostname or ""
            if host in self._local or (rule.nodes is not None and node.node_id not in rule.nodes):
                continue
            if not self._has_engine(node):
                continue
            rel = self._node_path(node, tpl.gguf)
            if rel is None:
                if rule.fetch_model:
                    self._request_copy(node, tpl.gguf)
                continue
            gguf = f"{(node.models_dir or '').rstrip('/')}/{rel}"
            for g in node.gpus or []:
                idx = g.get("index")
                if idx is None or int(g.get("memory_total_mib") or 0) < rule.min_vram_mib:
                    continue
                name = f"{rule.group}-{_safe(node.node_id)}-g{int(idx)}"
                out[name] = (node.node_id, dataclasses.replace(
                    tpl, name=name, gguf=gguf, port=tpl.port + int(idx), cuda_visible_devices=str(int(idx)),
                    host=host, preload=False, always_on=False))
        return out

    def _request_copy(self, node, template_gguf: str) -> None:
        """fetch_model: ask the cluster to copy the template's file to this node (once; /cluster/ensure checks space,
        verifies size + SHA-256, never deletes anything)."""
        local_rel = self._local_relative(template_gguf)
        key = (node.node_id, local_rel)
        if local_rel is None or key in self._fetching:
            return
        self._fetching.add(key)

        async def go() -> None:
            try:
                res = await self._cluster.ensure(node.node_id, local_rel)
                logger.info("autopool: asked %s to fetch %s: %s", node.node_id, local_rel, res)
            except Exception as e:  # noqa: BLE001
                logger.warning("autopool: could not ask %s to fetch %s: %s", node.node_id, local_rel, e)
                self._last_error[f"{node.node_id}:fetch"] = str(e)
            finally:
                self._fetching.discard(key)
        asyncio.get_running_loop().create_task(go())

    def _local_relative(self, template_gguf: str) -> str | None:
        """The template's path relative to this machine's own models dir, as its agent reports it."""
        t = Path(template_gguf).as_posix()
        for n in self._cluster.registry.all():
            if (urlparse(n.agent_url).hostname or "") in self._local:
                for m in n.models or []:
                    if t == m["path"] or t.endswith("/" + m["path"]):
                        return m["path"]
        return None

    # ---- one pass -------------------------------------------------------
    async def reconcile(self) -> None:
        for rule in self._rules:
            await self._reconcile_rule(rule)
        self.last_pass = time.time()

    async def _reconcile_rule(self, rule: PoolRule) -> None:
        admitted = self._admitted[rule.group]
        wanted = self.wanted(rule) if self._rule_active(rule) else {}
        # leaving: no longer wanted
        for name in [m for m in admitted if m not in wanted]:
            await self._retire(rule, name, "node/GPU/model gone or pool inactive")
        for name, task in list(self._loading.items()):
            if name.startswith(f"{rule.group}-") and name not in wanted:
                task.cancel()
        # arriving: wanted, not yet in the group, not already loading, not in back-off
        for name, (node_id, cfg) in wanted.items():
            if name in admitted or name in self._loading:
                continue
            if self._clock() - self._failed_at.get(name, float("-inf")) < RETRY_AFTER_S:
                continue
            self._config.models[name] = cfg          # runtime-only registration (RouterConfig.models is a plain dict)
            self._loading[name] = asyncio.get_running_loop().create_task(self._admit(rule, name, node_id))

    async def _admit(self, rule: PoolRule, name: str, node_id: str) -> None:
        try:
            await self._pm.ensure_loaded(name, health_timeout=rule.health_timeout_s)
            self._pm.pin(name)
            self._admitted[rule.group][name] = node_id
            self._publish(rule.group)
            self._last_error.pop(name, None)
            logger.info("autopool: %s joined group %r (node %s)", name, rule.group, node_id)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001
            self._failed_at[name] = self._clock()
            self._last_error[name] = str(e)
            logger.warning("autopool: %s could not load, will retry in %.0fs: %s", name, RETRY_AFTER_S, e)
        finally:
            self._loading.pop(name, None)

    async def _retire(self, rule: PoolRule, name: str, why: str) -> None:
        self._admitted[rule.group].pop(name, None)
        self._publish(rule.group)
        self._pm.unpin(name)
        try:
            await self._pm.unload(name)
        except Exception as e:  # noqa: BLE001
            logger.warning("autopool: unloading %s: %s", name, e)
        logger.info("autopool: %s left group %r (%s)", name, rule.group, why)

    def _publish(self, group: str) -> None:
        """The live group = its declared members + the admitted ones (replaced as one list, so readers never see a half update)."""
        self._config.groups[group] = self._base[group] + sorted(self._admitted[group])

    # ---- lifecycle / status ----------------------------------------------
    async def _loop(self) -> None:
        interval = min(r.interval_s for r in self._rules)
        while True:
            try:
                await self.reconcile()
            except Exception:  # noqa: BLE001
                logger.exception("autopool pass failed")
            await asyncio.sleep(interval)

    def start(self) -> None:
        if self._rules and self._task is None:
            self._task = asyncio.get_running_loop().create_task(self._loop())

    async def stop(self) -> None:
        for t in [self._task, *self._loading.values()]:
            if t:
                t.cancel()

    def status(self) -> dict:
        return {"rules": [dataclasses.asdict(r) for r in self._rules], "last_pass": self.last_pass,
                "groups": {g: {"declared": self._base[g], "pool": dict(self._admitted[g]),
                               "loading": sorted(n for n in self._loading if n.startswith(f"{g}-")),
                               "live": list(self._config.groups[g])} for g in self._base},
                "errors": dict(self._last_error)}

    def install(self, app) -> None:
        @app.get("/cluster/autopool")
        async def autopool_status() -> dict:
            return self.status()
