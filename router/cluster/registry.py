"""Parent-side record of which nodes exist and whether they are usable.

Pure state, no I/O: the clock is injected and probing lives in service.py, so
the state machine is unit-testable.

A node is `pending` until the parent's own probe reaches it once (a check-in
only proves the node can reach us, not that we can reach it), `online` while
probes succeed, `suspect` after a failed probe, and `offline` after
`offline_after` consecutive failures or when it has stopped checking in for
`stale_after` seconds.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable


@dataclass
class Node:
    node_id: str
    agent_url: str
    registered_at: float
    last_checkin: float
    last_probe_ok: float | None = None
    consecutive_failures: int = 0
    probed: bool = False
    models: list[dict] = field(default_factory=list)  # {"path": str, "size_bytes": int}
    gpus: list[dict] = field(default_factory=list)
    disk_free_bytes: int = 0
    disk_total_bytes: int = 0
    models_dir: str = ""
    info: dict = field(default_factory=dict)


class NodeRegistry:
    def __init__(
        self,
        clock: Callable[[], float] = time.time,
        offline_after: int = 3,
        stale_after: float = 120.0,
    ) -> None:
        self._clock = clock
        self._offline_after = offline_after
        self._stale_after = stale_after
        self._nodes: dict[str, Node] = {}

    def upsert(self, node_id: str, agent_url: str, **inventory) -> Node:
        now = self._clock()
        node = self._nodes.get(node_id)
        if node is None:
            node = Node(node_id=node_id, agent_url=agent_url, registered_at=now, last_checkin=now)
            self._nodes[node_id] = node
        elif node.agent_url != agent_url:
            # Address changed (new IP/port): it must be re-verified.
            node.agent_url = agent_url
            node.probed = False
            node.consecutive_failures = 0
        node.last_checkin = now
        for key in ("models", "gpus", "disk_free_bytes", "disk_total_bytes", "models_dir", "info"):
            if key in inventory and inventory[key] is not None:
                setattr(node, key, inventory[key])
        return node

    def record_probe(self, node_id: str, ok: bool) -> None:
        node = self._nodes.get(node_id)
        if node is None:
            return
        node.probed = True
        if ok:
            node.consecutive_failures = 0
            node.last_probe_ok = self._clock()
        else:
            node.consecutive_failures += 1

    def state(self, node: Node) -> str:
        if self._clock() - node.last_checkin > self._stale_after:
            return "offline"
        if node.consecutive_failures >= self._offline_after:
            return "offline"
        if node.consecutive_failures > 0:
            return "suspect"
        return "online" if node.probed else "pending"

    def get(self, node_id: str) -> Node | None:
        return self._nodes.get(node_id)

    def all(self) -> list[Node]:
        return list(self._nodes.values())

    def online(self) -> list[Node]:
        return [n for n in self._nodes.values() if self.state(n) == "online"]

    def forget(self, node_id: str) -> bool:
        return self._nodes.pop(node_id, None) is not None

    def models(self) -> dict[str, dict]:
        """path -> {"size_bytes", "nodes": [node_id, ...]} over usable nodes
        (online or suspect: a single missed probe shouldn't hide a model)."""
        out: dict[str, dict] = {}
        for n in self._nodes.values():
            if self.state(n) not in ("online", "suspect"):
                continue
            for m in n.models:
                entry = out.setdefault(m["path"], {"size_bytes": m["size_bytes"], "nodes": []})
                entry["nodes"].append(n.node_id)
        return out
