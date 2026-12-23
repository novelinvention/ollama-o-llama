"""GPU temperature policy shared by the local load balancer and the cluster.

States: ok -> hot (>= warn_c) -> critical (>= critical_c). A GPU only returns
to ok once it is at or below resume_c, so a card hovering at the threshold
doesn't flap between states (and so between "send it work" and "don't").

`load_factor` is what a placement decision multiplies a node's share by:
full load when ok, half when hot, none when critical.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)

OK, HOT, CRITICAL = "ok", "hot", "critical"
_RANK = {OK: 0, HOT: 1, CRITICAL: 2}
LOAD_FACTOR = {OK: 1.0, HOT: 0.5, CRITICAL: 0.0}


@dataclass(frozen=True)
class ThermalPolicy:
    warn_c: float = 80.0
    critical_c: float = 87.0
    resume_c: float = 75.0

    def __post_init__(self) -> None:
        if not self.resume_c < self.warn_c < self.critical_c:
            raise ValueError("thermal: need resume_c < warn_c < critical_c")


def load_thermal_policy(router_yaml: Path) -> ThermalPolicy | None:
    """The top-level `thermal:` section of router.yaml, or None when absent
    (no temperature-based decisions are made)."""
    raw = (yaml.safe_load(router_yaml.read_text()) or {}).get("thermal")
    if not raw or not raw.get("enabled", True):
        return None
    return ThermalPolicy(float(raw.get("warn_c", 80)), float(raw.get("critical_c", 87)), float(raw.get("resume_c", 75)))


class ThermalTracker:
    def __init__(self, policy: ThermalPolicy) -> None:
        self.policy = policy
        self._state: dict[str, str] = {}

    def update(self, key: str, temp_c: float | None) -> str:
        """Record a reading for `key` (e.g. "rack2:0") and return its state."""
        if temp_c is None:
            return self._state.get(key, OK)           # no reading: don't change anything
        p, prev = self.policy, self._state.get(key, OK)
        if temp_c >= p.critical_c:
            new = CRITICAL
        elif temp_c >= p.warn_c:
            new = HOT
        elif temp_c <= p.resume_c:
            new = OK
        else:                                         # dead band: cooling, but not cool enough yet
            new = HOT if prev in (HOT, CRITICAL) else OK
        if new != prev:
            logger.warning("thermal: %s %s -> %s at %.0f C", key, prev, new, temp_c)
        self._state[key] = new
        return new

    def state(self, key: str) -> str:
        return self._state.get(key, OK)

    def worst(self, states: list[str]) -> str:
        return max(states, key=_RANK.__getitem__, default=OK)

    def forget_prefix(self, prefix: str) -> None:
        for k in [k for k in self._state if k.startswith(prefix)]:
            del self._state[k]
