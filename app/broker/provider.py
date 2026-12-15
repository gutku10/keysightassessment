"""Fake cloud provider with deterministic failures and capacity bursts.

Distinguishes:
  - Rejected launch (CapacityUnavailable / MaxNodesReached): no node created,
    no billing.
  - Accepted launch that later fails to become ready: node exists in BOOTING
    then FAILED; billing starts at launch (handled by billing layer).

Capacity outages are correlated windows, not independent per-call coin flips.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from app.config import BrokerConfig, NodeTypeSpec


class CapacityUnavailable(Exception):
    """Provider has no capacity during a burst outage window."""


class MaxNodesReached(Exception):
    """Live node count (BOOTING + READY) would exceed the configured limit."""


class UnknownNodeType(ValueError):
    """Requested node type is not in the catalog."""


@dataclass(frozen=True)
class LaunchAccepted:
    """Result of an accepted launch request (node must still boot)."""

    node_id: str
    node_type: str
    gpus: int
    hourly_price: float
    launched_at: int
    will_fail_startup: bool
    outcome_at: int  # NODE_READY or NODE_FAILED fire time


OutageWindow = Tuple[int, int]  # [start, end) in simulated seconds


class FakeCloudProvider:
    """Replaceable simulated cloud. State is serializable for restart safety."""

    def __init__(
        self,
        config: BrokerConfig,
        *,
        outages: Optional[Sequence[OutageWindow]] = None,
        outage_horizon_seconds: int = 14 * 24 * 3600,
    ) -> None:
        self.config = config
        self._rng = random.Random(config.random_seed)
        self._next_node_seq = 1
        self._outages: List[OutageWindow] = (
            list(outages)
            if outages is not None
            else self._generate_outages(outage_horizon_seconds)
        )
        # Stats for reporting / tests
        self.accepted_launches = 0
        self.rejected_capacity = 0
        self.rejected_max_nodes = 0
        self.startup_failures_planned = 0

    # --- public API -------------------------------------------------------

    def capacity_available(self, now: int) -> bool:
        """True when ``now`` is outside every outage window."""
        for start, end in self._outages:
            if start <= now < end:
                return False
        return True

    def try_launch(
        self,
        node_type: str,
        now: int,
        live_node_count: int,
    ) -> LaunchAccepted:
        """Accept or reject a launch. Does not mutate broker node tables."""
        spec = self._resolve_type(node_type)

        if live_node_count >= self.config.max_live_nodes:
            self.rejected_max_nodes += 1
            raise MaxNodesReached(
                f"live nodes={live_node_count} >= max={self.config.max_live_nodes}"
            )

        if not self.capacity_available(now):
            self.rejected_capacity += 1
            raise CapacityUnavailable(f"capacity outage at t={now}")

        node_id = f"n-{self._next_node_seq}"
        self._next_node_seq += 1

        will_fail = self._rng.random() < self.config.startup_failure_probability
        if will_fail:
            outcome_at = now + self.config.startup_failure_timeout_seconds
            self.startup_failures_planned += 1
        else:
            delay = self._rng.randint(
                self.config.startup_delay_min_seconds,
                self.config.startup_delay_max_seconds,
            )
            outcome_at = now + delay

        self.accepted_launches += 1
        return LaunchAccepted(
            node_id=node_id,
            node_type=spec.name,
            gpus=spec.gpus,
            hourly_price=spec.hourly_price,
            launched_at=now,
            will_fail_startup=will_fail,
            outcome_at=outcome_at,
        )

    def export_state(self) -> dict:
        """Serializable provider state for SQLite persistence."""
        return {
            "rng_state": list(self._rng.getstate()[1]),  # MT state tuple payload
            "rng_version": self._rng.getstate()[0],
            "rng_gauss": self._rng.getstate()[2],
            "outages": self._outages,
            "next_node_seq": self._next_node_seq,
            "accepted_launches": self.accepted_launches,
            "rejected_capacity": self.rejected_capacity,
            "rejected_max_nodes": self.rejected_max_nodes,
            "startup_failures_planned": self.startup_failures_planned,
        }

    def import_state(self, state: dict) -> None:
        """Restore RNG and counters without relaunching nodes."""
        version = state.get("rng_version", 3)
        mt_state = tuple(state["rng_state"])
        gauss = state.get("rng_gauss", None)
        self._rng.setstate((version, mt_state, gauss))
        self._outages = [tuple(w) for w in state["outages"]]
        self._next_node_seq = int(state["next_node_seq"])
        self.accepted_launches = int(state.get("accepted_launches", 0))
        self.rejected_capacity = int(state.get("rejected_capacity", 0))
        self.rejected_max_nodes = int(state.get("rejected_max_nodes", 0))
        self.startup_failures_planned = int(
            state.get("startup_failures_planned", 0)
        )

    def outages(self) -> List[OutageWindow]:
        return list(self._outages)

    # --- internals --------------------------------------------------------

    def _resolve_type(self, node_type: str) -> NodeTypeSpec:
        spec = self.config.node_catalog.get(node_type)
        if spec is None:
            raise UnknownNodeType(f"unknown node type: {node_type}")
        return spec

    def _generate_outages(self, horizon: int) -> List[OutageWindow]:
        """Place correlated outage windows covering roughly ``capacity_outage_fraction``.

        Walk the timeline in steps. Occasionally open a multi-minute outage
        so failures cluster instead of appearing as independent noise.
        """
        outages: List[OutageWindow] = []
        t = 0
        step = 60 * 60  # evaluate once per simulated hour
        # Probability per hour chosen so expected outage fraction ≈ configured.
        avg_outage = (
            self.config.capacity_outage_min_seconds
            + self.config.capacity_outage_max_seconds
        ) / 2
        # P(start outage in this hour) * avg_outage / step ≈ fraction
        p_start = min(
            0.5,
            (self.config.capacity_outage_fraction * step) / max(avg_outage, 1),
        )
        while t < horizon:
            if self._rng.random() < p_start:
                duration = self._rng.randint(
                    self.config.capacity_outage_min_seconds,
                    self.config.capacity_outage_max_seconds,
                )
                start = t + self._rng.randint(0, max(step - 1, 0))
                end = min(start + duration, horizon)
                if start < end:
                    outages.append((start, end))
                t = end
            else:
                t += step
        return outages


def dumps_provider_state(state: dict) -> tuple[str, str, int]:
    """Split export_state into columns matching ``provider_state`` schema."""
    rng_state_json = json.dumps(
        {
            "rng_state": state["rng_state"],
            "rng_version": state["rng_version"],
            "rng_gauss": state["rng_gauss"],
            "accepted_launches": state["accepted_launches"],
            "rejected_capacity": state["rejected_capacity"],
            "rejected_max_nodes": state["rejected_max_nodes"],
            "startup_failures_planned": state["startup_failures_planned"],
        },
        separators=(",", ":"),
    )
    outages_json = json.dumps(state["outages"], separators=(",", ":"))
    return rng_state_json, outages_json, int(state["next_node_seq"])


def loads_provider_state(
    rng_state_json: str, outages_json: str, next_node_seq: int
) -> dict:
    meta = json.loads(rng_state_json) if rng_state_json else {}
    if not meta:
        # Fresh DB default row uses '{}'
        return {
            "rng_state": list(random.Random(0).getstate()[1]),
            "rng_version": 3,
            "rng_gauss": None,
            "outages": json.loads(outages_json or "[]"),
            "next_node_seq": next_node_seq,
            "accepted_launches": 0,
            "rejected_capacity": 0,
            "rejected_max_nodes": 0,
            "startup_failures_planned": 0,
        }
    meta["outages"] = json.loads(outages_json or "[]")
    meta["next_node_seq"] = next_node_seq
    return meta
