"""Central configuration for the broker, provider, and retrieval.

Changing node prices, idle timeout, or scheduling policy should only
require edits here (or a SchedulingPolicy injection), not scattered
magic numbers in business logic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple


@dataclass(frozen=True)
class NodeTypeSpec:
    """Catalog entry for a rentable GPU node type."""

    name: str
    gpus: int
    hourly_price: float


# Fixed cloud catalog from the exercise.
NODE_CATALOG: Dict[str, NodeTypeSpec] = {
    "gpu-s": NodeTypeSpec(name="gpu-s", gpus=1, hourly_price=1.00),
    "gpu-m": NodeTypeSpec(name="gpu-m", gpus=4, hourly_price=4.50),
    "gpu-l": NodeTypeSpec(name="gpu-l", gpus=8, hourly_price=8.50),
}

ALLOWED_GPU_COUNTS: Tuple[int, ...] = (1, 2, 4, 8)


@dataclass
class BrokerConfig:
    """Runtime knobs for broker, provider, billing, and retrieval."""

    # Provider
    max_live_nodes: int = 10
    startup_delay_min_seconds: int = 4 * 60
    startup_delay_max_seconds: int = 8 * 60
    startup_failure_probability: float = 0.03
    startup_failure_timeout_seconds: int = 15 * 60
    # Deterministic capacity outages: (start_offset_s, duration_s) relative
    # to provider epoch, or generated from seed during provider init.
    capacity_outage_fraction: float = 0.05
    capacity_outage_min_seconds: int = 10 * 60
    capacity_outage_max_seconds: int = 30 * 60

    # Billing
    billing_minimum_seconds: int = 10 * 60

    # Idle reaper
    idle_timeout_seconds: int = 5 * 60

    # Provisioning retries (bounded exponential backoff, seconds)
    retry_base_seconds: int = 60
    retry_max_seconds: int = 15 * 60
    retry_max_attempts: int = 8

    # Placement / isolation
    # lifetime_team: node is owned by the first team that runs on it.
    # same_team_sharing: concurrent jobs on a node must share a team.
    team_isolation_mode: str = "lifetime_team"

    # Scheduling policy name resolved by the composition root.
    scheduling_policy: str = "priority_fifo"

    # Determinism
    random_seed: int = 42

    # Retrieval
    retrieval_strategy: str = "tfidf"
    retrieval_top_k: int = 5
    # Absolute cosine floor; flat top-2 distributions are also rejected in
    # TfidfRetriever (helps off-topic / no-match questions).
    retrieval_min_score: float = 0.15

    # Node catalog (replaceable for tests)
    node_catalog: Dict[str, NodeTypeSpec] = field(
        default_factory=lambda: dict(NODE_CATALOG)
    )

    def smallest_node_for_gpus(self, gpus: int) -> NodeTypeSpec | None:
        """Return the cheapest (fewest GPUs) node type that fits ``gpus``."""
        candidates = [
            spec for spec in self.node_catalog.values() if spec.gpus >= gpus
        ]
        if not candidates:
            return None
        return min(candidates, key=lambda s: (s.gpus, s.hourly_price))
