"""Billing and cost reporting.

Policy (documented for interview):
  - Billing starts when a launch is accepted (node.launched_at).
  - Per-second pricing; each node is billed at least ``billing_minimum_seconds``.
  - Failed startups that were accepted are billed (launch → FAILED).
  - Rejected launches (CapacityUnavailable / MaxNodesReached) are not billed.
  - Team attribution = node.owner_team (set at provision time).
  - Window [start, end]: cost(as_of=end) - cost(as_of=start) so
    sum(team costs) == total infrastructure cost for that window.
  - Still-live nodes are billed through ``end`` (and may absorb the minimum
    early if lifetime so far is under the minimum).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from app.broker.models import Job, JobStatus, Node, NodeState
from app.config import BrokerConfig
from app.storage.repository import Repository


@dataclass
class TeamCostBreakdown:
    team: str
    infrastructure_cost: float = 0.0
    consumed_gpu_hours: float = 0.0
    node_count: int = 0


@dataclass
class CostReport:
    start: int
    end: int
    total_infrastructure_cost: float
    by_team: Dict[str, TeamCostBreakdown] = field(default_factory=dict)
    consumed_gpu_hours: float = 0.0
    idle_cost: float = 0.0
    notes: str = ""


def node_billed_seconds(
    node: Node,
    as_of: int,
    minimum_seconds: int,
) -> int:
    """Billable seconds for a node as of ``as_of`` (inclusive upper bound)."""
    if as_of <= node.launched_at:
        return 0
    life_end = node.terminated_at if node.terminated_at is not None else as_of
    life_end = min(life_end, as_of)
    if life_end <= node.launched_at:
        return 0
    raw = life_end - node.launched_at
    return max(raw, minimum_seconds)


def node_cost_as_of(node: Node, as_of: int, minimum_seconds: int) -> float:
    seconds = node_billed_seconds(node, as_of, minimum_seconds)
    return seconds * node.hourly_price / 3600.0


def node_cost_in_window(
    node: Node,
    start: int,
    end: int,
    minimum_seconds: int,
) -> float:
    if end < start:
        raise ValueError("end must be >= start")
    return node_cost_as_of(node, end, minimum_seconds) - node_cost_as_of(
        node, start, minimum_seconds
    )


def attribution_team(node: Node) -> str:
    return node.owner_team or "unassigned"


def allocation_gpu_hours(
    gpus: int,
    started_at: int,
    ended_at: Optional[int],
    window_start: int,
    window_end: int,
) -> float:
    """GPU-hours of an allocation overlapping [window_start, window_end]."""
    alloc_end = ended_at if ended_at is not None else window_end
    overlap_start = max(started_at, window_start)
    overlap_end = min(alloc_end, window_end)
    if overlap_end <= overlap_start:
        return 0.0
    return gpus * (overlap_end - overlap_start) / 3600.0


class BillingEngine:
    """Compute cost reports from authoritative node/allocation rows."""

    def __init__(self, repo: Repository, config: BrokerConfig) -> None:
        self.repo = repo
        self.config = config

    def cost_report(self, start: int, end: int) -> CostReport:
        minimum = self.config.billing_minimum_seconds
        by_team: Dict[str, TeamCostBreakdown] = {}
        total = 0.0
        idle_cost = 0.0

        for node in self.repo.list_all_nodes():
            cost = node_cost_in_window(node, start, end, minimum)
            if cost == 0.0 and node.launched_at >= end:
                continue
            if cost == 0.0 and (
                node.terminated_at is not None and node.terminated_at <= start
            ):
                continue

            team = attribution_team(node)
            breakdown = by_team.setdefault(team, TeamCostBreakdown(team=team))
            breakdown.infrastructure_cost += cost
            breakdown.node_count += 1
            total += cost

            # Idle cost ≈ infrastructure − consumed GPU value is hard to price
            # 1:1; we approximate idle as cost of time with zero allocations.
            idle_cost += self._idle_cost_for_node(node, start, end)

        gpu_hours = 0.0
        team_gpu: Dict[str, float] = {}
        for job in self.repo.list_all_jobs():
            alloc = self.repo.get_allocation_for_job(job.job_id)
            if alloc is None:
                continue
            hours = allocation_gpu_hours(
                alloc.gpus,
                alloc.started_at,
                alloc.ended_at,
                start,
                end,
            )
            gpu_hours += hours
            team_gpu[job.team] = team_gpu.get(job.team, 0.0) + hours

        for team, hours in team_gpu.items():
            breakdown = by_team.setdefault(team, TeamCostBreakdown(team=team))
            breakdown.consumed_gpu_hours += hours

        # Floating point: snap tiny residuals.
        team_sum = sum(b.infrastructure_cost for b in by_team.values())
        if abs(team_sum - total) > 1e-9:
            # Should not happen with this attribution policy.
            total = team_sum

        return CostReport(
            start=start,
            end=end,
            total_infrastructure_cost=total,
            by_team=by_team,
            consumed_gpu_hours=gpu_hours,
            idle_cost=idle_cost,
            notes=(
                "Window cost = cumulative(end) - cumulative(start); "
                "minimum billing applied in cumulative totals; "
                "team = node.owner_team."
            ),
        )

    def record_closed_interval(self, node: Node) -> None:
        """Persist a closed billing row when a node reaches FAILED/TERMINATED."""
        if node.terminated_at is None:
            return
        if node.state not in {NodeState.FAILED, NodeState.TERMINATED}:
            return
        billed = node_billed_seconds(
            node, node.terminated_at, self.config.billing_minimum_seconds
        )
        cost = billed * node.hourly_price / 3600.0
        self.repo.upsert_billing_interval(
            interval_id=f"bill-{node.node_id}",
            node_id=node.node_id,
            team=attribution_team(node),
            hourly_price=node.hourly_price,
            started_at=node.launched_at,
            ended_at=node.terminated_at,
            billed_seconds=billed,
            cost=cost,
        )

    def _idle_cost_for_node(self, node: Node, start: int, end: int) -> float:
        """Cost of seconds in-window where the node had no active allocation."""
        if end <= start or end <= node.launched_at:
            return 0.0
        life_end = node.terminated_at if node.terminated_at is not None else end
        life_end = min(life_end, end)
        life_start = max(node.launched_at, start)
        if life_end <= life_start:
            return 0.0

        busy = 0
        for alloc in self.repo.db.fetchall(
            """
            SELECT started_at, ended_at FROM allocations WHERE node_id = ?
            """,
            (node.node_id,),
        ):
            a_end = alloc["ended_at"] if alloc["ended_at"] is not None else end
            o_start = max(alloc["started_at"], life_start)
            o_end = min(a_end, life_end)
            if o_end > o_start:
                busy += o_end - o_start

        idle_seconds = max(0, (life_end - life_start) - busy)
        # Idle priced at full node hourly rate (includes unused GPUs).
        return idle_seconds * node.hourly_price / 3600.0
