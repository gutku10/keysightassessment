"""Placement and provisioning helpers used by BrokerService.

Kept separate from job-ordering policy changes map cleanly:
  - change order  → policies.py
  - change fit    → find_best_fit_node
  - change launch → choose_node_type / reservation checks
"""

from __future__ import annotations

from typing import List, Optional, Sequence

from app.broker.models import Job, Node, NodeState
from app.config import BrokerConfig, NodeTypeSpec
from app.storage.repository import Repository


def free_gpus(repo: Repository, node: Node) -> int:
    return node.gpu_capacity - repo.allocated_gpus_on_node(node.node_id)


def node_allows_team(node: Node, team: str, isolation_mode: str) -> bool:
    """Lifetime isolation eligibility.

    lifetime_team: empty owner accepts any team; once set, only that team.
    """
    if isolation_mode == "off":
        return True
    # lifetime_team (default) and same_team_sharing both block cross-team
    # concurrent use; lifetime also pins owner permanently on the node.
    if node.owner_team is None:
        return True
    return node.owner_team == team


def find_best_fit_node(
    repo: Repository,
    job: Job,
    ready_nodes: Sequence[Node],
    *,
    isolation_mode: str,
) -> Optional[Node]:
    """Prefer the ready node that leaves the least unused GPU capacity."""
    best: Optional[Node] = None
    best_waste: Optional[int] = None
    for node in ready_nodes:
        if node.state != NodeState.READY:
            continue
        if not node_allows_team(node, job.team, isolation_mode):
            continue
        free = free_gpus(repo, node)
        if free < job.requested_gpus:
            continue
        waste = free - job.requested_gpus
        if best is None or waste < best_waste:  # type: ignore[operator]
            best = node
            best_waste = waste
    return best


def reserved_gpus_on_node(repo: Repository, node_id: str) -> int:
    return repo.sum_reserved_gpus_for_node(node_id)


def find_booting_node_for_job(
    repo: Repository,
    job: Job,
    booting_nodes: Sequence[Node],
    *,
    isolation_mode: str,
) -> Optional[Node]:
    """Reuse already-booting capacity when enough unreserved GPUs remain."""
    for node in booting_nodes:
        if node.state != NodeState.BOOTING:
            continue
        if not node_allows_team(node, job.team, isolation_mode):
            continue
        free = node.gpu_capacity - reserved_gpus_on_node(repo, node.node_id)
        if free >= job.requested_gpus:
            return node
    return None


def choose_node_type(config: BrokerConfig, gpus: int) -> Optional[NodeTypeSpec]:
    return config.smallest_node_for_gpus(gpus)


def list_queued(repo: Repository) -> List[Job]:
    from app.broker.models import JobStatus

    return repo.list_jobs_by_status(JobStatus.QUEUED)
