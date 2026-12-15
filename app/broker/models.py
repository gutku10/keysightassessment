"""Domain models and validation for jobs, nodes, and allocations.

These are plain typed records used by the broker and storage layer.
API schemas (Pydantic) live separately under ``app.api``.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

from app.config import ALLOWED_GPU_COUNTS


class JobStatus(str, Enum):
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"

    @property
    def is_terminal(self) -> bool:
        return self in {
            JobStatus.SUCCEEDED,
            JobStatus.FAILED,
            JobStatus.CANCELLED,
        }


class Priority(str, Enum):
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"

    @property
    def rank(self) -> int:
        """Higher number = higher scheduling priority."""
        return {Priority.LOW: 0, Priority.NORMAL: 1, Priority.HIGH: 2}[self]


class NodeState(str, Enum):
    BOOTING = "BOOTING"
    READY = "READY"
    FAILED = "FAILED"
    TERMINATED = "TERMINATED"

    @property
    def is_live(self) -> bool:
        """Counts toward the provider's max live node limit."""
        return self in {NodeState.BOOTING, NodeState.READY}


TERMINAL_JOB_STATUSES = frozenset(
    {JobStatus.SUCCEEDED, JobStatus.FAILED, JobStatus.CANCELLED}
)


@dataclass
class Job:
    job_id: str
    team: str
    requested_gpus: int
    estimated_duration_seconds: int
    priority: Priority
    status: JobStatus
    submitted_at: int
    idempotency_key: str
    started_at: Optional[int] = None
    completed_at: Optional[int] = None
    # Optional simulator-only fields; never used by the scheduler.
    actual_duration_seconds: Optional[int] = None
    recorded_outcome: Optional[str] = None


@dataclass
class Node:
    node_id: str
    node_type: str
    gpu_capacity: int
    hourly_price: float
    state: NodeState
    launched_at: int
    ready_at: Optional[int] = None
    terminated_at: Optional[int] = None
    idle_since: Optional[int] = None
    # Set on first allocation under lifetime_team isolation.
    owner_team: Optional[str] = None


@dataclass
class Allocation:
    allocation_id: str
    job_id: str
    node_id: str
    gpus: int
    started_at: int
    ended_at: Optional[int] = None


class ValidationError(ValueError):
    """Raised when a job submission payload is invalid."""


class IdempotencyConflictError(ValueError):
    """Same idempotency key reused with a different payload."""

    def __init__(self, existing_job_id: str, message: str | None = None) -> None:
        self.existing_job_id = existing_job_id
        super().__init__(message or "Idempotency key conflict")


def validate_job_request(
    *,
    team: str,
    gpus: int,
    estimated_duration_seconds: int,
    priority: str,
    idempotency_key: str,
) -> Priority:
    """Validate submission fields. Returns the parsed Priority.

    Idempotency keys are globally unique (not scoped per team).
    """
    if not isinstance(team, str) or not team.strip():
        raise ValidationError("team must be a non-empty string")

    if gpus not in ALLOWED_GPU_COUNTS:
        raise ValidationError(
            f"gpus must be one of {ALLOWED_GPU_COUNTS}, got {gpus}"
        )

    if not isinstance(estimated_duration_seconds, int):
        raise ValidationError("estimated_duration_seconds must be an integer")
    if estimated_duration_seconds <= 0:
        raise ValidationError("estimated_duration_seconds must be positive")

    try:
        parsed_priority = Priority(priority)
    except ValueError as exc:
        raise ValidationError(
            "priority must be one of: low, normal, high"
        ) from exc

    if not isinstance(idempotency_key, str) or not idempotency_key.strip():
        raise ValidationError("idempotency_key must be a non-empty string")

    return parsed_priority


def payloads_match(existing: Job, *, team: str, gpus: int,
                   estimated_duration_seconds: int, priority: Priority) -> bool:
    """True if a resubmission matches the original job payload."""
    return (
        existing.team == team
        and existing.requested_gpus == gpus
        and existing.estimated_duration_seconds == estimated_duration_seconds
        and existing.priority == priority
    )
