"""Scheduling policies: decide job order only (not placement).

Swap this module to change fairness without touching the rest of the broker.
"""

from __future__ import annotations

from typing import List, Protocol, Sequence

from app.broker.models import Job


class SchedulingPolicy(Protocol):
    def order_jobs(self, jobs: Sequence[Job], current_time: int) -> List[Job]:
        """Return jobs in the order they should be considered for placement."""


class PriorityFifoPolicy:
    """High > normal > low; FIFO within the same priority. No preemption."""

    def order_jobs(self, jobs: Sequence[Job], current_time: int) -> List[Job]:
        del current_time  # baseline policy is time-independent
        return sorted(
            jobs,
            key=lambda j: (-j.priority.rank, j.submitted_at, j.job_id),
        )