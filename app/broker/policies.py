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


class TeamRoundRobinPolicy:
    """Alternate across teams to reduce single-team queue dominance.

    Within each team, jobs stay FIFO by submission time. Priority is ignored
    here on purpose so the policy is a clear fairness alternative.
    """

    def order_jobs(self, jobs: Sequence[Job], current_time: int) -> List[Job]:
        del current_time
        from collections import defaultdict, deque

        by_team: dict[str, deque] = defaultdict(deque)
        for job in sorted(jobs, key=lambda j: (j.submitted_at, j.job_id)):
            by_team[job.team].append(job)

        # Stable team order: earliest waiting submission first.
        team_order = sorted(
            by_team.keys(),
            key=lambda t: (by_team[t][0].submitted_at, by_team[t][0].job_id),
        )
        ordered: List[Job] = []
        while any(by_team[t] for t in team_order):
            for team in team_order:
                if by_team[team]:
                    ordered.append(by_team[team].popleft())
        return ordered