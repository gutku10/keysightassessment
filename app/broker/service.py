"""BrokerService: orchestrates jobs, scheduling, provider, and events.

API / replay / CLI should call this — not the scheduler or provider directly.
"""

from __future__ import annotations

import logging
import uuid
from typing import List, Optional

from app.broker.models import (
    Allocation,
    IdempotencyConflictError,
    Job,
    JobStatus,
    Node,
    NodeState,
    Priority,
    ValidationError,
    payloads_match,
    validate_job_request,
)
from app.broker.billing import BillingEngine, CostReport
from app.broker.policies import PriorityFifoPolicy, SchedulingPolicy
from app.broker.provider import (
    CapacityUnavailable,
    FakeCloudProvider,
    MaxNodesReached,
    dumps_provider_state,
    loads_provider_state,
)
from app.broker.scheduler import (
    choose_node_type,
    find_best_fit_node,
    find_booting_node_for_job,
    free_gpus,
    list_queued,
)
from app.config import BrokerConfig
from app.simulation.clock import SimulatedClock
from app.simulation.engine import SimulationEngine
from app.simulation.events import EventType, ScheduledEvent
from app.storage.database import Database
from app.storage.repository import Repository

logger = logging.getLogger(__name__)


class JobNotFoundError(LookupError):
    pass


class InvalidJobStateError(ValueError):
    pass


class BrokerService:
    """Single entry point for broker mutations."""

    def __init__(
        self,
        db: Database,
        config: Optional[BrokerConfig] = None,
        *,
        policy: Optional[SchedulingPolicy] = None,
        provider: Optional[FakeCloudProvider] = None,
    ) -> None:
        self.db = db
        self.config = config or BrokerConfig()
        self.repo = Repository(db)
        self.clock = SimulatedClock(self.repo)
        self.engine = SimulationEngine(self.clock, self.repo)
        self.policy = policy or PriorityFifoPolicy()
        self.provider = provider or FakeCloudProvider(self.config)
        self.billing = BillingEngine(self.repo, self.config)
        self._restore_provider_if_needed()

    # --- public API -------------------------------------------------------

    def submit_job(
        self,
        *,
        team: str,
        gpus: int,
        estimated_duration_seconds: int,
        priority: str,
        idempotency_key: str,
        actual_duration_seconds: Optional[int] = None,
        recorded_outcome: Optional[str] = None,
        job_id: Optional[str] = None,
    ) -> Job:
        """Validate, idempotently create a QUEUED job, then try to schedule."""
        parsed = validate_job_request(
            team=team.strip(),
            gpus=gpus,
            estimated_duration_seconds=estimated_duration_seconds,
            priority=priority,
            idempotency_key=idempotency_key.strip(),
        )
        existing = self.repo.get_job_by_idempotency_key(idempotency_key.strip())
        if existing is not None:
            if payloads_match(
                existing,
                team=team.strip(),
                gpus=gpus,
                estimated_duration_seconds=estimated_duration_seconds,
                priority=parsed,
            ):
                return existing
            raise IdempotencyConflictError(existing.job_id)

        job = Job(
            job_id=job_id or str(uuid.uuid4()),
            team=team.strip(),
            requested_gpus=gpus,
            estimated_duration_seconds=estimated_duration_seconds,
            priority=parsed,
            status=JobStatus.QUEUED,
            submitted_at=self.clock.now,
            idempotency_key=idempotency_key.strip(),
            actual_duration_seconds=actual_duration_seconds,
            recorded_outcome=recorded_outcome,
        )
        self.repo.insert_job(job)
        self.schedule_pending()
        self._persist_provider()
        return self.repo.get_job(job.job_id) or job

    def get_job(self, job_id: str) -> Job:
        job = self.repo.get_job(job_id)
        if job is None:
            raise JobNotFoundError(job_id)
        return job

    def cancel_job(self, job_id: str) -> Job:
        job = self.get_job(job_id)
        if job.status.is_terminal:
            raise InvalidJobStateError(f"job {job_id} already {job.status.value}")
        now = self.clock.now

        if job.status == JobStatus.QUEUED:
            job.status = JobStatus.CANCELLED
            job.completed_at = now
            self.repo.update_job(job)
            self.repo.delete_reservation_for_job(job_id)
            self.schedule_pending()
            return job

        if job.status == JobStatus.RUNNING:
            self._stop_running_job(job, JobStatus.CANCELLED, now)
            self.schedule_pending()
            return job

        raise InvalidJobStateError(f"cannot cancel job in state {job.status}")

    def complete_job(
        self,
        job_id: str,
        *,
        outcome: str = "succeeded",
    ) -> Job:
        """Explicit completion (HTTP). Simulator also uses JOB_COMPLETED events."""
        job = self.get_job(job_id)
        if job.status != JobStatus.RUNNING:
            raise InvalidJobStateError(
                f"job {job_id} is {job.status.value}, expected RUNNING"
            )
        status = (
            JobStatus.SUCCEEDED
            if outcome == "succeeded"
            else JobStatus.FAILED
            if outcome == "failed"
            else JobStatus.CANCELLED
        )
        self._stop_running_job(job, status, self.clock.now)
        self.schedule_pending()
        return self.get_job(job_id)

    def list_queue(self) -> List[Job]:
        return list_queued(self.repo)

    def list_nodes(self) -> List[Node]:
        return self.repo.list_all_nodes()

    def advance_to(self, target_time: int) -> int:
        return self.engine.advance_to(target_time, self.handle_event)

    def step(self) -> bool:
        return self.engine.step(self.handle_event)

    def run_until_idle(self) -> int:
        return self.engine.run_until_idle(self.handle_event)

    def cost_report(self, start: int, end: int) -> CostReport:
        """Team infrastructure costs for a simulated time window."""
        return self.billing.cost_report(start, end)

    # --- event handling ---------------------------------------------------

    def handle_event(self, event: ScheduledEvent) -> None:
        handlers = {
            EventType.NODE_READY: self._on_node_ready,
            EventType.NODE_FAILED: self._on_node_failed,
            EventType.JOB_COMPLETED: self._on_job_completed,
            EventType.IDLE_TIMEOUT: self._on_idle_timeout,
            EventType.SCHEDULER_RETRY: self._on_scheduler_retry,
            EventType.JOB_SUBMITTED: lambda _e: self.schedule_pending(),
            EventType.JOB_CANCELLED: lambda _e: None,
        }
        handler = handlers.get(event.event_type)
        if handler is None:
            logger.warning("unhandled event type %s", event.event_type)
            return None
        handler(event)
        self._persist_provider()
        return None

    # --- scheduling -------------------------------------------------------

    def schedule_pending(self) -> None:
        """Try to place queued jobs; provision when needed; retry on capacity."""
        need_retry = False
        queued = self.policy.order_jobs(list_queued(self.repo), self.clock.now)
        ready = self.repo.list_ready_nodes()
        booting = [n for n in self.repo.list_live_nodes() if n.state == NodeState.BOOTING]

        for job in queued:
            # Placement first — a reservation must not block starting on a READY node.
            node = find_best_fit_node(
                self.repo,
                job,
                ready,
                isolation_mode=self.config.team_isolation_mode,
            )
            if node is not None:
                self._start_job_on_node(job, node)
                ready = self.repo.list_ready_nodes()
                continue

            reservation = self.repo.get_reservation_for_job(job.job_id)
            if reservation is not None:
                reserved_node = (
                    self.repo.get_node(reservation["node_id"])
                    if reservation["node_id"]
                    else None
                )
                if reserved_node is not None and reserved_node.state == NodeState.BOOTING:
                    continue
                # Stale reservation (failed/terminated/missing node).
                self.repo.delete_reservation_for_job(job.job_id)

            booting_fit = find_booting_node_for_job(
                self.repo,
                job,
                booting,
                isolation_mode=self.config.team_isolation_mode,
            )
            if booting_fit is not None:
                self.repo.insert_reservation(
                    reservation_id=str(uuid.uuid4()),
                    job_id=job.job_id,
                    node_type=booting_fit.node_type,
                    gpus=job.requested_gpus,
                    created_at=self.clock.now,
                    node_id=booting_fit.node_id,
                )
                continue

            launched = self._try_provision(job)
            if launched is True:
                booting = [
                    n for n in self.repo.list_live_nodes() if n.state == NodeState.BOOTING
                ]
            elif launched is False:
                need_retry = True
            # launched is None → cannot provision this job (e.g. too many GPUs)

        if need_retry:
            self._ensure_scheduler_retry(attempt=0)

    # --- internals --------------------------------------------------------

    def _try_provision(self, job: Job) -> Optional[bool]:
        """Return True if launch accepted, False if capacity/max blocked, None if impossible."""
        spec = choose_node_type(self.config, job.requested_gpus)
        if spec is None:
            logger.warning("no node type fits job %s gpus=%s", job.job_id, job.requested_gpus)
            return None
        try:
            launch = self.provider.try_launch(
                spec.name,
                self.clock.now,
                self.repo.count_live_nodes(),
            )
        except MaxNodesReached:
            return False
        except CapacityUnavailable:
            return False

        node = Node(
            node_id=launch.node_id,
            node_type=launch.node_type,
            gpu_capacity=launch.gpus,
            hourly_price=launch.hourly_price,
            state=NodeState.BOOTING,
            launched_at=launch.launched_at,
            # Pin team at launch so failed startups still have a billable owner.
            owner_team=job.team,
        )
        self.repo.insert_node(node)
        self.repo.insert_reservation(
            reservation_id=str(uuid.uuid4()),
            job_id=job.job_id,
            node_type=launch.node_type,
            gpus=job.requested_gpus,
            created_at=self.clock.now,
            node_id=launch.node_id,
        )
        event_type = (
            EventType.NODE_FAILED if launch.will_fail_startup else EventType.NODE_READY
        )
        self.engine.schedule(
            event_type,
            launch.outcome_at,
            {"node_id": launch.node_id},
            related_node_id=launch.node_id,
        )
        return True

    def _start_job_on_node(self, job: Job, node: Node) -> None:
        now = self.clock.now
        if free_gpus(self.repo, node) < job.requested_gpus:
            return
        if node.owner_team is None:
            node.owner_team = job.team
        elif node.owner_team != job.team:
            # Defense in depth — placement should have prevented this.
            return
        node.idle_since = None
        self.repo.update_node(node)

        job.status = JobStatus.RUNNING
        job.started_at = now
        self.repo.update_job(job)
        self.repo.delete_reservation_for_job(job.job_id)
        self.repo.insert_allocation(
            Allocation(
                allocation_id=str(uuid.uuid4()),
                job_id=job.job_id,
                node_id=node.node_id,
                gpus=job.requested_gpus,
                started_at=now,
            )
        )

        duration = (
            job.actual_duration_seconds
            if job.actual_duration_seconds is not None
            else job.estimated_duration_seconds
        )
        self.engine.schedule(
            EventType.JOB_COMPLETED,
            now + duration,
            {
                "job_id": job.job_id,
                "outcome": job.recorded_outcome or "succeeded",
            },
            related_job_id=job.job_id,
            related_node_id=node.node_id,
        )

    def _stop_running_job(self, job: Job, status: JobStatus, now: int) -> None:
        alloc = self.repo.get_allocation_for_job(job.job_id)
        node = None
        if alloc is not None and alloc.ended_at is None:
            self.repo.end_allocation(alloc.allocation_id, now)
            node = self.repo.get_node(alloc.node_id)

        job.status = status
        job.completed_at = now
        self.repo.update_job(job)

        if node is not None and node.state == NodeState.READY:
            if not self.repo.list_active_allocations_for_node(node.node_id):
                self._mark_node_idle(node, now)

    def _mark_node_idle(self, node: Node, now: int) -> None:
        node.idle_since = now
        self.repo.update_node(node)
        self.engine.schedule(
            EventType.IDLE_TIMEOUT,
            now + self.config.idle_timeout_seconds,
            {"node_id": node.node_id},
            related_node_id=node.node_id,
            idle_epoch=now,
        )

    def _on_node_ready(self, event: ScheduledEvent) -> None:
        node_id = event.related_node_id or event.payload.get("node_id")
        node = self.repo.get_node(node_id) if node_id else None
        if node is None or node.state != NodeState.BOOTING:
            return  # stale
        node.state = NodeState.READY
        node.ready_at = self.clock.now
        node.idle_since = None
        self.repo.update_node(node)
        self.schedule_pending()
        # If still unused after scheduling, arm the idle reaper.
        node = self.repo.get_node(node_id)
        if (
            node is not None
            and node.state == NodeState.READY
            and not self.repo.list_active_allocations_for_node(node.node_id)
        ):
            self._mark_node_idle(node, self.clock.now)

    def _on_node_failed(self, event: ScheduledEvent) -> None:
        node_id = event.related_node_id or event.payload.get("node_id")
        node = self.repo.get_node(node_id) if node_id else None
        if node is None or node.state != NodeState.BOOTING:
            return
        node.state = NodeState.FAILED
        node.terminated_at = self.clock.now
        self.repo.update_node(node)
        self.billing.record_closed_interval(node)
        self.repo.delete_reservations_for_node(node.node_id)
        self.schedule_pending()
        self._ensure_scheduler_retry(attempt=0)

    def _on_job_completed(self, event: ScheduledEvent) -> None:
        job_id = event.related_job_id or event.payload.get("job_id")
        if not job_id:
            return
        job = self.repo.get_job(job_id)
        if job is None or job.status != JobStatus.RUNNING:
            return  # stale (e.g. already cancelled)
        outcome = event.payload.get("outcome", "succeeded")
        status = {
            "succeeded": JobStatus.SUCCEEDED,
            "failed": JobStatus.FAILED,
            "cancelled": JobStatus.CANCELLED,
        }.get(outcome, JobStatus.SUCCEEDED)
        self._stop_running_job(job, status, self.clock.now)
        self.schedule_pending()

    def _on_idle_timeout(self, event: ScheduledEvent) -> None:
        node_id = event.related_node_id or event.payload.get("node_id")
        node = self.repo.get_node(node_id) if node_id else None
        if node is None or node.state != NodeState.READY:
            return
        # Stale if the node was reused (idle_since changed) or is busy again.
        if event.idle_epoch is None or node.idle_since != event.idle_epoch:
            return
        if self.repo.list_active_allocations_for_node(node.node_id):
            return
        node.state = NodeState.TERMINATED
        node.terminated_at = self.clock.now
        node.idle_since = None
        self.repo.update_node(node)
        self.billing.record_closed_interval(node)
        self.schedule_pending()

    def _on_scheduler_retry(self, event: ScheduledEvent) -> None:
        attempt = int(event.payload.get("attempt", 0))
        before_live = self.repo.count_live_nodes()
        before_queued = len(list_queued(self.repo))
        self.schedule_pending()
        after_queued = len(list_queued(self.repo))
        # Still have queued jobs and nothing new is booting → back off again.
        # Schedule directly: the current retry event is still PENDING in DB
        # until the engine marks it DONE after this handler returns.
        if after_queued > 0 and self.repo.count_live_nodes() == before_live:
            next_attempt = attempt + 1
            if next_attempt < self.config.retry_max_attempts:
                delay = min(
                    self.config.retry_max_seconds,
                    self.config.retry_base_seconds * (2 ** next_attempt),
                )
                self.engine.schedule(
                    EventType.SCHEDULER_RETRY,
                    self.clock.now + delay,
                    {"attempt": next_attempt},
                )
        elif after_queued > 0 and after_queued == before_queued:
            # Live count grew (boot in progress) but jobs still waiting — optional
            # follow-up is covered by NODE_READY → schedule_pending.
            pass

    def _ensure_scheduler_retry(self, *, attempt: int) -> None:
        if attempt >= self.config.retry_max_attempts:
            return
        if self.repo.has_pending_event_type(EventType.SCHEDULER_RETRY.value):
            return
        delay = min(
            self.config.retry_max_seconds,
            self.config.retry_base_seconds * (2 ** attempt),
        )
        self.engine.schedule(
            EventType.SCHEDULER_RETRY,
            self.clock.now + delay,
            {"attempt": attempt},
        )

    def _persist_provider(self) -> None:
        state = self.provider.export_state()
        rng_json, outages_json, next_seq = dumps_provider_state(state)
        self.repo.save_provider_state(rng_json, outages_json, next_seq)

    def _restore_provider_if_needed(self) -> None:
        rng_json, outages_json, next_seq = self.repo.load_provider_state()
        # Fresh DB stores '{}'; keep freshly generated provider, then persist.
        if rng_json and rng_json != "{}":
            self.provider.import_state(
                loads_provider_state(rng_json, outages_json, next_seq)
            )
        else:
            self._persist_provider()
