"""Discrete-event simulation engine backed by heapq + SQLite.

The engine advances the simulated clock to the next event timestamp.
It does not interpret domain meaning; a handler callback does that.
"""

from __future__ import annotations

import heapq
import logging
import uuid
from typing import Callable, Dict, List, Optional

from app.simulation.clock import SimulatedClock
from app.simulation.events import EventStatus, EventType, ScheduledEvent
from app.storage.repository import Repository

logger = logging.getLogger(__name__)

# Handler may schedule follow-up work by returning new events, or mutate
# state and call engine.schedule itself. Returning a list is optional.
EventHandler = Callable[[ScheduledEvent], Optional[List[ScheduledEvent]]]


class SimulationEngine:
    """Process pending events in chronological order."""

    def __init__(self, clock: SimulatedClock, repo: Repository) -> None:
        self.clock = clock
        self.repo = repo
        self._heap: List[ScheduledEvent] = []
        self._by_id: Dict[str, ScheduledEvent] = {}
        self.reload_from_db()

    def reload_from_db(self) -> None:
        """Rebuild the in-memory heap from PENDING rows (restart-safe)."""
        self._heap.clear()
        self._by_id.clear()
        self.clock.reload()
        for event in self.repo.list_pending_events():
            heapq.heappush(self._heap, event)
            self._by_id[event.event_id] = event

    def schedule(
        self,
        event_type: EventType,
        execute_at: int,
        payload: Optional[dict] = None,
        *,
        related_job_id: Optional[str] = None,
        related_node_id: Optional[str] = None,
        idle_epoch: Optional[int] = None,
        event_id: Optional[str] = None,
    ) -> ScheduledEvent:
        """Enqueue a future event and persist it as PENDING."""
        if execute_at < self.clock.now:
            raise ValueError(
                f"cannot schedule event in the past "
                f"(execute_at={execute_at}, now={self.clock.now})"
            )
        event = ScheduledEvent(
            execute_at=execute_at,
            sequence_no=self.clock.allocate_sequence(),
            event_type=event_type,
            event_id=event_id or str(uuid.uuid4()),
            payload=dict(payload or {}),
            related_job_id=related_job_id,
            related_node_id=related_node_id,
            idle_epoch=idle_epoch,
        )
        self.repo.insert_event(event)
        self.clock.persist()
        heapq.heappush(self._heap, event)
        self._by_id[event.event_id] = event
        return event

    def peek(self) -> Optional[ScheduledEvent]:
        self._discard_non_pending()
        return self._heap[0] if self._heap else None

    def pending_count(self) -> int:
        self._discard_non_pending()
        return len(self._heap)

    def cancel_event(self, event_id: str) -> None:
        event = self._by_id.get(event_id)
        if event is None or event.status != EventStatus.PENDING:
            return
        event.status = EventStatus.CANCELLED
        self.repo.update_event_status(event_id, EventStatus.CANCELLED)

    def step(self, handler: EventHandler) -> bool:
        """Process the next pending event. Returns False if none remain."""
        self._discard_non_pending()
        if not self._heap:
            return False

        event = heapq.heappop(self._heap)
        if event.status != EventStatus.PENDING:
            return True

        self.clock.advance_to(event.execute_at)
        logger.debug(
            "event %s type=%s at=%s",
            event.event_id,
            event.event_type.value,
            event.execute_at,
        )

        follow_ups = handler(event) or []
        event.status = EventStatus.DONE
        self.repo.update_event_status(event.event_id, EventStatus.DONE)
        self.clock.persist()

        for follow in follow_ups:
            # Follow-ups created outside schedule() must still be persisted.
            if follow.event_id not in self._by_id:
                self.repo.insert_event(follow)
                heapq.heappush(self._heap, follow)
                self._by_id[follow.event_id] = follow
        return True

    def advance_to(self, target_time: int, handler: EventHandler) -> int:
        """Process all events with execute_at <= target_time, then set clock."""
        if target_time < self.clock.now:
            raise ValueError("cannot advance to a past timestamp")
        processed = 0
        while True:
            nxt = self.peek()
            if nxt is None or nxt.execute_at > target_time:
                break
            self.step(handler)
            processed += 1
        self.clock.advance_to(target_time)
        self.clock.persist()
        return processed

    def run_until_idle(self, handler: EventHandler, *, limit: int = 100_000) -> int:
        """Drain the event queue. ``limit`` guards against infinite loops."""
        processed = 0
        while self.step(handler):
            processed += 1
            if processed > limit:
                raise RuntimeError(
                    f"event loop exceeded {limit} steps; possible infinite retry"
                )
        return processed

    def _discard_non_pending(self) -> None:
        while self._heap and self._heap[0].status != EventStatus.PENDING:
            heapq.heappop(self._heap)
