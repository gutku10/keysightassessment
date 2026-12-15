"""Deterministic tests for the simulated clock and event engine."""

from __future__ import annotations

import pytest

from app.simulation.clock import SimulatedClock
from app.simulation.engine import SimulationEngine
from app.simulation.events import EventStatus, EventType
from app.storage.database import Database
from app.storage.repository import Repository


@pytest.fixture
def engine(db: Database, repo: Repository):
    clock = SimulatedClock(repo)
    return SimulationEngine(clock, repo)


def test_clock_starts_at_zero(repo: Repository):
    clock = SimulatedClock(repo)
    assert clock.now == 0


def test_clock_rejects_backward_move(repo: Repository):
    clock = SimulatedClock(repo)
    clock.advance_to(100)
    with pytest.raises(ValueError, match="backward"):
        clock.advance_to(50)


def test_events_process_in_time_order(engine: SimulationEngine):
    seen = []

    def handler(event):
        seen.append((event.execute_at, event.payload["name"]))
        return None

    engine.schedule(EventType.JOB_SUBMITTED, 30, {"name": "b"})
    engine.schedule(EventType.JOB_SUBMITTED, 10, {"name": "a"})
    engine.schedule(EventType.JOB_SUBMITTED, 20, {"name": "c"})
    engine.run_until_idle(handler)

    assert seen == [(10, "a"), (20, "c"), (30, "b")]
    assert engine.clock.now == 30


def test_same_timestamp_uses_sequence_number(engine: SimulationEngine):
    seen = []

    def handler(event):
        seen.append(event.payload["name"])
        return None

    engine.schedule(EventType.NODE_READY, 50, {"name": "first"})
    engine.schedule(EventType.NODE_READY, 50, {"name": "second"})
    engine.run_until_idle(handler)
    assert seen == ["first", "second"]


def test_advance_to_processes_due_events_only(engine: SimulationEngine):
    seen = []

    def handler(event):
        seen.append(event.payload["name"])
        return None

    engine.schedule(EventType.JOB_COMPLETED, 100, {"name": "early"})
    engine.schedule(EventType.JOB_COMPLETED, 200, {"name": "late"})
    processed = engine.advance_to(150, handler)

    assert processed == 1
    assert seen == ["early"]
    assert engine.clock.now == 150
    assert engine.pending_count() == 1


def test_cancel_skips_event(engine: SimulationEngine):
    seen = []

    def handler(event):
        seen.append(event.event_id)
        return None

    e1 = engine.schedule(EventType.IDLE_TIMEOUT, 10, {"x": 1})
    e2 = engine.schedule(EventType.IDLE_TIMEOUT, 20, {"x": 2})
    engine.cancel_event(e1.event_id)
    engine.run_until_idle(handler)
    assert seen == [e2.event_id]


def test_engine_reload_restores_pending_events(db: Database, repo: Repository):
    clock = SimulatedClock(repo)
    engine = SimulationEngine(clock, repo)
    engine.schedule(EventType.SCHEDULER_RETRY, 77, {"attempt": 1})
    engine.clock.advance_to(10)
    engine.clock.persist()

    # Simulate restart: new engine on same DB
    clock2 = SimulatedClock(repo)
    engine2 = SimulationEngine(clock2, repo)
    assert engine2.clock.now == 10
    nxt = engine2.peek()
    assert nxt is not None
    assert nxt.execute_at == 77
    assert nxt.payload["attempt"] == 1


def test_handler_follow_ups_are_processed(engine: SimulationEngine):
    seen = []

    def handler(event):
        seen.append(event.event_type)
        if event.event_type == EventType.JOB_SUBMITTED:
            # Schedule follow-up via engine.schedule for proper sequencing
            engine.schedule(
                EventType.JOB_COMPLETED,
                engine.clock.now + 5,
                {"from": "follow"},
            )
        return None

    engine.schedule(EventType.JOB_SUBMITTED, 1, {})
    engine.run_until_idle(handler)
    assert seen == [EventType.JOB_SUBMITTED, EventType.JOB_COMPLETED]
    assert engine.clock.now == 6


def test_processed_events_marked_done(engine: SimulationEngine, repo: Repository):
    def handler(event):
        return None

    ev = engine.schedule(EventType.NODE_FAILED, 5, {})
    engine.run_until_idle(handler)
    pending = repo.list_pending_events()
    assert pending == []
    row = repo.db.fetchone(
        "SELECT status FROM events WHERE event_id = ?", (ev.event_id,)
    )
    assert row["status"] == EventStatus.DONE.value
