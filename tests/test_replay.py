"""Trace loading and deterministic replay smoke tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.broker.policies import PriorityFifoPolicy, TeamRoundRobinPolicy
from app.broker.models import Job, JobStatus, Priority
from app.config import BrokerConfig
from app.simulation.replay import load_trace, replay_trace, wait_percentiles

DATA = Path(__file__).resolve().parents[1] / "data"


def test_load_trace_rejects_invalid_gpus_and_sorts():
    records = load_trace(DATA / "01a_trace.csv")
    assert len(records) == 494
    rejected = [r for r in records if r.rejected]
    assert len(rejected) == 2
    assert {r.gpus for r in rejected} == {3, 16}
    # Sorted by UTC time.
    accepted = [r for r in records if not r.rejected]
    times = [r.submitted_at_utc for r in accepted]
    assert times == sorted(times)


def test_wait_percentiles():
    stats = wait_percentiles([10, 20, 30, 40, 50])
    assert stats["n"] == 5
    assert stats["p50"] == pytest.approx(30)


def test_team_round_robin_orders_across_teams():
    jobs = [
        Job("a", "vision", 1, 60, Priority.HIGH, JobStatus.QUEUED, 0, "k1"),
        Job("b", "vision", 1, 60, Priority.HIGH, JobStatus.QUEUED, 1, "k2"),
        Job("c", "nlp", 1, 60, Priority.LOW, JobStatus.QUEUED, 2, "k3"),
    ]
    ordered = TeamRoundRobinPolicy().order_jobs(jobs, 0)
    assert [j.job_id for j in ordered] == ["a", "c", "b"]


def test_tiny_synthetic_replay_terminates():
    from datetime import datetime, timezone

    from app.simulation.replay import TraceRecord

    records = [
        TraceRecord(
            file_index=0,
            submitted_at_utc=datetime(2025, 1, 1, tzinfo=timezone.utc),
            team="vision",
            gpus=1,
            estimated_minutes=5,
            actual_minutes=2,
            priority="normal",
            outcome="succeeded",
        ),
        TraceRecord(
            file_index=1,
            submitted_at_utc=datetime(2025, 1, 1, 0, 1, tzinfo=timezone.utc),
            team="nlp",
            gpus=1,
            estimated_minutes=5,
            actual_minutes=1,
            priority="high",
            outcome="failed",
        ),
    ]
    cfg = BrokerConfig(
        random_seed=1,
        startup_failure_probability=0.0,
        startup_delay_min_seconds=60,
        startup_delay_max_seconds=60,
        idle_timeout_seconds=60,
    )
    from app.broker.provider import FakeCloudProvider

    report = replay_trace(
        records,
        config=cfg,
        policy=PriorityFifoPolicy(),
        policy_name="priority_fifo",
        provider=FakeCloudProvider(cfg, outages=[]),
    )
    assert report.accepted_jobs == 2
    assert report.rejected_jobs == 0
    assert report.never_started == 0
    assert report.terminal_counts.get("SUCCEEDED", 0) == 1
    assert report.terminal_counts.get("FAILED", 0) == 1
    assert report.total_infrastructure_cost > 0
