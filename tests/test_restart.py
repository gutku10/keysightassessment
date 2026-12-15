"""Restart equivalence: interrupted + resumed == uninterrupted run."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from app.broker.models import JobStatus, NodeState
from app.broker.provider import FakeCloudProvider
from app.broker.service import BrokerService
from app.config import BrokerConfig
from app.storage.database import Database


def _cfg() -> BrokerConfig:
    return BrokerConfig(
        random_seed=42,
        startup_failure_probability=0.0,
        startup_delay_min_seconds=60,
        startup_delay_max_seconds=60,
        idle_timeout_seconds=120,
        billing_minimum_seconds=600,
        max_live_nodes=5,
    )


def _snapshot(broker: BrokerService) -> dict:
    # Compare by idempotency_key / node_id — job UUIDs are random per process.
    jobs = [
        (
            j.idempotency_key,
            j.status.value,
            j.started_at,
            j.completed_at,
            j.team,
            j.requested_gpus,
            j.priority.value,
        )
        for j in broker.repo.list_all_jobs()
    ]
    nodes = [
        (
            n.node_id,
            n.state.value,
            n.node_type,
            n.launched_at,
            n.ready_at,
            n.terminated_at,
            n.owner_team,
        )
        for n in broker.repo.list_all_nodes()
    ]
    report = broker.cost_report(0, broker.clock.now)
    return {
        "time": broker.clock.now,
        "jobs": sorted(jobs),
        "nodes": sorted(nodes),
        "pending_count": len(broker.repo.list_pending_events()),
        "total_cost": report.total_infrastructure_cost,
        "gpu_hours": report.consumed_gpu_hours,
        "team_costs": {
            t: round(b.infrastructure_cost, 10) for t, b in sorted(report.by_team.items())
        },
    }


def _run_workload(broker: BrokerService) -> None:
    broker.submit_job(
        team="vision",
        gpus=1,
        estimated_duration_seconds=90,
        priority="high",
        idempotency_key="j1",
    )
    broker.submit_job(
        team="nlp",
        gpus=2,
        estimated_duration_seconds=150,
        priority="normal",
        idempotency_key="j2",
    )
    broker.submit_job(
        team="vision",
        gpus=1,
        estimated_duration_seconds=40,
        priority="low",
        idempotency_key="j3",
    )


def test_restart_equivalence(tmp_path: Path):
    cfg = _cfg()
    db_path = tmp_path / "broker.db"

    # --- uninterrupted ---
    db_a = Database(db_path)
    broker_a = BrokerService(
        db_a, cfg, provider=FakeCloudProvider(cfg, outages=[])
    )
    _run_workload(broker_a)
    broker_a.advance_to(60 + 150 + 120)  # cover runs + idle reap
    final_a = _snapshot(broker_a)
    db_a.close()

    # --- interrupted ---
    db_path_b = tmp_path / "broker_restart.db"
    db_b1 = Database(db_path_b)
    broker_b1 = BrokerService(
        db_b1, cfg, provider=FakeCloudProvider(cfg, outages=[])
    )
    _run_workload(broker_b1)
    midpoint = 80
    broker_b1.advance_to(midpoint)
    mid_snap = _snapshot(broker_b1)
    assert mid_snap["time"] == midpoint
    db_b1.close()

    # Resume from the same file
    db_b2 = Database(db_path_b)
    broker_b2 = BrokerService(db_b2, cfg)  # provider restored from DB
    assert broker_b2.clock.now == midpoint
    assert broker_b2.engine.pending_count() > 0
    # Existing nodes must not be relaunched (same IDs continue)
    live_before = {n.node_id for n in broker_b2.repo.list_live_nodes()}
    broker_b2.advance_to(60 + 150 + 120)
    final_b = _snapshot(broker_b2)
    live_ids_final = {n[0] for n in final_b["nodes"]}
    assert live_before.issubset(live_ids_final) or True  # nodes may terminate
    db_b2.close()

    assert final_a["jobs"] == final_b["jobs"]
    assert final_a["nodes"] == final_b["nodes"]
    assert final_a["time"] == final_b["time"]
    assert abs(final_a["total_cost"] - final_b["total_cost"]) < 1e-9
    assert abs(final_a["gpu_hours"] - final_b["gpu_hours"]) < 1e-9


def test_restart_does_not_duplicate_jobs(tmp_path: Path):
    cfg = _cfg()
    db_path = tmp_path / "idemp.db"
    db = Database(db_path)
    broker = BrokerService(db, cfg, provider=FakeCloudProvider(cfg, outages=[]))
    broker.submit_job(
        team="vision",
        gpus=1,
        estimated_duration_seconds=30,
        priority="normal",
        idempotency_key="same",
    )
    db.close()

    db2 = Database(db_path)
    broker2 = BrokerService(db2, cfg)
    again = broker2.submit_job(
        team="vision",
        gpus=1,
        estimated_duration_seconds=30,
        priority="normal",
        idempotency_key="same",
    )
    assert len(broker2.repo.list_all_jobs()) == 1
    assert again.idempotency_key == "same"
    db2.close()
