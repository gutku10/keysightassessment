"""Billing: minimum charge, startup/idle costs, team reconciliation."""

from __future__ import annotations

import pytest

from app.broker.billing import node_billed_seconds, node_cost_as_of, node_cost_in_window
from app.broker.models import JobStatus, Node, NodeState
from app.broker.provider import FakeCloudProvider
from app.broker.service import BrokerService
from app.config import BrokerConfig
from app.storage.database import Database


@pytest.fixture
def cfg() -> BrokerConfig:
    return BrokerConfig(
        random_seed=1,
        startup_failure_probability=0.0,
        startup_delay_min_seconds=60,
        startup_delay_max_seconds=60,
        idle_timeout_seconds=300,
        billing_minimum_seconds=600,
    )


def _node(**kwargs) -> Node:
    base = dict(
        node_id="n-1",
        node_type="gpu-s",
        gpu_capacity=1,
        hourly_price=1.0,
        state=NodeState.TERMINATED,
        launched_at=0,
        ready_at=60,
        terminated_at=100,
        owner_team="vision",
    )
    base.update(kwargs)
    return Node(**base)


def test_minimum_billing_seconds():
    node = _node(terminated_at=100)  # lived 100s < 600
    assert node_billed_seconds(node, 100, 600) == 600
    assert abs(node_cost_as_of(node, 100, 600) - (600 / 3600.0)) < 1e-12


def test_billing_uses_actual_lifetime_when_above_minimum():
    node = _node(terminated_at=1200)
    assert node_billed_seconds(node, 1200, 600) == 1200
    assert abs(node_cost_as_of(node, 1200, 600) - (1200 / 3600.0)) < 1e-12


def test_window_difference_reconciles():
    node = _node(terminated_at=1200, hourly_price=4.5)
    c0 = node_cost_in_window(node, 0, 600, 600)
    c1 = node_cost_in_window(node, 600, 1200, 600)
    total = node_cost_as_of(node, 1200, 600)
    assert abs((c0 + c1) - total) < 1e-12


def test_team_costs_sum_to_total(db: Database, cfg: BrokerConfig):
    broker = BrokerService(db, cfg, provider=FakeCloudProvider(cfg, outages=[]))
    broker.submit_job(
        team="vision",
        gpus=1,
        estimated_duration_seconds=100,
        priority="normal",
        idempotency_key="v1",
    )
    broker.submit_job(
        team="nlp",
        gpus=1,
        estimated_duration_seconds=100,
        priority="normal",
        idempotency_key="n1",
    )
    # Boot + run + idle timeout terminate
    broker.advance_to(60 + 100 + 300)

    report = broker.cost_report(0, broker.clock.now)
    team_sum = sum(b.infrastructure_cost for b in report.by_team.values())
    assert abs(team_sum - report.total_infrastructure_cost) < 1e-9
    assert report.total_infrastructure_cost > 0
    assert "vision" in report.by_team
    assert "nlp" in report.by_team


def test_startup_and_idle_included_in_cost(db: Database, cfg: BrokerConfig):
    broker = BrokerService(db, cfg, provider=FakeCloudProvider(cfg, outages=[]))
    broker.submit_job(
        team="speech",
        gpus=1,
        estimated_duration_seconds=10,
        priority="normal",
        idempotency_key="s1",
    )
    # ready at 60, done at 70, terminate at 370
    broker.advance_to(370)
    node = broker.repo.list_all_nodes()[0]
    assert node.state == NodeState.TERMINATED
    # lifetime 370s < 600 → minimum billing
    report = broker.cost_report(0, 370)
    expected = 600 * 1.0 / 3600.0
    assert abs(report.total_infrastructure_cost - expected) < 1e-9
    assert report.idle_cost > 0


def test_failed_startup_is_billed(db: Database, cfg: BrokerConfig):
    cfg = BrokerConfig(
        random_seed=1,
        startup_failure_probability=1.0,
        startup_failure_timeout_seconds=900,
        startup_delay_min_seconds=60,
        startup_delay_max_seconds=60,
        billing_minimum_seconds=600,
        idle_timeout_seconds=10_000,
        max_live_nodes=1,
        retry_max_attempts=0,
    )
    broker = BrokerService(db, cfg, provider=FakeCloudProvider(cfg, outages=[]))
    job = broker.submit_job(
        team="forecast",
        gpus=1,
        estimated_duration_seconds=30,
        priority="normal",
        idempotency_key="f1",
    )
    broker.advance_to(900)
    node = broker.repo.get_node("n-1")
    assert node is not None
    assert node.state == NodeState.FAILED
    # Stop further provisioning attempts for a stable report.
    if broker.get_job(job.job_id).status == JobStatus.QUEUED:
        broker.cancel_job(job.job_id)

    expected = 900 * 1.0 / 3600.0
    assert abs(node_cost_as_of(node, 900, 600) - expected) < 1e-9
    report = broker.cost_report(0, 900)
    assert report.by_team["forecast"].infrastructure_cost >= expected - 1e-9
    assert any(row["node_id"] == "n-1" for row in broker.repo.list_billing_intervals())


def test_consumed_gpu_hours(db: Database, cfg: BrokerConfig):
    broker = BrokerService(db, cfg, provider=FakeCloudProvider(cfg, outages=[]))
    broker.submit_job(
        team="vision",
        gpus=2,
        estimated_duration_seconds=3600,
        priority="normal",
        idempotency_key="g1",
    )
    broker.advance_to(60 + 3600)
    report = broker.cost_report(0, broker.clock.now)
    # 2 GPUs * 3600s / 3600 = 2.0 GPU-hours
    assert abs(report.consumed_gpu_hours - 2.0) < 1e-9
