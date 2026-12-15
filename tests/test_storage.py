"""Persistence tests for schema, jobs, nodes, and allocations."""

from __future__ import annotations

import sqlite3

import pytest

from app.broker.models import (
    Allocation,
    Job,
    JobStatus,
    Node,
    NodeState,
    Priority,
)
from app.config import BrokerConfig
from app.storage.database import Database
from app.storage.repository import Repository


def _queued_job(job_id: str = "j1", key: str = "k1") -> Job:
    return Job(
        job_id=job_id,
        team="nlp",
        requested_gpus=2,
        estimated_duration_seconds=900,
        priority=Priority.NORMAL,
        status=JobStatus.QUEUED,
        submitted_at=100,
        idempotency_key=key,
    )


def test_schema_initializes_clock(db: Database, repo: Repository):
    current, seq = repo.get_clock()
    assert current == 0
    assert seq == 1


def test_insert_and_get_job(repo: Repository):
    job = _queued_job()
    repo.insert_job(job)
    loaded = repo.get_job("j1")
    assert loaded is not None
    assert loaded.team == "nlp"
    assert loaded.priority == Priority.NORMAL
    assert loaded.status == JobStatus.QUEUED


def test_idempotency_key_uniqueness(repo: Repository, db: Database):
    repo.insert_job(_queued_job(job_id="j1", key="same-key"))
    with pytest.raises(sqlite3.IntegrityError):
        with db.transaction():
            repo.insert_job(_queued_job(job_id="j2", key="same-key"))


def test_get_job_by_idempotency_key(repo: Repository):
    repo.insert_job(_queued_job(key="client-abc"))
    found = repo.get_job_by_idempotency_key("client-abc")
    assert found is not None
    assert found.job_id == "j1"
    assert repo.get_job_by_idempotency_key("missing") is None


def test_update_job_status(repo: Repository):
    job = _queued_job()
    repo.insert_job(job)
    job.status = JobStatus.RUNNING
    job.started_at = 200
    repo.update_job(job)
    loaded = repo.get_job("j1")
    assert loaded is not None
    assert loaded.status == JobStatus.RUNNING
    assert loaded.started_at == 200


def test_node_and_allocation_gpu_accounting(repo: Repository):
    node = Node(
        node_id="n1",
        node_type="gpu-m",
        gpu_capacity=4,
        hourly_price=4.50,
        state=NodeState.READY,
        launched_at=50,
        ready_at=300,
        owner_team="nlp",
    )
    repo.insert_node(node)
    repo.insert_job(_queued_job(job_id="j1", key="k1"))
    repo.insert_job(_queued_job(job_id="j2", key="k2"))

    repo.insert_allocation(
        Allocation(
            allocation_id="a1",
            job_id="j1",
            node_id="n1",
            gpus=2,
            started_at=400,
        )
    )
    assert repo.allocated_gpus_on_node("n1") == 2

    repo.insert_allocation(
        Allocation(
            allocation_id="a2",
            job_id="j2",
            node_id="n1",
            gpus=1,
            started_at=410,
        )
    )
    assert repo.allocated_gpus_on_node("n1") == 3

    repo.end_allocation("a1", ended_at=500)
    assert repo.allocated_gpus_on_node("n1") == 1
    assert len(repo.list_active_allocations_for_node("n1")) == 1


def test_live_node_count(repo: Repository):
    for i, state in enumerate(
        [NodeState.BOOTING, NodeState.READY, NodeState.FAILED, NodeState.TERMINATED]
    ):
        repo.insert_node(
            Node(
                node_id=f"n{i}",
                node_type="gpu-s",
                gpu_capacity=1,
                hourly_price=1.0,
                state=state,
                launched_at=i,
            )
        )
    assert repo.count_live_nodes() == 2
    assert len(repo.list_ready_nodes()) == 1


def test_transaction_rollback_on_error(db: Database, repo: Repository):
    try:
        with db.transaction():
            repo.insert_job(_queued_job(job_id="j1", key="k1"))
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    assert repo.get_job("j1") is None


def test_clock_update(repo: Repository):
    repo.set_clock(3600, 42)
    assert repo.get_clock() == (3600, 42)


def test_config_smallest_node_for_gpus(config: BrokerConfig):
    assert config.smallest_node_for_gpus(1).name == "gpu-s"
    assert config.smallest_node_for_gpus(2).name == "gpu-m"
    assert config.smallest_node_for_gpus(4).name == "gpu-m"
    assert config.smallest_node_for_gpus(8).name == "gpu-l"
    assert config.smallest_node_for_gpus(16) is None


def test_foreign_key_allocation_requires_job(repo: Repository, db: Database):
    repo.insert_node(
        Node(
            node_id="n1",
            node_type="gpu-s",
            gpu_capacity=1,
            hourly_price=1.0,
            state=NodeState.READY,
            launched_at=0,
        )
    )
    with pytest.raises(sqlite3.IntegrityError):
        with db.transaction():
            repo.insert_allocation(
                Allocation(
                    allocation_id="a1",
                    job_id="missing-job",
                    node_id="n1",
                    gpus=1,
                    started_at=10,
                )
            )
