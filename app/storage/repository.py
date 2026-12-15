"""Persistence operations for jobs, nodes, allocations, and clock state.

The repository maps between domain dataclasses and SQLite rows.
Business rules live in the broker service, not here.
"""

from __future__ import annotations

import sqlite3
from typing import List, Optional

from app.broker.models import Allocation, Job, JobStatus, Node, NodeState, Priority
from app.storage.database import Database


def _job_from_row(row: sqlite3.Row) -> Job:
    return Job(
        job_id=row["job_id"],
        team=row["team"],
        requested_gpus=row["requested_gpus"],
        estimated_duration_seconds=row["estimated_duration_seconds"],
        priority=Priority(row["priority"]),
        status=JobStatus(row["status"]),
        submitted_at=row["submitted_at"],
        idempotency_key=row["idempotency_key"],
        started_at=row["started_at"],
        completed_at=row["completed_at"],
        actual_duration_seconds=row["actual_duration_seconds"],
        recorded_outcome=row["recorded_outcome"],
    )


def _node_from_row(row: sqlite3.Row) -> Node:
    return Node(
        node_id=row["node_id"],
        node_type=row["node_type"],
        gpu_capacity=row["gpu_capacity"],
        hourly_price=row["hourly_price"],
        state=NodeState(row["state"]),
        launched_at=row["launched_at"],
        ready_at=row["ready_at"],
        terminated_at=row["terminated_at"],
        idle_since=row["idle_since"],
        owner_team=row["owner_team"],
    )


def _allocation_from_row(row: sqlite3.Row) -> Allocation:
    return Allocation(
        allocation_id=row["allocation_id"],
        job_id=row["job_id"],
        node_id=row["node_id"],
        gpus=row["gpus"],
        started_at=row["started_at"],
        ended_at=row["ended_at"],
    )


class Repository:
    """CRUD helpers bound to a Database instance."""

    def __init__(self, db: Database) -> None:
        self.db = db

    # --- simulation clock -------------------------------------------------

    def get_clock(self) -> tuple[int, int]:
        row = self.db.fetchone(
            "SELECT sim_time, next_sequence_no FROM simulation_state WHERE id = 1"
        )
        assert row is not None
        return int(row["sim_time"]), int(row["next_sequence_no"])

    def set_clock(self, sim_time: int, next_sequence_no: int) -> None:
        self.db.execute(
            "UPDATE simulation_state SET sim_time = ?, next_sequence_no = ? WHERE id = 1",
            (sim_time, next_sequence_no),
        )

    # --- jobs -------------------------------------------------------------

    def insert_job(self, job: Job) -> None:
        self.db.execute(
            """
            INSERT INTO jobs (
                job_id, team, requested_gpus, estimated_duration_seconds,
                priority, status, submitted_at, started_at, completed_at,
                idempotency_key, actual_duration_seconds, recorded_outcome
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                job.job_id,
                job.team,
                job.requested_gpus,
                job.estimated_duration_seconds,
                job.priority.value,
                job.status.value,
                job.submitted_at,
                job.started_at,
                job.completed_at,
                job.idempotency_key,
                job.actual_duration_seconds,
                job.recorded_outcome,
            ),
        )

    def get_job(self, job_id: str) -> Optional[Job]:
        row = self.db.fetchone("SELECT * FROM jobs WHERE job_id = ?", (job_id,))
        return _job_from_row(row) if row else None

    def get_job_by_idempotency_key(self, key: str) -> Optional[Job]:
        row = self.db.fetchone(
            "SELECT * FROM jobs WHERE idempotency_key = ?", (key,)
        )
        return _job_from_row(row) if row else None

    def update_job(self, job: Job) -> None:
        self.db.execute(
            """
            UPDATE jobs SET
                status = ?, started_at = ?, completed_at = ?,
                actual_duration_seconds = ?, recorded_outcome = ?
            WHERE job_id = ?
            """,
            (
                job.status.value,
                job.started_at,
                job.completed_at,
                job.actual_duration_seconds,
                job.recorded_outcome,
                job.job_id,
            ),
        )

    def list_jobs_by_status(self, status: JobStatus) -> List[Job]:
        rows = self.db.fetchall(
            "SELECT * FROM jobs WHERE status = ? ORDER BY submitted_at, job_id",
            (status.value,),
        )
        return [_job_from_row(r) for r in rows]

    def list_all_jobs(self) -> List[Job]:
        rows = self.db.fetchall("SELECT * FROM jobs ORDER BY submitted_at, job_id")
        return [_job_from_row(r) for r in rows]

    # --- nodes ------------------------------------------------------------

    def insert_node(self, node: Node) -> None:
        self.db.execute(
            """
            INSERT INTO nodes (
                node_id, node_type, gpu_capacity, hourly_price, state,
                launched_at, ready_at, terminated_at, idle_since, owner_team
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                node.node_id,
                node.node_type,
                node.gpu_capacity,
                node.hourly_price,
                node.state.value,
                node.launched_at,
                node.ready_at,
                node.terminated_at,
                node.idle_since,
                node.owner_team,
            ),
        )

    def get_node(self, node_id: str) -> Optional[Node]:
        row = self.db.fetchone("SELECT * FROM nodes WHERE node_id = ?", (node_id,))
        return _node_from_row(row) if row else None

    def update_node(self, node: Node) -> None:
        self.db.execute(
            """
            UPDATE nodes SET
                state = ?, ready_at = ?, terminated_at = ?,
                idle_since = ?, owner_team = ?
            WHERE node_id = ?
            """,
            (
                node.state.value,
                node.ready_at,
                node.terminated_at,
                node.idle_since,
                node.owner_team,
                node.node_id,
            ),
        )

    def list_live_nodes(self) -> List[Node]:
        rows = self.db.fetchall(
            "SELECT * FROM nodes WHERE state IN ('BOOTING', 'READY') ORDER BY node_id"
        )
        return [_node_from_row(r) for r in rows]

    def list_ready_nodes(self) -> List[Node]:
        rows = self.db.fetchall(
            "SELECT * FROM nodes WHERE state = 'READY' ORDER BY node_id"
        )
        return [_node_from_row(r) for r in rows]

    def list_all_nodes(self) -> List[Node]:
        rows = self.db.fetchall("SELECT * FROM nodes ORDER BY launched_at, node_id")
        return [_node_from_row(r) for r in rows]

    def count_live_nodes(self) -> int:
        row = self.db.fetchone(
            "SELECT COUNT(*) AS c FROM nodes WHERE state IN ('BOOTING', 'READY')"
        )
        return int(row["c"]) if row else 0

    # --- allocations ------------------------------------------------------

    def insert_allocation(self, allocation: Allocation) -> None:
        self.db.execute(
            """
            INSERT INTO allocations (
                allocation_id, job_id, node_id, gpus, started_at, ended_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                allocation.allocation_id,
                allocation.job_id,
                allocation.node_id,
                allocation.gpus,
                allocation.started_at,
                allocation.ended_at,
            ),
        )

    def get_allocation_for_job(self, job_id: str) -> Optional[Allocation]:
        row = self.db.fetchone(
            "SELECT * FROM allocations WHERE job_id = ?", (job_id,)
        )
        return _allocation_from_row(row) if row else None

    def list_active_allocations_for_node(self, node_id: str) -> List[Allocation]:
        rows = self.db.fetchall(
            """
            SELECT * FROM allocations
            WHERE node_id = ? AND ended_at IS NULL
            ORDER BY started_at, allocation_id
            """,
            (node_id,),
        )
        return [_allocation_from_row(r) for r in rows]

    def end_allocation(self, allocation_id: str, ended_at: int) -> None:
        self.db.execute(
            "UPDATE allocations SET ended_at = ? WHERE allocation_id = ?",
            (ended_at, allocation_id),
        )

    def allocated_gpus_on_node(self, node_id: str) -> int:
        row = self.db.fetchone(
            """
            SELECT COALESCE(SUM(gpus), 0) AS used
            FROM allocations
            WHERE node_id = ? AND ended_at IS NULL
            """,
            (node_id,),
        )
        return int(row["used"]) if row else 0
