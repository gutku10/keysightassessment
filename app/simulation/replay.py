"""Workload trace loading and discrete-event replay.

Uses the same BrokerService as the HTTP API. Only this layer may use
actual_minutes / outcome from the CSV; the scheduler never sees them.
"""

from __future__ import annotations

import csv
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

from app.broker.models import JobStatus
from app.broker.policies import PriorityFifoPolicy, SchedulingPolicy
from app.broker.provider import FakeCloudProvider
from app.broker.service import BrokerService
from app.config import ALLOWED_GPU_COUNTS, BrokerConfig
from app.storage.database import Database

DEFAULT_TRACE_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "01a_trace.csv"
)


@dataclass
class TraceRecord:
    file_index: int
    submitted_at_utc: datetime
    team: str
    gpus: int
    estimated_minutes: int
    actual_minutes: int
    priority: str
    outcome: str
    rejected: bool = False
    reject_reason: Optional[str] = None


@dataclass
class ReplayReport:
    policy: str
    submitted_jobs: int
    accepted_jobs: int
    rejected_jobs: int
    reject_reasons: Dict[str, int]
    terminal_counts: Dict[str, int]
    never_started: int
    wait_seconds_by_team: Dict[str, Dict[str, float]]
    total_infrastructure_cost: float
    cost_by_team: Dict[str, float]
    consumed_gpu_hours: float
    idle_cost: float
    gpu_utilization: float
    provider_stats: Dict[str, int]
    simulation_end: int
    notes: List[str] = field(default_factory=list)


def parse_utc(ts: str) -> datetime:
    """Normalize trace timestamps to timezone-aware UTC."""
    dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    return dt.astimezone(timezone.utc)


def load_trace(path: Union[str, Path] = DEFAULT_TRACE_PATH) -> List[TraceRecord]:
    """Load CSV, flag invalid rows, sort by UTC then file order."""
    records: List[TraceRecord] = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            gpus = int(row["gpus"])
            rec = TraceRecord(
                file_index=idx,
                submitted_at_utc=parse_utc(row["submitted_at"]),
                team=row["team"].strip(),
                gpus=gpus,
                estimated_minutes=int(row["estimated_minutes"]),
                actual_minutes=int(row["actual_minutes"]),
                priority=row["priority"].strip(),
                outcome=row["outcome"].strip(),
            )
            if gpus not in ALLOWED_GPU_COUNTS:
                rec.rejected = True
                rec.reject_reason = f"invalid_gpus:{gpus}"
            elif rec.estimated_minutes <= 0:
                rec.rejected = True
                rec.reject_reason = "non_positive_estimate"
            elif rec.outcome not in {"succeeded", "failed", "cancelled"}:
                rec.rejected = True
                rec.reject_reason = f"invalid_outcome:{rec.outcome}"
            records.append(rec)

    records.sort(key=lambda r: (r.submitted_at_utc, r.file_index))
    return records


def _percentile(sorted_vals: Sequence[float], p: float) -> float:
    if not sorted_vals:
        return float("nan")
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    # Nearest-rank style on 0-based interpolation.
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return float(sorted_vals[int(k)])
    d0 = sorted_vals[f] * (c - k)
    d1 = sorted_vals[c] * (k - f)
    return float(d0 + d1)


def wait_percentiles(waits: List[float]) -> Dict[str, float]:
    if not waits:
        return {"p50": float("nan"), "p95": float("nan"), "p99": float("nan"), "n": 0}
    s = sorted(waits)
    return {
        "p50": _percentile(s, 50),
        "p95": _percentile(s, 95),
        "p99": _percentile(s, 99),
        "n": len(s),
    }


def replay_trace(
    records: Sequence[TraceRecord],
    *,
    config: Optional[BrokerConfig] = None,
    policy: Optional[SchedulingPolicy] = None,
    policy_name: str = "priority_fifo",
    db_path: str = ":memory:",
    provider: Optional[FakeCloudProvider] = None,
) -> ReplayReport:
    """Replay accepted submissions through BrokerService; return metrics."""
    cfg = config or BrokerConfig(random_seed=42)
    db = Database(db_path)
    cloud = provider or FakeCloudProvider(cfg)  # deterministic from seed
    broker = BrokerService(
        db,
        cfg,
        policy=policy or PriorityFifoPolicy(),
        provider=cloud,
    )

    accepted = [r for r in records if not r.rejected]
    rejected = [r for r in records if r.rejected]
    reject_reasons: Dict[str, int] = {}
    for r in rejected:
        key = r.reject_reason or "unknown"
        reject_reasons[key] = reject_reasons.get(key, 0) + 1

    if not accepted:
        db.close()
        return ReplayReport(
            policy=policy_name,
            submitted_jobs=len(records),
            accepted_jobs=0,
            rejected_jobs=len(rejected),
            reject_reasons=reject_reasons,
            terminal_counts={},
            never_started=0,
            wait_seconds_by_team={},
            total_infrastructure_cost=0.0,
            cost_by_team={},
            consumed_gpu_hours=0.0,
            idle_cost=0.0,
            gpu_utilization=0.0,
            provider_stats={},
            simulation_end=0,
            notes=["No accepted jobs in trace."],
        )

    t0 = accepted[0].submitted_at_utc
    notes = [
        "Simulated time origin = first accepted submission (UTC-normalized).",
        "Invalid GPU rows rejected; duplicates kept as separate jobs.",
        "Scheduler uses estimated_minutes only; actual_minutes drive completion.",
        "Final idle timeout window included so nodes can be reaped before cost report.",
    ]

    for i, rec in enumerate(accepted):
        sim_t = int((rec.submitted_at_utc - t0).total_seconds())
        if sim_t > broker.clock.now:
            broker.advance_to(sim_t)
        elif sim_t < broker.clock.now:
            # Should not happen after sort; keep going at current time.
            notes.append(f"timestamp clamp for trace-{i:04d}")

        broker.submit_job(
            team=rec.team,
            gpus=rec.gpus,
            estimated_duration_seconds=rec.estimated_minutes * 60,
            priority=rec.priority,
            idempotency_key=f"trace-key-{i:04d}",
            job_id=f"trace-{i:04d}",
            actual_duration_seconds=rec.actual_minutes * 60,
            recorded_outcome=rec.outcome,
        )

    # Drain until all accepted jobs are terminal.
    safety = 0
    while True:
        jobs = broker.repo.list_all_jobs()
        if jobs and all(j.status.is_terminal for j in jobs):
            break
        if not broker.step():
            # No events left but jobs still queued — force a retry pulse.
            broker.schedule_pending()
            if not broker.engine.pending_count():
                break
        safety += 1
        if safety > 500_000:
            notes.append("Stopped after safety event limit; some jobs may be non-terminal.")
            break

    # Allow idle reaper to terminate leftover READY nodes.
    cleanup_until = broker.clock.now + cfg.idle_timeout_seconds + 1
    broker.advance_to(cleanup_until)

    report = _build_report(
        broker,
        policy_name=policy_name,
        submitted=len(records),
        accepted=len(accepted),
        rejected=len(rejected),
        reject_reasons=reject_reasons,
        notes=notes,
    )
    db.close()
    return report


def _build_report(
    broker: BrokerService,
    *,
    policy_name: str,
    submitted: int,
    accepted: int,
    rejected: int,
    reject_reasons: Dict[str, int],
    notes: List[str],
) -> ReplayReport:
    jobs = broker.repo.list_all_jobs()
    terminal_counts: Dict[str, int] = {}
    waits_by_team: Dict[str, List[float]] = {}
    never_started = 0

    for job in jobs:
        terminal_counts[job.status.value] = terminal_counts.get(job.status.value, 0) + 1
        if job.started_at is None:
            never_started += 1
            continue
        wait = float(job.started_at - job.submitted_at)
        waits_by_team.setdefault(job.team, []).append(wait)

    wait_seconds_by_team = {
        team: wait_percentiles(vals) for team, vals in sorted(waits_by_team.items())
    }

    cost = broker.cost_report(0, broker.clock.now)
    cost_by_team = {
        t: b.infrastructure_cost for t, b in sorted(cost.by_team.items())
    }

    # Utilization = consumed GPU-hours / (node GPU capacity × wall lifetime hours).
    potential = 0.0
    for node in broker.repo.list_all_nodes():
        end = node.terminated_at if node.terminated_at is not None else broker.clock.now
        raw = max(0, min(end, broker.clock.now) - node.launched_at)
        potential += node.gpu_capacity * raw / 3600.0

    consumed = cost.consumed_gpu_hours
    utilization = (consumed / potential) if potential > 0 else 0.0

    provider = broker.provider
    provider_stats = {
        "accepted_launches": provider.accepted_launches,
        "rejected_capacity": provider.rejected_capacity,
        "rejected_max_nodes": provider.rejected_max_nodes,
        "startup_failures_planned": provider.startup_failures_planned,
    }

    return ReplayReport(
        policy=policy_name,
        submitted_jobs=submitted,
        accepted_jobs=accepted,
        rejected_jobs=rejected,
        reject_reasons=reject_reasons,
        terminal_counts=terminal_counts,
        never_started=never_started,
        wait_seconds_by_team=wait_seconds_by_team,
        total_infrastructure_cost=cost.total_infrastructure_cost,
        cost_by_team=cost_by_team,
        consumed_gpu_hours=consumed,
        idle_cost=cost.idle_cost,
        gpu_utilization=utilization,
        provider_stats=provider_stats,
        simulation_end=broker.clock.now,
        notes=notes,
    )


def report_to_dict(report: ReplayReport) -> Dict[str, Any]:
    data = asdict(report)
    # Replace NaNs for JSON.
    for team, stats in data["wait_seconds_by_team"].items():
        for k, v in list(stats.items()):
            if isinstance(v, float) and math.isnan(v):
                stats[k] = None
    return data
