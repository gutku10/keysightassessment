#!/usr/bin/env python3
"""Replay 01a_trace.csv through the broker and write measured results."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.broker.policies import PriorityFifoPolicy, TeamRoundRobinPolicy
from app.config import BrokerConfig
from app.simulation.replay import load_trace, replay_trace, report_to_dict


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay GPU job workload trace")
    parser.add_argument(
        "--trace",
        type=Path,
        default=ROOT / "data" / "01a_trace.csv",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "results" / "trace_replay.json",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Also run team round-robin and write a comparison summary",
    )
    args = parser.parse_args()

    records = load_trace(args.trace)
    cfg = BrokerConfig(random_seed=args.seed)

    fifo = replay_trace(
        records,
        config=cfg,
        policy=PriorityFifoPolicy(),
        policy_name="priority_fifo",
    )
    payload = {
        "priority_fifo": report_to_dict(fifo),
    }

    print("=== Priority FIFO ===")
    _print_summary(fifo)

    if args.compare:
        # Fresh config object so provider seed state starts identically.
        cfg2 = BrokerConfig(random_seed=args.seed)
        rr = replay_trace(
            records,
            config=cfg2,
            policy=TeamRoundRobinPolicy(),
            policy_name="team_round_robin",
        )
        payload["team_round_robin"] = report_to_dict(rr)
        payload["comparison"] = {
            "fifo_total_cost": fifo.total_infrastructure_cost,
            "rr_total_cost": rr.total_infrastructure_cost,
            "fifo_gpu_utilization": fifo.gpu_utilization,
            "rr_gpu_utilization": rr.gpu_utilization,
            "fifo_never_started": fifo.never_started,
            "rr_never_started": rr.never_started,
            "interpretation": _interpret(fifo, rr),
        }
        print("\n=== Team Round-Robin ===")
        _print_summary(rr)
        print("\n=== Comparison ===")
        print(payload["comparison"]["interpretation"])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nWrote {args.out}")


def _print_summary(report) -> None:
    print(f"submitted={report.submitted_jobs} accepted={report.accepted_jobs} "
          f"rejected={report.rejected_jobs}")
    print(f"terminal={report.terminal_counts} never_started={report.never_started}")
    print(f"total_cost=${report.total_infrastructure_cost:.2f} "
          f"gpu_hours={report.consumed_gpu_hours:.2f} "
          f"util={report.gpu_utilization:.3f} idle_cost=${report.idle_cost:.2f}")
    print(f"provider={report.provider_stats}")
    for team, stats in report.wait_seconds_by_team.items():
        print(
            f"  wait[{team}]: n={stats['n']} "
            f"p50={stats['p50']:.0f}s p95={stats['p95']:.0f}s p99={stats['p99']:.0f}s"
        )


def _interpret(fifo, rr) -> str:
    cost_delta = rr.total_infrastructure_cost - fifo.total_infrastructure_cost
    util_delta = rr.gpu_utilization - fifo.gpu_utilization
    return (
        f"Round-robin vs Priority-FIFO: cost delta ${cost_delta:.2f}, "
        f"utilization delta {util_delta:.3f}. "
        "FIFO favors high-priority jobs (often from busy teams like vision); "
        "round-robin spreads starts across teams and can change packing/cost. "
        "Starvation risk remains for large GPU jobs under either policy when "
        "smaller jobs keep filling residual capacity (no backfill guard)."
    )


if __name__ == "__main__":
    main()
