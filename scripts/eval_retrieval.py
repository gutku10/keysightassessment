#!/usr/bin/env python3
"""Evaluate failure retrieval and write measured metrics to results/."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import BrokerConfig
from app.retrieval.engine import RetrievalEngine
from app.retrieval.evaluation import evaluate_retriever, load_queries, metrics_to_dict


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval Precision@3/@5")
    parser.add_argument(
        "--failures",
        type=Path,
        default=ROOT / "data" / "01b_failure_logs.jsonl",
    )
    parser.add_argument(
        "--queries",
        type=Path,
        default=ROOT / "data" / "01c_retrieval_queries.jsonl",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "results" / "retrieval_eval.json",
    )
    parser.add_argument("--min-score", type=float, default=0.08)
    args = parser.parse_args()

    config = BrokerConfig(retrieval_min_score=args.min_score, retrieval_strategy="tfidf")
    engine = RetrievalEngine.from_jsonl(args.failures, config=config)
    labels = load_queries(args.queries)
    metrics = evaluate_retriever(engine, labels)

    payload = metrics_to_dict(metrics)
    payload["config"] = {
        "strategy": config.retrieval_strategy,
        "min_score": config.retrieval_min_score,
        "failures": str(args.failures),
        "queries": str(args.queries),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"Precision@3: {metrics.precision_at_3:.4f}")
    print(f"Precision@5: {metrics.precision_at_5:.4f}")
    print(f"No-match accuracy: {metrics.no_match_accuracy:.4f}")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
