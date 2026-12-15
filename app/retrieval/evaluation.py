"""Retrieval evaluation against labelled queries.

Precision@k rules (from exercise):
  - For each question with non-empty expected_ids:
      P@k = (|top-k results ∩ expected_ids|) / k
    (divide by k even if fewer than k results are returned).
  - Average only over questions that have relevant logs.
  - Empty expected_ids are excluded from that average; report no-match
    accuracy separately.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

from app.retrieval.engine import RetrievalEngine

DEFAULT_QUERIES_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "01c_retrieval_queries.jsonl"
)


@dataclass
class QueryLabel:
    qid: str
    query: str
    expected_ids: List[str]


@dataclass
class EvalMetrics:
    precision_at_3: float
    precision_at_5: float
    n_relevant_questions: int
    n_no_match_questions: int
    no_match_accuracy: float
    per_query: List[dict]


def load_queries(path: Union[str, Path] = DEFAULT_QUERIES_PATH) -> List[QueryLabel]:
    labels: List[QueryLabel] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            labels.append(
                QueryLabel(
                    qid=row["qid"],
                    query=row["query"],
                    expected_ids=list(row.get("expected_ids") or []),
                )
            )
    return labels


def precision_at_k(retrieved_ids: Sequence[str], expected_ids: Sequence[str], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    top = list(retrieved_ids)[:k]
    expected = set(expected_ids)
    hits = sum(1 for doc_id in top if doc_id in expected)
    return hits / float(k)


def evaluate_retriever(
    engine: RetrievalEngine,
    labels: Sequence[QueryLabel],
    *,
    ks: Sequence[int] = (3, 5),
) -> EvalMetrics:
    relevant = [q for q in labels if q.expected_ids]
    no_match = [q for q in labels if not q.expected_ids]

    per_query: List[dict] = []
    sums = {k: 0.0 for k in ks}

    for q in relevant:
        hits = engine.search(q.query, top_k=max(ks))
        ids = [h.doc_id for h in hits]
        row = {
            "qid": q.qid,
            "query": q.query,
            "type": "relevant",
            "retrieved_ids": ids,
            "scores": [round(h.score, 4) for h in hits],
        }
        for k in ks:
            p = precision_at_k(ids, q.expected_ids, k)
            row[f"precision_at_{k}"] = p
            sums[k] += p
        per_query.append(row)

    no_match_correct = 0
    for q in no_match:
        hits = engine.search(q.query, top_k=max(ks))
        ids = [h.doc_id for h in hits]
        # Correct no-match: return nothing (threshold filtered all).
        ok = len(hits) == 0
        if ok:
            no_match_correct += 1
        per_query.append(
            {
                "qid": q.qid,
                "query": q.query,
                "type": "no_match",
                "retrieved_ids": ids,
                "scores": [round(h.score, 4) for h in hits],
                "correct_empty": ok,
            }
        )

    n_rel = len(relevant)
    p3 = sums.get(3, 0.0) / n_rel if n_rel else 0.0
    p5 = sums.get(5, 0.0) / n_rel if n_rel else 0.0
    n_nm = len(no_match)
    nm_acc = no_match_correct / n_nm if n_nm else 0.0

    return EvalMetrics(
        precision_at_3=p3,
        precision_at_5=p5,
        n_relevant_questions=n_rel,
        n_no_match_questions=n_nm,
        no_match_accuracy=nm_acc,
        per_query=per_query,
    )


def metrics_to_dict(metrics: EvalMetrics) -> dict:
    return {
        "precision_at_3": metrics.precision_at_3,
        "precision_at_5": metrics.precision_at_5,
        "n_relevant_questions": metrics.n_relevant_questions,
        "n_no_match_questions": metrics.n_no_match_questions,
        "no_match_accuracy": metrics.no_match_accuracy,
        "per_query": metrics.per_query,
    }
