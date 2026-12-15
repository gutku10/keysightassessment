"""Retrieval relevance, paraphrase, no-match, and empty resolution tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.broker.provider import FakeCloudProvider
from app.broker.service import BrokerService
from app.config import BrokerConfig
from app.main import create_app
from app.retrieval.engine import RetrievalEngine, load_failure_docs
from app.retrieval.evaluation import (
    evaluate_retriever,
    load_queries,
    precision_at_k,
)
from app.retrieval.strategies import FailureDoc, TfidfRetriever
from app.storage.database import Database

DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.fixture(scope="module")
def engine() -> RetrievalEngine:
    cfg = BrokerConfig(retrieval_min_score=0.15)
    return RetrievalEngine.from_jsonl(DATA / "01b_failure_logs.jsonl", config=cfg)


def test_precision_at_k_divides_by_k_even_if_short():
    # 2 relevant in top-2 but k=3 → 2/3
    assert precision_at_k(["a", "b"], ["a", "b", "c"], 3) == pytest.approx(2 / 3)


def test_relevant_technical_query(engine: RetrievalEngine):
    hits = engine.search("rank aborted communicator error", top_k=5)
    assert hits
    ids = {h.doc_id for h in hits}
    assert ids & {"F025", "F026", "F027", "F028", "F029", "F030"}


def test_paraphrased_natural_language_query(engine: RetrievalEngine):
    hits = engine.search("my training job died, GPU memory exhausted", top_k=5)
    assert hits
    assert any(h.doc_id.startswith("F") for h in hits)


def test_irrelevant_query_returns_empty_or_filtered(engine: RetrievalEngine):
    hits = engine.search("how do I reset my account password", top_k=5)
    assert hits == []


def test_empty_resolution_stays_empty():
    docs = [
        FailureDoc(
            doc_id="F910",
            team="vision",
            log="torch.cuda.OutOfMemoryError: CUDA out of memory",
            resolution="",
        ),
        FailureDoc(
            doc_id="F001",
            team="nlp",
            log="unrelated permission denied on mount",
            resolution="fix the mount",
        ),
    ]
    retriever = TfidfRetriever(docs, min_score=0.01)
    hits = retriever.search("cuda out of memory", top_k=3)
    assert hits
    oom = next(h for h in hits if h.doc_id == "F910")
    assert oom.resolution is None


def test_labelled_evaluation_smoke(engine: RetrievalEngine):
    labels = load_queries(DATA / "01c_retrieval_queries.jsonl")
    metrics = evaluate_retriever(engine, labels)
    assert metrics.n_relevant_questions == 18
    assert metrics.n_no_match_questions == 6
    # Baseline should beat random chance substantially.
    assert metrics.precision_at_3 >= 0.4
    assert metrics.precision_at_5 >= 0.4


def test_retrieval_http_endpoint(db: Database, engine: RetrievalEngine):
    cfg = BrokerConfig(
        random_seed=1,
        startup_failure_probability=0.0,
        startup_delay_min_seconds=60,
        startup_delay_max_seconds=60,
    )
    broker = BrokerService(db, cfg, provider=FakeCloudProvider(cfg, outages=[]))
    app = create_app(broker=broker, config=cfg, retrieval_engine=engine)
    with TestClient(app) as client:
        ok = client.post(
            "/api/v1/retrieval/search",
            json={"query": "loss turned to NaN after a few epochs", "top_k": 3},
        )
        assert ok.status_code == 200
        body = ok.json()
        assert body["matches"]
        assert "id" in body["matches"][0]
        assert "score" in body["matches"][0]

        empty = client.post(
            "/api/v1/retrieval/search",
            json={"query": "where can I find the quarterly report", "top_k": 5},
        )
        assert empty.status_code == 200
        assert empty.json()["matches"] == []
        assert "No relevant" in (empty.json()["message"] or "")
