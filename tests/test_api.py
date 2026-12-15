"""HTTP API behavior tests."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.broker.provider import FakeCloudProvider
from app.broker.service import BrokerService
from app.config import BrokerConfig
from app.main import create_app
from app.storage.database import Database


@pytest.fixture
def client(db: Database):
    cfg = BrokerConfig(
        random_seed=1,
        startup_failure_probability=0.0,
        startup_delay_min_seconds=60,
        startup_delay_max_seconds=60,
        idle_timeout_seconds=300,
        billing_minimum_seconds=600,
    )
    broker = BrokerService(db, cfg, provider=FakeCloudProvider(cfg, outages=[]))
    application = create_app(broker=broker, config=cfg)
    with TestClient(application) as test_client:
        yield test_client, broker


def test_health(client):
    http, broker = client
    resp = http.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"
    assert resp.json()["simulated_time"] == broker.clock.now


def test_submit_get_and_idempotent(client):
    http, _ = client
    payload = {
        "team": "vision",
        "gpus": 1,
        "estimated_duration_seconds": 100,
        "priority": "normal",
        "idempotency_key": "api-1",
    }
    r1 = http.post("/api/v1/jobs", json=payload)
    assert r1.status_code == 201
    job_id = r1.json()["job_id"]

    r2 = http.post("/api/v1/jobs", json=payload)
    assert r2.status_code == 201
    assert r2.json()["job_id"] == job_id

    got = http.get(f"/api/v1/jobs/{job_id}")
    assert got.status_code == 200
    assert got.json()["status"] == "QUEUED"


def test_idempotency_conflict(client):
    http, _ = client
    base = {
        "team": "nlp",
        "gpus": 1,
        "estimated_duration_seconds": 50,
        "priority": "low",
        "idempotency_key": "dup",
    }
    assert http.post("/api/v1/jobs", json=base).status_code == 201
    conflict = http.post("/api/v1/jobs", json={**base, "gpus": 2})
    assert conflict.status_code == 409


def test_validation_error(client):
    http, _ = client
    resp = http.post(
        "/api/v1/jobs",
        json={
            "team": "vision",
            "gpus": 3,
            "estimated_duration_seconds": 10,
            "priority": "normal",
            "idempotency_key": "bad",
        },
    )
    # Pydantic rejects Literal[1,2,4,8] before domain validation.
    assert resp.status_code == 422


def test_advance_runs_job_lifecycle(client):
    http, broker = client
    created = http.post(
        "/api/v1/jobs",
        json={
            "team": "speech",
            "gpus": 1,
            "estimated_duration_seconds": 50,
            "priority": "high",
            "idempotency_key": "life",
        },
    ).json()
    job_id = created["job_id"]

    adv = http.post("/api/v1/simulation/advance", json={"target_time": 60})
    assert adv.status_code == 200
    assert adv.json()["current_time"] == 60
    assert http.get(f"/api/v1/jobs/{job_id}").json()["status"] == "RUNNING"

    http.post("/api/v1/simulation/advance", json={"target_time": 110})
    assert http.get(f"/api/v1/jobs/{job_id}").json()["status"] == "SUCCEEDED"

    nodes = http.get("/api/v1/nodes").json()
    assert len(nodes) >= 1


def test_cancel_queued(client):
    http, _ = client
    # Force queue by blocking provider capacity via broker fixture outages=[] —
    # still launches. Cancel after submit while booting/queued before ready.
    job = http.post(
        "/api/v1/jobs",
        json={
            "team": "vision",
            "gpus": 1,
            "estimated_duration_seconds": 1000,
            "priority": "normal",
            "idempotency_key": "cancel-me",
        },
    ).json()
    # Job is QUEUED waiting for boot
    assert job["status"] == "QUEUED"
    cancelled = http.post(f"/api/v1/jobs/{job['job_id']}/cancel")
    assert cancelled.status_code == 200
    assert cancelled.json()["status"] == "CANCELLED"


def test_complete_running_job(client):
    http, _ = client
    job_id = http.post(
        "/api/v1/jobs",
        json={
            "team": "nlp",
            "gpus": 1,
            "estimated_duration_seconds": 5000,
            "priority": "normal",
            "idempotency_key": "complete-me",
        },
    ).json()["job_id"]
    http.post("/api/v1/simulation/advance", json={"target_time": 60})
    assert http.get(f"/api/v1/jobs/{job_id}").json()["status"] == "RUNNING"

    done = http.post(
        f"/api/v1/jobs/{job_id}/complete",
        json={"outcome": "succeeded"},
    )
    assert done.status_code == 200
    assert done.json()["status"] == "SUCCEEDED"


def test_queue_and_cost_report(client):
    http, _ = client
    http.post(
        "/api/v1/jobs",
        json={
            "team": "forecast",
            "gpus": 1,
            "estimated_duration_seconds": 30,
            "priority": "normal",
            "idempotency_key": "cost",
        },
    )
    http.post("/api/v1/simulation/advance", json={"target_time": 60 + 30 + 300})
    report = http.get("/api/v1/reports/cost", params={"start": 0})
    assert report.status_code == 200
    body = report.json()
    assert body["total_infrastructure_cost"] > 0
    assert body["end"] >= body["start"]
    teams = {t["team"] for t in body["by_team"]}
    assert "forecast" in teams


def test_retrieval_not_implemented(client):
    http, _ = client
    resp = http.post(
        "/api/v1/retrieval/search",
        json={"query": "cuda oom", "top_k": 3},
    )
    assert resp.status_code == 501


def test_job_not_found(client):
    http, _ = client
    assert http.get("/api/v1/jobs/missing").status_code == 404
