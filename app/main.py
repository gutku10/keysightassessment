"""FastAPI application entrypoint.

Run:
  uvicorn app.main:app --reload

Swagger UI:
  http://127.0.0.1:8000/docs

API-submitted jobs auto-complete via estimated_duration_seconds when
simulation time advances, unless cancelled or completed explicitly first.
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import AsyncIterator, Optional

from fastapi import FastAPI

from app.api import jobs, nodes, reports, retrieval, simulation
from app.api.schemas import HealthResponse
from app.broker.provider import FakeCloudProvider
from app.broker.service import BrokerService
from app.config import BrokerConfig
from app.storage.database import Database


def create_app(
    *,
    db_path: Optional[str] = None,
    config: Optional[BrokerConfig] = None,
    broker: Optional[BrokerService] = None,
) -> FastAPI:
    """App factory — tests inject an in-memory broker; production uses a file DB."""

    cfg = config or BrokerConfig()
    path = db_path if db_path is not None else os.environ.get(
        "BROKER_DB_PATH", "broker.db"
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if broker is not None:
            app.state.broker = broker
            app.state.db = broker.db
            yield
            return

        database = Database(path)
        provider = FakeCloudProvider(cfg)
        app.state.db = database
        app.state.broker = BrokerService(database, cfg, provider=provider)
        try:
            yield
        finally:
            database.close()

    application = FastAPI(
        title="Shared GPU Job Broker",
        version="0.1.0",
        description=(
            "Event-driven GPU job broker with simulated time. "
            "Use POST /api/v1/simulation/advance to move the clock."
        ),
        lifespan=lifespan,
    )
    application.include_router(jobs.router)
    application.include_router(nodes.router)
    application.include_router(reports.router)
    application.include_router(simulation.router)
    application.include_router(retrieval.router)

    @application.get("/health", response_model=HealthResponse, tags=["health"])
    def health() -> HealthResponse:
        svc: BrokerService = application.state.broker
        return HealthResponse(status="ok", simulated_time=svc.clock.now)

    # For TestClient with injected broker, lifespan may not set state before
    # first request in some versions — allow pre-binding.
    if broker is not None:
        application.state.broker = broker
        application.state.db = broker.db

    return application


app = create_app()
