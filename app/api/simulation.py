"""Simulation control endpoints (advance virtual time without real sleeps)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status

from app.api.deps import get_broker
from app.api.schemas import AdvanceRequest, AdvanceResponse
from app.broker.service import BrokerService

router = APIRouter(prefix="/api/v1", tags=["simulation"])


@router.post("/simulation/advance", response_model=AdvanceResponse)
def advance_simulation(
    body: AdvanceRequest,
    broker: BrokerService = Depends(get_broker),
) -> AdvanceResponse:
    if body.target_time < broker.clock.now:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            detail=(
                f"target_time {body.target_time} is before "
                f"current simulated time {broker.clock.now}"
            ),
        )
    processed = broker.advance_to(body.target_time)
    return AdvanceResponse(
        current_time=broker.clock.now,
        events_processed=processed,
    )
