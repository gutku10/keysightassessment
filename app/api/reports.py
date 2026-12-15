"""Cost report HTTP endpoints."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status

from app.api.deps import get_broker
from app.api.schemas import CostReportResponse, TeamCostResponse
from app.broker.service import BrokerService

router = APIRouter(prefix="/api/v1", tags=["reports"])


@router.get("/reports/cost", response_model=CostReportResponse)
def cost_report(
    start: int = Query(0, ge=0),
    end: Optional[int] = Query(
        None,
        description="Window end (simulated seconds). Defaults to current clock.",
    ),
    broker: BrokerService = Depends(get_broker),
) -> CostReportResponse:
    report_end = broker.clock.now if end is None else end
    if report_end < start:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            detail="end must be >= start",
        )
    report = broker.cost_report(start, report_end)
    return CostReportResponse(
        start=report.start,
        end=report.end,
        total_infrastructure_cost=report.total_infrastructure_cost,
        consumed_gpu_hours=report.consumed_gpu_hours,
        idle_cost=report.idle_cost,
        by_team=[
            TeamCostResponse(
                team=b.team,
                infrastructure_cost=b.infrastructure_cost,
                consumed_gpu_hours=b.consumed_gpu_hours,
                node_count=b.node_count,
            )
            for b in sorted(report.by_team.values(), key=lambda x: x.team)
        ],
        notes=report.notes,
    )
