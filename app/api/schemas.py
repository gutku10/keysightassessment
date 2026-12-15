"""Pydantic request/response models for the HTTP API.

Kept separate from domain dataclasses so API evolution does not
force changes deep in the broker.
"""

from __future__ import annotations

from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class JobSubmitRequest(BaseModel):
    team: str
    gpus: Literal[1, 2, 4, 8]
    estimated_duration_seconds: int = Field(..., gt=0)
    priority: Literal["low", "normal", "high"] = "normal"
    idempotency_key: str = Field(..., min_length=1)


class JobCompleteRequest(BaseModel):
    outcome: Literal["succeeded", "failed", "cancelled"] = "succeeded"


class JobResponse(BaseModel):
    job_id: str
    team: str
    requested_gpus: int
    estimated_duration_seconds: int
    priority: str
    status: str
    submitted_at: int
    started_at: Optional[int] = None
    completed_at: Optional[int] = None
    idempotency_key: str


class NodeResponse(BaseModel):
    node_id: str
    node_type: str
    gpu_capacity: int
    hourly_price: float
    state: str
    launched_at: int
    ready_at: Optional[int] = None
    terminated_at: Optional[int] = None
    idle_since: Optional[int] = None
    owner_team: Optional[str] = None


class TeamCostResponse(BaseModel):
    team: str
    infrastructure_cost: float
    consumed_gpu_hours: float
    node_count: int


class CostReportResponse(BaseModel):
    start: int
    end: int
    total_infrastructure_cost: float
    consumed_gpu_hours: float
    idle_cost: float
    by_team: List[TeamCostResponse]
    notes: str = ""


class AdvanceRequest(BaseModel):
    target_time: int = Field(..., ge=0)


class AdvanceResponse(BaseModel):
    current_time: int
    events_processed: int


class RetrievalSearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(5, ge=1, le=20)


class ErrorResponse(BaseModel):
    detail: str


class HealthResponse(BaseModel):
    status: str
    simulated_time: int
