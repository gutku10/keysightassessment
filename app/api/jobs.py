"""Job HTTP endpoints."""

from __future__ import annotations

from typing import List

from fastapi import APIRouter, Depends, HTTPException, status

from app.api.deps import get_broker
from app.api.schemas import JobCompleteRequest, JobResponse, JobSubmitRequest
from app.broker.models import IdempotencyConflictError, Job, ValidationError
from app.broker.service import (
    BrokerService,
    InvalidJobStateError,
    JobNotFoundError,
)

router = APIRouter(prefix="/api/v1", tags=["jobs"])


def _job_response(job: Job) -> JobResponse:
    return JobResponse(
        job_id=job.job_id,
        team=job.team,
        requested_gpus=job.requested_gpus,
        estimated_duration_seconds=job.estimated_duration_seconds,
        priority=job.priority.value,
        status=job.status.value,
        submitted_at=job.submitted_at,
        started_at=job.started_at,
        completed_at=job.completed_at,
        idempotency_key=job.idempotency_key,
    )


@router.post(
    "/jobs",
    response_model=JobResponse,
    status_code=status.HTTP_201_CREATED,
)
def submit_job(
    body: JobSubmitRequest,
    broker: BrokerService = Depends(get_broker),
) -> JobResponse:
    try:
        job = broker.submit_job(
            team=body.team,
            gpus=body.gpus,
            estimated_duration_seconds=body.estimated_duration_seconds,
            priority=body.priority,
            idempotency_key=body.idempotency_key,
        )
    except ValidationError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except IdempotencyConflictError as exc:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            detail=(
                f"Idempotency key already used by job {exc.existing_job_id} "
                "with a different payload"
            ),
        ) from exc
    return _job_response(job)


@router.get("/jobs/{job_id}", response_model=JobResponse)
def get_job(
    job_id: str,
    broker: BrokerService = Depends(get_broker),
) -> JobResponse:
    try:
        return _job_response(broker.get_job(job_id))
    except JobNotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.post("/jobs/{job_id}/cancel", response_model=JobResponse)
def cancel_job(
    job_id: str,
    broker: BrokerService = Depends(get_broker),
) -> JobResponse:
    try:
        return _job_response(broker.cancel_job(job_id))
    except JobNotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except InvalidJobStateError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, detail=str(exc)) from exc


@router.post("/jobs/{job_id}/complete", response_model=JobResponse)
def complete_job(
    job_id: str,
    body: JobCompleteRequest,
    broker: BrokerService = Depends(get_broker),
) -> JobResponse:
    try:
        return _job_response(broker.complete_job(job_id, outcome=body.outcome))
    except JobNotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except InvalidJobStateError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, detail=str(exc)) from exc


@router.get("/queue", response_model=List[JobResponse])
def list_queue(broker: BrokerService = Depends(get_broker)) -> List[JobResponse]:
    return [_job_response(j) for j in broker.list_queue()]
