"""Unit tests for job submission validation."""

from __future__ import annotations

import pytest

from app.broker.models import Priority, ValidationError, validate_job_request


def _valid(**overrides):
    base = dict(
        team="vision",
        gpus=2,
        estimated_duration_seconds=600,
        priority="normal",
        idempotency_key="client-1",
    )
    base.update(overrides)
    return base


def test_valid_request_returns_priority():
    assert validate_job_request(**_valid()) == Priority.NORMAL
    assert validate_job_request(**_valid(priority="high")) == Priority.HIGH
    assert validate_job_request(**_valid(priority="low")) == Priority.LOW


@pytest.mark.parametrize("gpus", [1, 2, 4, 8])
def test_allowed_gpu_counts(gpus):
    assert validate_job_request(**_valid(gpus=gpus)) == Priority.NORMAL


@pytest.mark.parametrize("gpus", [0, 3, 5, 16, -1])
def test_rejects_invalid_gpu_counts(gpus):
    with pytest.raises(ValidationError, match="gpus"):
        validate_job_request(**_valid(gpus=gpus))


def test_rejects_empty_team():
    with pytest.raises(ValidationError, match="team"):
        validate_job_request(**_valid(team=""))
    with pytest.raises(ValidationError, match="team"):
        validate_job_request(**_valid(team="   "))


def test_rejects_non_positive_duration():
    with pytest.raises(ValidationError, match="estimated_duration"):
        validate_job_request(**_valid(estimated_duration_seconds=0))
    with pytest.raises(ValidationError, match="estimated_duration"):
        validate_job_request(**_valid(estimated_duration_seconds=-10))


def test_rejects_bad_priority():
    with pytest.raises(ValidationError, match="priority"):
        validate_job_request(**_valid(priority="urgent"))


def test_rejects_empty_idempotency_key():
    with pytest.raises(ValidationError, match="idempotency_key"):
        validate_job_request(**_valid(idempotency_key=""))
