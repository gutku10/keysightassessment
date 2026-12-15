"""FastAPI dependencies."""

from __future__ import annotations

from fastapi import Request

from app.broker.service import BrokerService


def get_broker(request: Request) -> BrokerService:
    return request.app.state.broker
