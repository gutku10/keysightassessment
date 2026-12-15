"""Node HTTP endpoints."""

from __future__ import annotations

from typing import List

from fastapi import APIRouter, Depends

from app.api.deps import get_broker
from app.api.schemas import NodeResponse
from app.broker.models import Node
from app.broker.service import BrokerService

router = APIRouter(prefix="/api/v1", tags=["nodes"])


def _node_response(node: Node) -> NodeResponse:
    return NodeResponse(
        node_id=node.node_id,
        node_type=node.node_type,
        gpu_capacity=node.gpu_capacity,
        hourly_price=node.hourly_price,
        state=node.state.value,
        launched_at=node.launched_at,
        ready_at=node.ready_at,
        terminated_at=node.terminated_at,
        idle_since=node.idle_since,
        owner_team=node.owner_team,
    )


@router.get("/nodes", response_model=List[NodeResponse])
def list_nodes(broker: BrokerService = Depends(get_broker)) -> List[NodeResponse]:
    return [_node_response(n) for n in broker.list_nodes()]
