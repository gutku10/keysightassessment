"""Retrieval HTTP endpoint."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Request

from app.api.schemas import RetrievalSearchRequest
from app.api.schemas_retrieval import RetrievalHitResponse, RetrievalSearchResponse
from app.retrieval.engine import RetrievalEngine

router = APIRouter(prefix="/api/v1", tags=["retrieval"])


def get_retrieval(request: Request) -> RetrievalEngine:
    return request.app.state.retrieval


@router.post("/retrieval/search", response_model=RetrievalSearchResponse)
def search_failures(
    body: RetrievalSearchRequest,
    request: Request,
) -> RetrievalSearchResponse:
    engine: RetrievalEngine = get_retrieval(request)
    hits = engine.search(body.query, top_k=body.top_k)
    if not hits:
        return RetrievalSearchResponse(
            query=body.query,
            matches=[],
            message="No relevant historical failures found.",
        )
    return RetrievalSearchResponse(
        query=body.query,
        matches=[
            RetrievalHitResponse(
                id=h.doc_id,
                team=h.team,
                log=h.log,
                resolution=h.resolution,
                score=round(h.score, 4),
            )
            for h in hits
        ],
        message=None,
    )
