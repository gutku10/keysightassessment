"""Retrieval HTTP endpoint (implemented in Phase 6)."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, status

from app.api.schemas import RetrievalSearchRequest

router = APIRouter(prefix="/api/v1", tags=["retrieval"])


@router.post("/retrieval/search")
def search_failures(body: RetrievalSearchRequest) -> dict:
    """Placeholder until the retrieval engine is wired in Phase 6."""
    raise HTTPException(
        status.HTTP_501_NOT_IMPLEMENTED,
        detail=(
            "Retrieval search is not implemented yet. "
            f"Received query={body.query!r} top_k={body.top_k}."
        ),
    )
