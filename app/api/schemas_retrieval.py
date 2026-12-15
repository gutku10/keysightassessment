"""Response models for retrieval search."""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel


class RetrievalHitResponse(BaseModel):
    id: str
    team: str
    log: str
    resolution: Optional[str]
    score: float


class RetrievalSearchResponse(BaseModel):
    query: str
    matches: List[RetrievalHitResponse]
    message: Optional[str] = None
