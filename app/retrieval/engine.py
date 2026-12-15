"""Retrieval engine: load failure corpus and run a configured strategy."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Sequence, Union

from app.config import BrokerConfig
from app.retrieval.strategies import FailureDoc, RetrievalHit, Retriever, TfidfRetriever

DEFAULT_FAILURES_PATH = Path(__file__).resolve().parents[2] / "data" / "01b_failure_logs.jsonl"


def load_failure_docs(path: Union[str, Path]) -> List[FailureDoc]:
    docs: List[FailureDoc] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            docs.append(
                FailureDoc(
                    doc_id=row["id"],
                    team=row.get("team", ""),
                    log=row.get("log") or "",
                    resolution=row.get("resolution") or "",
                )
            )
    return docs


class RetrievalEngine:
    """Independent of the broker/scheduler. Safe to host in the same HTTP app."""

    def __init__(
        self,
        docs: Sequence[FailureDoc],
        *,
        config: Optional[BrokerConfig] = None,
        retriever: Optional[Retriever] = None,
    ) -> None:
        self.config = config or BrokerConfig()
        self.docs = list(docs)
        if retriever is not None:
            self.retriever = retriever
        elif self.config.retrieval_strategy == "tfidf":
            self.retriever = TfidfRetriever(
                self.docs, min_score=self.config.retrieval_min_score
            )
        else:
            raise ValueError(f"unknown retrieval strategy: {self.config.retrieval_strategy}")

    @classmethod
    def from_jsonl(
        cls,
        path: Union[str, Path] = DEFAULT_FAILURES_PATH,
        *,
        config: Optional[BrokerConfig] = None,
    ) -> "RetrievalEngine":
        return cls(load_failure_docs(path), config=config)

    def search(self, query: str, top_k: Optional[int] = None) -> List[RetrievalHit]:
        k = self.config.retrieval_top_k if top_k is None else top_k
        return self.retriever.search(query, top_k=k)
