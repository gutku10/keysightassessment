"""Replaceable retrieval strategies.

Baseline: TF-IDF over words + character n-grams, cosine similarity.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Protocol, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

from app.retrieval.preprocessing import document_text, normalize_text


@dataclass(frozen=True)
class FailureDoc:
    doc_id: str
    team: str
    log: str
    resolution: str  # may be empty


@dataclass(frozen=True)
class RetrievalHit:
    doc_id: str
    log: str
    resolution: Optional[str]
    score: float
    team: str


class Retriever(Protocol):
    def search(self, query: str, top_k: int = 5) -> List[RetrievalHit]:
        ...


class TfidfRetriever:
    """Lexical retriever with a relevance threshold (may return fewer than top_k)."""

    def __init__(
        self,
        docs: Sequence[FailureDoc],
        *,
        min_score: float = 0.15,
    ) -> None:
        if not docs:
            raise ValueError("docs must be non-empty")
        self.docs = list(docs)
        self.min_score = min_score
        corpus = [document_text(d.log, d.resolution) for d in self.docs]

        # Word n-grams capture phrases; char n-grams help partial technical tokens.
        self._word = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            min_df=1,
            sublinear_tf=True,
        )
        self._char = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=1,
            sublinear_tf=True,
        )
        self._word_m = normalize(self._word.fit_transform(corpus))
        self._char_m = normalize(self._char.fit_transform(corpus))

    def search(self, query: str, top_k: int = 5) -> List[RetrievalHit]:
        q = normalize_text(query)
        if not q.strip():
            return []
        q_word = normalize(self._word.transform([q]))
        q_char = normalize(self._char.transform([q]))
        # Average independent cosine scores (matrices have different widths).
        scores = 0.5 * (
            cosine_similarity(q_word, self._word_m).ravel()
            + cosine_similarity(q_char, self._char_m).ravel()
        )
        order = np.argsort(-scores)
        top = float(scores[order[0]])
        second = float(scores[order[1]]) if len(order) > 1 else 0.0
        # Reject weak or flat score distributions (typical of off-topic queries).
        if top < self.min_score:
            return []
        if top < 0.18 and second > 0 and top < second * 1.15:
            return []

        hits: List[RetrievalHit] = []
        for idx in order:
            score = float(scores[idx])
            if score < self.min_score:
                break
            doc = self.docs[idx]
            resolution = doc.resolution if doc.resolution.strip() else None
            hits.append(
                RetrievalHit(
                    doc_id=doc.doc_id,
                    log=doc.log,
                    resolution=resolution,
                    score=score,
                    team=doc.team,
                )
            )
            if len(hits) >= top_k:
                break
        return hits
