"""Retrievers behind one interface.

Every retriever returns ranked chunk hits. Evaluation and generation work at section
level: ``rank_sections`` collapses hits to sections in the order their best chunk
appears, which is how a section retrieved through two chunks is counted once.

Only the dense retriever exists so far; BM25, hybrid fusion and cross-encoder
re-ranking implement the same interface.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from pmrag.metrics import dedupe

CANDIDATES = 20  # chunks fetched per query before collapsing to sections


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    section_id: str
    doc_id: str
    text: str
    score: float  # higher is better; scale depends on the retriever


class Retriever(Protocol):
    name: str

    def search(self, query: str, n: int = CANDIDATES) -> list[Hit]:
        """Return up to n chunk hits, best first."""
        ...


def rank_sections(hits: Sequence[Hit]) -> list[str]:
    return dedupe(h.section_id for h in hits)


def _hit_from(doc, score: float) -> Hit:
    meta = doc.metadata
    return Hit(
        chunk_id=meta["chunk_id"],
        section_id=meta["section_id"],
        doc_id=meta["doc_id"],
        text=doc.page_content,
        score=float(score),
    )


class DenseRetriever:
    """Cosine similarity over sentence embeddings stored in Chroma.

    Scores are relevance scores in [0, 1] (1 - cosine distance), comparable across
    queries, which is what a relevance threshold needs.
    """

    name = "dense"

    def __init__(self, store) -> None:
        self.store = store

    def search(self, query: str, n: int = CANDIDATES) -> list[Hit]:
        results = self.store.similarity_search_with_relevance_scores(query, k=n)
        return [_hit_from(doc, score) for doc, score in results]
