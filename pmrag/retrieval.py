"""Retrievers behind one interface.

Every retriever returns ranked chunk hits. Evaluation and generation work at section
level: ``rank_sections`` collapses hits to sections in the order their best chunk
appears, which is how a section retrieved through two chunks is counted once.

Implemented methods:

    dense            cosine similarity over sentence embeddings (Chroma)
    bm25             keyword scoring over the same chunks
    hybrid           dense + bm25 fused with Reciprocal Rank Fusion (k=60, no tuning)
    hybrid-weighted  dense + bm25 fused by min-max normalised scores (alpha=0.5)
    rerank           dense candidates re-scored by a cross-encoder
    hybrid-rerank    hybrid candidates re-scored by a cross-encoder

Fusion settings are fixed defaults chosen before any comparison was run; they are
not tuned on the golden set.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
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

    def search(self, query: str, n: int = CANDIDATES, doc_ids: frozenset[str] | None = None) -> list[Hit]:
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

    def search(self, query: str, n: int = CANDIDATES, doc_ids: frozenset[str] | None = None) -> list[Hit]:
        if doc_ids is not None and not doc_ids:
            return []
        where = {"doc_id": {"$in": sorted(doc_ids)}} if doc_ids is not None else None
        results = self.store.similarity_search_with_relevance_scores(query, k=n, filter=where)
        return [_hit_from(doc, score) for doc, score in results]


# ------------------------------------------------------------------ BM25

STOPWORDS = frozenset("""
a an and are as at be been but by can did do does for from had has have how i if in into is it its
of on or our so that the their them then there these they this to was we were what when where which
while who why will with you your before after again any all ever last time seen
""".split())
_TOKEN = re.compile(r"[a-z0-9]+(?:(?:_|[.:/\-])[a-z0-9]+)*")
_PARTS = re.compile(r"[_.:/\-]+")


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens; identifiers such as max.poll.interval.ms or nf_conntrack_max are
    kept whole and also split into their parts, so both exact and partial matches score."""
    tokens: list[str] = []
    for whole in _TOKEN.findall(text.lower()):
        if whole not in STOPWORDS:
            tokens.append(whole)
        parts = [p for p in _PARTS.split(whole) if p]
        if len(parts) > 1:
            tokens.extend(p for p in parts if p not in STOPWORDS)
    return tokens


@dataclass(frozen=True)
class IndexedChunk:
    chunk_id: str
    section_id: str
    doc_id: str
    text: str


class BM25Retriever:
    """Okapi BM25 (k1=1.5, b=0.75, rank_bm25 defaults) over the indexed chunks."""

    name = "bm25"

    def __init__(self, chunks: Sequence[IndexedChunk]) -> None:
        from rank_bm25 import BM25Okapi

        self.chunks = list(chunks)
        self.bm25 = BM25Okapi([tokenize(c.text) for c in self.chunks])

    def search(self, query: str, n: int = CANDIDATES, doc_ids: frozenset[str] | None = None) -> list[Hit]:
        scores = self.bm25.get_scores(tokenize(query))
        allowed = [i for i in range(len(scores)) if doc_ids is None or self.chunks[i].doc_id in doc_ids]
        order = sorted(allowed, key=lambda i: (-scores[i], i))[:n]
        return [
            Hit(self.chunks[i].chunk_id, self.chunks[i].section_id, self.chunks[i].doc_id,
                self.chunks[i].text, float(scores[i]))
            for i in order if scores[i] > 0
        ]


# ------------------------------------------------------------------ fusion

FUSION_POOL = 50  # candidates taken from each retriever before fusing


def rrf_fuse(rankings: Sequence[Sequence[Hit]], k: int = 60) -> list[Hit]:
    """Reciprocal Rank Fusion: score(chunk) = sum over rankings of 1 / (k + rank)."""
    scores: dict[str, float] = {}
    first: dict[str, Hit] = {}
    for hits in rankings:
        for rank, h in enumerate(hits, start=1):
            scores[h.chunk_id] = scores.get(h.chunk_id, 0.0) + 1.0 / (k + rank)
            first.setdefault(h.chunk_id, h)
    order = sorted(scores, key=lambda cid: (-scores[cid], cid))
    return [Hit(cid, first[cid].section_id, first[cid].doc_id, first[cid].text, scores[cid]) for cid in order]


def _minmax(hits: Sequence[Hit]) -> dict[str, float]:
    if not hits:
        return {}
    lo, hi = min(h.score for h in hits), max(h.score for h in hits)
    return {h.chunk_id: (h.score - lo) / (hi - lo) if hi > lo else 1.0 for h in hits}


def weighted_fuse(dense: Sequence[Hit], sparse: Sequence[Hit], alpha: float = 0.5) -> list[Hit]:
    """alpha * normalised dense score + (1 - alpha) * normalised BM25 score.

    Scores are min-max normalised within each query, so the fused score is only
    meaningful for ranking within that query, not as a threshold across queries."""
    d, s = _minmax(dense), _minmax(sparse)
    first = {h.chunk_id: h for h in [*dense, *sparse]}
    fused = {cid: alpha * d.get(cid, 0.0) + (1 - alpha) * s.get(cid, 0.0) for cid in first}
    order = sorted(fused, key=lambda cid: (-fused[cid], cid))
    return [Hit(cid, first[cid].section_id, first[cid].doc_id, first[cid].text, fused[cid]) for cid in order]


class HybridRetriever:
    def __init__(self, dense: Retriever, sparse: Retriever, mode: str = "rrf", alpha: float = 0.5) -> None:
        if mode not in ("rrf", "weighted"):
            raise ValueError(f"unknown fusion mode {mode!r}")
        self.dense, self.sparse, self.mode, self.alpha = dense, sparse, mode, alpha
        self.name = "hybrid" if mode == "rrf" else "hybrid-weighted"

    def search(self, query: str, n: int = CANDIDATES, doc_ids: frozenset[str] | None = None) -> list[Hit]:
        dense = self.dense.search(query, n=FUSION_POOL, doc_ids=doc_ids)
        sparse = self.sparse.search(query, n=FUSION_POOL, doc_ids=doc_ids)
        fused = rrf_fuse([dense, sparse]) if self.mode == "rrf" else weighted_fuse(dense, sparse, self.alpha)
        return fused[:n]


# ------------------------------------------------------------------ re-ranking

RERANK_POOL = 20  # candidates re-scored by the cross-encoder


class RerankRetriever:
    """Re-score the base retriever's top RERANK_POOL chunks with a cross-encoder.

    ``score_pairs`` maps (query, text) pairs to relevance scores; in production it is a
    sentence-transformers CrossEncoder, in tests any function. Cross-encoder scores are
    unbounded logits, comparable across queries for the same model."""

    def __init__(self, base: Retriever, score_pairs: Callable[[list[tuple[str, str]]], Sequence[float]],
                 pool: int = RERANK_POOL) -> None:
        self.base, self.score_pairs, self.pool = base, score_pairs, pool
        self.name = "rerank" if base.name == "dense" else f"{base.name}-rerank"

    def search(self, query: str, n: int = CANDIDATES, doc_ids: frozenset[str] | None = None) -> list[Hit]:
        candidates = self.base.search(query, n=self.pool, doc_ids=doc_ids)
        if not candidates:
            return []
        scores = self.score_pairs([(query, h.text) for h in candidates])
        order = sorted(range(len(candidates)), key=lambda i: (-float(scores[i]), i))
        return [Hit(candidates[i].chunk_id, candidates[i].section_id, candidates[i].doc_id,
                    candidates[i].text, float(scores[i])) for i in order[:n]]
