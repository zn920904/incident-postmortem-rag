"""Retrieval metrics, implemented from scratch with binary relevance.

All functions take a ranked list of retrieved IDs (best first) and the set of relevant
IDs. In this project the IDs are section IDs: several chunks can come from the same
section, so rankings must be de-duplicated with ``dedupe`` before scoring, otherwise a
section retrieved twice would count twice.

Definitions (K = cutoff, rel(i) = 1 if the item at rank i is relevant):

    hit@K        1 if any relevant item is in the top K, else 0
    recall@K     |relevant in top K| / |relevant|
    precision@K  |relevant in top K| / K
    RR           1 / rank of the first relevant item (0 if none)
    DCG@K        sum over i=1..K of rel(i) / log2(i + 1)
    NDCG@K       DCG@K / ideal DCG@K, where the ideal ranking puts all relevant first

Questions without relevant items (negatives) have no defined retrieval score and are
excluded by ``evaluate_rankings``; they are scored on refusal behaviour instead.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass


def dedupe(ids: Iterable[str]) -> list[str]:
    """Remove repeated IDs, keeping the first (best) occurrence of each."""
    seen: set[str] = set()
    out: list[str] = []
    for i in ids:
        if i not in seen:
            seen.add(i)
            out.append(i)
    return out


def _check(k: int) -> None:
    if k < 1:
        raise ValueError(f"K must be >= 1, got {k}")


def hit_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    _check(k)
    rel = set(relevant)
    return 1.0 if any(r in rel for r in retrieved[:k]) else 0.0


def recall_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    _check(k)
    rel = set(relevant)
    if not rel:
        raise ValueError("recall is undefined without relevant items")
    return len(set(retrieved[:k]) & rel) / len(rel)


def precision_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    _check(k)
    rel = set(relevant)
    return len(set(retrieved[:k]) & rel) / k


def reciprocal_rank(retrieved: Sequence[str], relevant: Iterable[str]) -> float:
    rel = set(relevant)
    for rank, r in enumerate(retrieved, start=1):
        if r in rel:
            return 1.0 / rank
    return 0.0


def first_relevant_rank(retrieved: Sequence[str], relevant: Iterable[str]) -> int | None:
    """1-based rank of the first relevant item, or None. Used to trace misses to top-K truncation."""
    rel = set(relevant)
    for rank, r in enumerate(retrieved, start=1):
        if r in rel:
            return rank
    return None


def dcg_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    _check(k)
    rel = set(relevant)
    return sum(1.0 / math.log2(rank + 1) for rank, r in enumerate(retrieved[:k], start=1) if r in rel)


def ndcg_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    _check(k)
    rel = set(relevant)
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(rel), k) + 1))
    return dcg_at_k(retrieved, rel, k) / ideal if ideal else 0.0


@dataclass(frozen=True)
class RankingScores:
    n: int
    k: int
    hit: float
    recall: float
    precision: float
    mrr: float
    ndcg: float
    top1_hits: int

    def as_dict(self) -> dict[str, float | int]:
        return {
            "n": self.n, "k": self.k, f"hit@{self.k}": self.hit, f"recall@{self.k}": self.recall,
            f"precision@{self.k}": self.precision, "mrr": self.mrr, f"ndcg@{self.k}": self.ndcg,
            "top1_hits": self.top1_hits,
        }


def evaluate_rankings(rankings: Sequence[tuple[Sequence[str], Iterable[str]]], k: int) -> RankingScores:
    """Mean metrics over (retrieved, relevant) pairs. Pairs with no relevant items are skipped.

    MRR is computed over the full retrieved list, not only the top K, so it still
    rewards a relevant item found at rank K+1.
    """
    _check(k)
    rows = [(dedupe(ret), set(rel)) for ret, rel in rankings]
    rows = [(ret, rel) for ret, rel in rows if rel]
    if not rows:
        raise ValueError("no answerable questions to score")
    n = len(rows)

    def mean(values: Iterable[float]) -> float:
        return sum(values) / n

    return RankingScores(
        n=n,
        k=k,
        hit=mean(hit_at_k(r, s, k) for r, s in rows),
        recall=mean(recall_at_k(r, s, k) for r, s in rows),
        precision=mean(precision_at_k(r, s, k) for r, s in rows),
        mrr=mean(reciprocal_rank(r, s) for r, s in rows),
        ndcg=mean(ndcg_at_k(r, s, k) for r, s in rows),
        top1_hits=sum(int(hit_at_k(r, s, 1)) for r, s in rows),
    )
