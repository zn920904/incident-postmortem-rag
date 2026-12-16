import pytest

from pmrag import evaluate
from pmrag.chunking import chunk_corpus
from pmrag.retrieval import (
    BM25Retriever,
    DenseRetriever,
    Hit,
    HybridRetriever,
    IndexedChunk,
    RerankRetriever,
    rank_sections,
    rrf_fuse,
    tokenize,
    weighted_fuse,
)


def hit(cid: str, score: float = 1.0) -> Hit:
    return Hit(cid, cid.split("/")[0], cid.split("#")[0], f"text of {cid}", score)


@pytest.fixture(scope="module")
def bm25(docs):
    return BM25Retriever([IndexedChunk(c.chunk_id, c.section_id, c.doc_id, c.text) for c in chunk_corpus(docs)])


def test_tokenize_keeps_identifiers_and_their_parts():
    tokens = tokenize("max.poll.interval.ms exceeded; nf_conntrack table full; x509: certificate")
    assert "max.poll.interval.ms" in tokens and "poll" in tokens and "interval" in tokens
    assert "nf_conntrack" in tokens and "conntrack" in tokens
    assert "x509" in tokens and "certificate" in tokens


def test_tokenize_drops_stopwords():
    assert tokenize("What was the cause of this?") == ["cause"]


def test_bm25_ranks_exact_identifier_first(bm25):
    hits = bm25.search("max_slot_wal_keep_size", n=5)
    assert hits and hits[0].doc_id == "PM-002"
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


def test_bm25_returns_nothing_for_unknown_words(bm25):
    assert bm25.search("zzzz qqqq", n=5) == []


def test_rrf_by_hand():
    # a: rank 1 in list 1 and rank 2 in list 2 -> 1/61 + 1/62
    # b: rank 2 in list 1 -> 1/62;   c: rank 1 in list 2 -> 1/61
    fused = rrf_fuse([[hit("a"), hit("b")], [hit("c"), hit("a")]], k=60)
    assert [h.chunk_id for h in fused] == ["a", "c", "b"]
    assert fused[0].score == pytest.approx(1 / 61 + 1 / 62)


def test_weighted_fusion_by_hand():
    dense = [hit("a", 0.9), hit("b", 0.5), hit("c", 0.1)]   # normalised: a 1.0, b 0.5, c 0.0
    sparse = [hit("c", 10.0), hit("b", 5.0)]                # normalised: c 1.0, b 0.0
    fused = weighted_fuse(dense, sparse, alpha=0.5)
    scores = {h.chunk_id: h.score for h in fused}
    assert scores == pytest.approx({"a": 0.5, "b": 0.25, "c": 0.5})
    assert [h.chunk_id for h in fused][:2] == ["a", "c"]  # tie broken by chunk id


class ListRetriever:
    def __init__(self, name, hits):
        self.name, self.hits = name, hits

    def search(self, query, n=20, doc_ids=None):
        return self.hits[:n]


def test_hybrid_retriever_modes_and_names():
    dense = ListRetriever("dense", [hit("PM-001#summary/0"), hit("PM-002#summary/0")])
    sparse = ListRetriever("bm25", [hit("PM-002#summary/0"), hit("PM-003#summary/0")])
    rrf = HybridRetriever(dense, sparse)
    assert rrf.name == "hybrid"
    assert rrf.search("q")[0].chunk_id == "PM-002#summary/0"  # found by both
    assert HybridRetriever(dense, sparse, mode="weighted").name == "hybrid-weighted"
    with pytest.raises(ValueError):
        HybridRetriever(dense, sparse, mode="max")


def test_rerank_reorders_by_cross_encoder_score():
    base = ListRetriever("dense", [hit("PM-001#summary/0"), hit("PM-001#root-cause/0"), hit("PM-002#impact/0")])
    seen = []

    def score_pairs(pairs):
        seen.extend(pairs)
        return [0.1 if "summary" in t else 5.0 if "root-cause" in t else -2.0 for _, t in pairs]

    rr = RerankRetriever(base, score_pairs, pool=3)
    hits = rr.search("why?")
    assert rr.name == "rerank"
    assert [h.chunk_id for h in hits] == ["PM-001#root-cause/0", "PM-001#summary/0", "PM-002#impact/0"]
    assert hits[0].score == 5.0
    assert seen[0] == ("why?", "text of PM-001#summary/0")
    assert RerankRetriever(ListRetriever("hybrid", []), score_pairs).name == "hybrid-rerank"
    assert RerankRetriever(ListRetriever("hybrid", []), score_pairs).search("q") == []


def test_hybrid_with_real_bm25_and_hashing_dense(hashing_store, bm25):
    hybrid = HybridRetriever(DenseRetriever(hashing_store), bm25)
    sections = rank_sections(hybrid.search("ERR max number of clients reached Redis maxclients", n=20))
    assert any(s.startswith("PM-003#") for s in sections[:4])


def test_compare_table_lists_every_method():
    def result(method, recall, p50):
        return {
            "set": "golden", "method": method, "k": 4,
            "overall": {"n": 2, "recall@4": recall, "hit@4": 1.0, "top1_hits": 1, "mrr": 0.5, "ndcg@4": 0.4},
            "latency_ms": {"p50": p50, "p95": p50 * 2},
            "by_use_case": {"debug-error": {"n": 2, "recall@4": recall}},
            "questions": [{"id": "G-10", "use_case": "debug-error", "first_relevant_rank": 3},
                          {"id": "G-25", "use_case": "negative"}],
        }

    table = evaluate.compare_table([result("dense", 0.5, 30.0), result("rerank", 0.75, 120.0),
                                    result("bm25", 0.4, 0.8)])
    assert "| bm25 | 0.400 |" in table and "<0.1x" in table  # 0.8 / 30 is not shown as 0.0x
    assert "| dense | 0.500 |" in table and "| rerank | 0.750 |" in table
    assert "4.0x" in table                       # 120 / 30
    assert "| G-10 debug-error | 3 | 3 |" in table
    assert "G-25" not in table                   # negatives have no rank row
