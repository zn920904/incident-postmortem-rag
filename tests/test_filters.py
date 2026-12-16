"""Metadata filters: resolution to incident ids, and every retriever honouring them."""

from __future__ import annotations

import pytest

from pmrag.chunking import chunk_corpus
from pmrag.filters import Filters, catalog, matching_doc_ids, validate
from pmrag.retrieval import BM25Retriever, DenseRetriever, HybridRetriever, IndexedChunk, RerankRetriever


@pytest.fixture(scope="module")
def by_id(docs):
    return {d.id: d for d in docs}


@pytest.fixture(scope="module")
def bm25(docs):
    return BM25Retriever([IndexedChunk(c.chunk_id, c.section_id, c.doc_id, c.text) for c in chunk_corpus(docs)])


def test_no_filters_means_search_everything(by_id):
    assert matching_doc_ids(by_id, Filters()) is None
    assert Filters.of([], None).empty


def test_service_filter_matches_any_listed_service_exactly(by_id):
    ids = matching_doc_ids(by_id, Filters.of(["orders-db"]))
    assert ids and all("orders-db" in by_id[i].services for i in ids)
    # exact names: the replica is a different service
    assert not any("orders-db-replica" in by_id[i].services and "orders-db" not in by_id[i].services for i in ids)


def test_values_within_a_field_are_alternatives_and_fields_combine(by_id):
    either = matching_doc_ids(by_id, Filters.of(["kafka", "search-service"]))
    assert either == matching_doc_ids(by_id, Filters.of(["kafka"])) | matching_doc_ids(by_id, Filters.of(["search-service"]))
    both = matching_doc_ids(by_id, Filters.of(["checkout-api"], ["SEV1"]))
    assert both and all(by_id[i].severity == "SEV1" and "checkout-api" in by_id[i].services for i in both)


def test_a_filter_can_match_nothing(by_id):
    sev3 = matching_doc_ids(by_id, Filters.of(None, ["SEV3"]))
    sev1_only_svc = next(s for s in catalog(by_id)["services"]
                         if all(by_id[i].severity == "SEV1" for i in by_id if s in by_id[i].services))
    assert matching_doc_ids(by_id, Filters.of([sev1_only_svc], ["SEV3"])) == frozenset()
    assert sev3


def test_unknown_values_are_reported(by_id):
    assert validate(Filters.of(["checkout-api"], ["SEV2"]), by_id) == []
    problems = validate(Filters.of(["checkout"], ["P1"]), by_id)
    assert problems == ["unknown service 'checkout'", "unknown severity 'P1' (use one of SEV1, SEV2, SEV3)"]


def test_catalog_counts_incidents(by_id):
    c = catalog(by_id)
    assert sum(c["severity"].values()) == len(by_id)
    assert c["services"]["orders-db"] == len(matching_doc_ids(by_id, Filters.of(["orders-db"])))


QUERY = "database ran out of disk space"


def test_dense_search_returns_only_allowed_incidents(hashing_store):
    allowed = frozenset({"PM-002", "PM-014"})
    hits = DenseRetriever(hashing_store).search(QUERY, n=20, doc_ids=allowed)
    assert hits and {h.doc_id for h in hits} <= allowed
    assert DenseRetriever(hashing_store).search(QUERY, n=20, doc_ids=frozenset()) == []


def test_bm25_search_returns_only_allowed_incidents(bm25):
    allowed = frozenset({"PM-007", "PM-024"})
    hits = bm25.search("kafka consumer lag", n=20, doc_ids=allowed)
    assert hits and {h.doc_id for h in hits} <= allowed


def test_hybrid_and_rerank_pass_the_filter_down(hashing_store, bm25):
    allowed = frozenset({"PM-002"})
    dense = DenseRetriever(hashing_store)
    hybrid = HybridRetriever(dense, bm25)
    assert {h.doc_id for h in hybrid.search(QUERY, n=10, doc_ids=allowed)} == allowed
    rerank = RerankRetriever(dense, lambda pairs: [len(t) for _, t in pairs])
    assert {h.doc_id for h in rerank.search(QUERY, n=10, doc_ids=allowed)} == allowed


def test_filter_evaluation_runs_end_to_end(bm25, docs):
    from pathlib import Path

    from pmrag.config import Settings
    from pmrag.filter_eval import render, run
    from pmrag.golden import load_questions

    golden = load_questions(Path(__file__).parent.parent / "eval" / "golden_set.yaml")
    result = run(Settings.from_env({}), ["bm25"], lambda m: bm25, golden, {d.id: d for d in docs}, k=4, repeats=1)
    paged = result["groups"]["paged-service"]
    assert len(paged["questions"]) == 14
    assert all(0 < q["incidents_in_scope"] < 30 for q in paged["questions"].values())
    m = paged["methods"]["bm25"]
    assert set(m) == {"unfiltered", "filtered", "per_question"} and m["filtered"]["n"] == 14
    # G-23: the orders-db filter keeps 3 of its 4 relevant incidents in scope
    assert result["groups"]["history"]["questions"]["G-23"]["filters"]["services"] == ["orders-db"]
    report = render(result)
    assert "## paged-service (14 questions" in report and "| G-23 | orders-db |" in report
