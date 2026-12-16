import json

import pytest

from pmrag import evaluate
from pmrag.golden import Question
from pmrag.retrieval import DenseRetriever, Hit, rank_sections


def test_index_contains_every_chunk(hashing_store, docs):
    from pmrag.chunking import chunk_corpus

    assert hashing_store._collection.count() == len(chunk_corpus(docs))


def test_dense_retriever_finds_exact_wording(hashing_store):
    hits = DenseRetriever(hashing_store).search("max_slot_wal_keep_size cdc_analytics_v1 replication slot", n=5)
    assert hits[0].doc_id == "PM-002"
    assert hits[0].score >= hits[-1].score
    assert all(0.0 <= h.score <= 1.0 for h in hits)


def test_rank_sections_collapses_chunks_of_one_section():
    hits = [Hit(f"S{i}/0", sid, "PM-001", "", 1.0) for i, sid in enumerate(["a", "a", "b", "a", "c"])]
    assert rank_sections(hits) == ["a", "b", "c"]


class StubRetriever:
    """Returns a fixed ranking per question, so evaluation can be checked by hand."""

    name = "stub"

    def __init__(self, rankings: dict[str, list[str]]):
        self.rankings = rankings
        self.calls = 0

    def search(self, query: str, n: int = 20, doc_ids=None) -> list[Hit]:
        self.calls += 1
        return [Hit(f"{s}/0", s, s.split("#")[0], "", 1.0 - i / 100) for i, s in enumerate(self.rankings[query])]


QUESTIONS = [
    Question("G-01", "debug-symptom", "q1", "a", ("PM-001#root-cause", "PM-001#resolution")),
    Question("G-02", "debug-error", "q2", "a", ("PM-002#root-cause",)),
    Question("G-03", "negative", "q3", "a", ()),
]
RANKINGS = {
    # relevant at ranks 1 and 5 -> recall@4 = 0.5, RR = 1
    "q1": ["PM-001#root-cause", "PM-009#summary", "PM-003#impact", "PM-004#timeline", "PM-001#resolution"],
    # relevant at rank 2 (after de-duplication) -> recall@4 = 1, RR = 0.5
    "q2": ["PM-005#summary", "PM-005#summary", "PM-002#root-cause"],
    "q3": ["PM-010#summary"],
}


def test_evaluate_retrieval_scores_by_hand():
    retriever = StubRetriever(RANKINGS)
    result = evaluate.evaluate_retrieval(retriever, QUESTIONS, k=4, repeats=2, warmup=1)
    o = result["overall"]
    assert o["n"] == 2
    assert o["recall@4"] == pytest.approx(0.75)
    assert o["mrr"] == pytest.approx(0.75)
    assert o["top1_hits"] == 1
    assert set(result["by_use_case"]) == {"debug-symptom", "debug-error"}
    rows = {r["id"]: r for r in result["questions"]}
    assert rows["G-01"]["first_relevant_rank"] == 1
    assert rows["G-02"]["first_relevant_rank"] == 2
    assert "first_relevant_rank" not in rows["G-03"]  # negatives are not scored on retrieval
    assert retriever.calls == 1 + 3 * 2  # warmup + repeats per question


def test_holdout_requires_final_flag():
    with pytest.raises(SystemExit, match="--final"):
        evaluate.load_set("holdout", final=False)
    assert len(evaluate.load_set("holdout", final=True)) == 12


def test_percentile_nearest_rank():
    values = list(range(1, 21))  # 1..20
    assert evaluate.percentile(values, 50) == 10
    assert evaluate.percentile(values, 95) == 19
    assert evaluate.percentile([7.0], 95) == 7.0


def test_cli_writes_result_without_absolute_paths(tmp_path, monkeypatch, docs):
    from pmrag.golden import load_questions

    golden = load_questions(evaluate.EVAL_DIR / "golden_set.yaml")
    rankings = {q.question: list(q.relevant_sections) or ["PM-001#summary"] for q in golden}
    monkeypatch.setattr(evaluate, "RESULTS_DIR", tmp_path)
    code = evaluate.main(["retrieval", "--method", "stub", "--repeats", "1"],
                         retriever_factory=lambda method, settings: StubRetriever(rankings))
    assert code == 0
    out = tmp_path / "retrieval" / "golden_stub.json"
    data = json.loads(out.read_text())
    assert data["overall"]["recall@4"] == 1.0  # the stub returns exactly the labels
    assert "/Users/" not in out.read_text() and "/home/" not in out.read_text()
