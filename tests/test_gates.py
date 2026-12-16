"""Unit tests for the gate logic, on synthetic results (no models, no LLM).

These check that each gate rule actually fails when it should; the gates themselves run
in tests/test_regression_gates.py."""

from __future__ import annotations

import copy

import pytest

from pmrag import gates
from pmrag.evaluate import summarize_generation
from pmrag.pipeline import REFUSAL

IDENTITY = {"gen_model": "gen", "judge_model": "judge", "prompt_version": "p1",
            "judge_prompt_version": "j1", "verify_prompt_version": "v1", "k": 4}


def retrieval_result(recall=0.5, hit=0.6, mrr=0.4, k=4, config=None):
    return {"k": k, "config": config or {"embedding_model": "m", "chunk_size": 500},
            "overall": {f"recall@{k}": recall, f"hit@{k}": hit, "mrr": mrr},
            "questions": [{"id": "G-01", "first_relevant_rank": 2}]}


def retrieval_baseline(**scores):
    base = {"recall@4": 0.5, "hit@4": 0.6, "mrr": 0.4, **scores}
    return {"retrieval": {"k": 4, "config": {"embedding_model": "m", "chunk_size": 500},
                          "tolerance": 0.05, "methods": {"dense": base}}}


def test_retrieval_gate_passes_within_tolerance():
    report = gates.check_retrieval("dense", retrieval_result(recall=0.46), retrieval_baseline())
    assert report.ok, str(report)


def test_retrieval_gate_fails_beyond_tolerance():
    report = gates.check_retrieval("dense", retrieval_result(recall=0.44), retrieval_baseline())
    assert not report.ok
    assert any(f.startswith("recall@4") for f in report.failures)


def test_retrieval_gate_fails_on_config_change():
    current = retrieval_result(config={"embedding_model": "other", "chunk_size": 500})
    report = gates.check_retrieval("dense", current, retrieval_baseline())
    assert any("embedding_model" in f for f in report.failures)


def test_retrieval_gate_fails_without_baseline_for_method():
    assert not gates.check_retrieval("bm25", retrieval_result(), retrieval_baseline()).ok


def test_rank_changes_lists_moved_questions():
    now = {"questions": [{"id": "G-01", "first_relevant_rank": 5}, {"id": "G-02", "first_relevant_rank": None}]}
    before = {"questions": [{"id": "G-01", "first_relevant_rank": 2}, {"id": "G-02", "first_relevant_rank": None}]}
    assert gates.rank_changes(now, before) == ["G-01: first relevant rank 2 -> 5"]


def _row(qid, answerable, answer, context=("PM-001#root-cause",), faithfulness=1.0, correctness=1.0):
    from pmrag.pipeline import is_refusal, parse_citations

    refused = is_refusal(answer)
    cites = parse_citations(answer)
    row = {"id": qid, "use_case": "debug-symptom", "answerable": answerable, "answer": answer,
           "refused": refused, "context_sections": list(context), "citations": cites,
           "invalid_citations": [c for c in cites if c not in context],
           "generation_ms": 1000.0, "faithfulness": None if refused else faithfulness, "judge_errors": 0,
           "claims": [] if refused else [{"claim": "x", "supported": True}]}
    if answerable:
        row.update({"cites_relevant_section": True, "correctness": correctness, "correctness_judge_errors": 0})
    return row


def generation_result(rows=None):
    rows = rows or [
        _row("G-01", True, "The pool was exhausted [PM-001#root-cause]."),
        _row("G-02", True, "Disk filled up [PM-001#root-cause].", correctness=0.5),
        _row("G-03", False, REFUSAL),
    ]
    return {**IDENTITY, "method": "dense", "questions": rows, "summary": summarize_generation(rows)}


def generation_baseline(result):
    s = result["summary"]
    return {"generation": {"tolerance": dict(gates.GENERATION_TOLERANCE),
                           "runs": {"golden_dense": {m: s[m] for m in gates.GENERATION_TOLERANCE}}}}


def check(result, baseline=None):
    baseline = baseline or generation_baseline(result)
    return gates.check_generation("golden_dense", result, baseline, ["G-01", "G-02", "G-03"], identity=IDENTITY)


def test_generation_gate_passes_on_consistent_results():
    report = check(generation_result())
    assert report.ok, str(report)


def test_generation_gate_fails_when_prompt_changed_without_rerun():
    result = generation_result()
    report = gates.check_generation("golden_dense", result, generation_baseline(result), ["G-01", "G-02", "G-03"],
                                    identity={**IDENTITY, "prompt_version": "p2"})
    assert any("prompt_version" in f for f in report.failures)


def test_generation_gate_fails_when_refusal_detection_drifts():
    result = generation_result()
    result["questions"][2]["refused"] = False  # recorded outcome no longer what the code computes
    assert any("refusal detection" in f for f in check(result).failures)


def test_generation_gate_fails_when_citation_parsing_drifts():
    result = generation_result()
    result["questions"][0]["citations"] = []
    assert any("citations now parse" in f for f in check(result).failures)


def test_generation_gate_fails_on_edited_summary():
    result = generation_result()
    baseline = generation_baseline(result)
    result["summary"]["faithfulness_mean"] = 0.99
    assert any("stored summary" in f for f in check(result, baseline).failures)


def test_generation_gate_fails_when_scores_regress():
    good = generation_result()
    baseline = generation_baseline(good)
    rows = copy.deepcopy(good["questions"])
    rows[0]["correctness"] = 0.0  # correctness mean 0.75 -> 0.25
    bad = {**good, "questions": rows, "summary": summarize_generation(rows)}
    assert any(f.startswith("correctness_mean") for f in check(bad, baseline).failures)


def test_generation_gate_fails_when_a_negative_is_answered():
    good = generation_result()
    baseline = generation_baseline(good)
    baseline["generation"]["tolerance"]["negative_correct_refusals"] = 0
    rows = good["questions"][:2] + [_row("G-03", False, "It was caused by a bad deploy [PM-001#root-cause].")]
    bad = {**good, "questions": rows, "summary": summarize_generation(rows)}
    assert any(f.startswith("negative_correct_refusals") for f in check(bad, baseline).failures)


def test_generation_gate_fails_on_missing_question():
    good = generation_result()
    rows = good["questions"][:2]
    partial = {**good, "questions": rows, "summary": summarize_generation(rows)}
    assert any("questions differ" in f for f in check(partial, generation_baseline(good)).failures)


def test_missing_baseline_is_an_error(tmp_path):
    with pytest.raises(gates.GateError, match="not found"):
        gates.load_baseline(tmp_path / "baseline.json")


def test_tolerances_cover_every_gated_metric():
    from pmrag.evaluate import summarize_generation as summarize

    keys = summarize([_row("G-01", True, "x [PM-001#root-cause]")]).keys()
    assert set(gates.GENERATION_TOLERANCE) <= set(keys)
    assert gates.HIGHER_IS_BETTER <= set(gates.GENERATION_TOLERANCE)


def test_context_diffs_flags_changed_contexts():
    rows = [{"id": "G-01", "context_sections": ["PM-001#summary", "PM-002#summary"]},
            {"id": "G-02", "context_sections": ["PM-003#summary"]}]
    selected = {"G-01": ["PM-001#summary", "PM-002#summary"], "G-02": ["PM-004#summary"]}
    assert gates.context_diffs(rows, selected) == [
        "G-02: context now ['PM-004#summary'], recorded ['PM-003#summary']"]


def test_index_uses_exact_search_settings(hashing_store):
    meta = hashing_store._collection.metadata
    assert meta["hnsw:search_ef"] >= 100 and meta["hnsw:space"] == "cosine"


def test_exactness_report_is_clean_with_exact_settings(hashing_store, docs):
    from pmrag.golden import load_questions
    from tests.conftest import HashingEmbeddings

    questions = load_questions(gates.GOLDEN_SET)
    lines, meta = gates.exactness_report(hashing_store, HashingEmbeddings(), questions, n=20)
    assert lines == [], lines
    assert meta["hnsw:search_ef"] == 200


def test_index_records_its_embedding_model(hashing_store):
    from pmrag.config import Settings
    from pmrag.index import embedding_mismatch

    assert hashing_store._collection.metadata["embedding_model"] == Settings.from_env({}).embedding_model
    assert embedding_mismatch(hashing_store, Settings.from_env({})) is None
    other = Settings.from_env({"EMBEDDING_MODEL": "sentence-transformers/paraphrase-MiniLM-L3-v2"})
    assert "paraphrase-MiniLM-L3-v2" in embedding_mismatch(hashing_store, other)


def test_opening_an_index_keeps_the_model_it_was_built_with():
    """The check relies on Chroma keeping a collection's creation metadata when it is
    opened again with different metadata; if a Chroma upgrade changes that, this fails."""
    import uuid

    import chromadb

    from pmrag.config import Settings
    from pmrag.index import embedding_mismatch, open_store
    from tests.conftest import HashingEmbeddings

    client = chromadb.EphemeralClient()
    name = f"keep-{uuid.uuid4().hex[:8]}"
    built = Settings.from_env({"CHROMA_COLLECTION": name, "EMBEDDING_MODEL": "model-a"})
    open_store(built, HashingEmbeddings(), client)
    served = Settings.from_env({"CHROMA_COLLECTION": name, "EMBEDDING_MODEL": "model-b"})
    reopened = open_store(served, HashingEmbeddings(), client)
    assert reopened._collection.metadata["embedding_model"] == "model-a"
    assert "model-a" in embedding_mismatch(reopened, served)
