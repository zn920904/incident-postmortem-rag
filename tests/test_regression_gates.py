"""Regression gates against eval/baseline.json (`make gate`; runs in CI).

Retrieval is re-measured live on the golden set (needs the embedding and cross-encoder
models and a built index: `make index`). Generation is replayed from the committed
results, so no LLM is needed. See pmrag/gates.py for the rules.

A missing index, baseline or result file fails the gate; nothing here is skipped."""

from __future__ import annotations

import json

import pytest

from pmrag import gates

pytestmark = pytest.mark.gate


@pytest.fixture(scope="module")
def baseline():
    try:
        return gates.load_baseline()
    except gates.GateError as exc:
        pytest.fail(f"{exc}. Write it with `make baseline` and commit it.")


@pytest.fixture(scope="module")
def golden():
    from pmrag.golden import load_questions

    return load_questions(gates.GOLDEN_SET)


@pytest.fixture(scope="module")
def factory():
    from pmrag.config import Settings
    from pmrag.evaluate import RetrieverFactory

    f = RetrieverFactory(Settings.from_env())
    try:
        f.dense()
    except SystemExit as exc:
        pytest.fail(f"{exc} (CI builds it with `make index`)")
    return f


def test_baseline_covers_every_method_and_run(baseline):
    assert set(baseline["retrieval"]["methods"]) == set(gates.RETRIEVAL_METHODS)
    assert set(baseline["generation"]["runs"]) == set(gates.GENERATION_RUNS)


@pytest.mark.parametrize("method", gates.RETRIEVAL_METHODS)
def test_retrieval_gate(method, baseline, golden, factory):
    from pmrag.evaluate import _chunk_config, evaluate_retrieval
    from pmrag.config import Settings

    settings = Settings.from_env()
    current = evaluate_retrieval(factory(method), golden, k=baseline["retrieval"]["k"], repeats=1, warmup=1)
    current["config"] = {"embedding_model": settings.embedding_model, **_chunk_config()}
    report = gates.check_retrieval(method, current, baseline)
    print(report)
    if not report.ok:
        recorded = json.loads(gates.retrieval_result_path(method).read_text())
        moved = "\n".join(gates.rank_changes(current, recorded)) or "(no rank changes)"
        pytest.fail(f"{report}\nper-question changes against the recorded run:\n{moved}")


@pytest.mark.parametrize("run", gates.GENERATION_RUNS)
def test_generation_gate(run, baseline):
    try:
        result = json.loads(gates.generation_result_path(run).read_text())
    except FileNotFoundError:
        pytest.fail(f"results/generation/{run}.json is missing")
    report = gates.check_generation(run, result, baseline, gates.golden_question_ids())
    print(report)
    assert report.ok, str(report)
