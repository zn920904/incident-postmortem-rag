"""FastAPI service with a fake pipeline: authentication, validation, monitoring hooks."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from pmrag.api import create_app
from pmrag.config import Settings
from pmrag.monitor import Monitor
from pmrag.pipeline import REFUSAL, Answer, ContextBlock
from tests.test_monitor import baseline_result

KEY = "test-key-not-a-secret"
SETTINGS = Settings.from_env({"API_KEY": KEY})
BLOCK = ContextBlock("PM-001#root-cause", "PM-001: Inventory", "Root cause", "text")


class FakeRetriever:
    def search(self, question, n=20):
        from pmrag.retrieval import Hit

        return [Hit("PM-001#root-cause/0", "PM-001#root-cause", "PM-001", "t", 0.7),
                Hit("PM-001#root-cause/1", "PM-001#root-cause", "PM-001", "t", 0.6),
                Hit("PM-002#summary/0", "PM-002#summary", "PM-002", "t", 0.5)]


class FakeSection:
    heading = "Root cause"


class FakeDoc:
    title = "Inventory double-decrement"


class FakePipeline:
    k = 4
    retriever = FakeRetriever()
    sections = {"PM-001#root-cause": (FakeDoc(), FakeSection()), "PM-002#summary": (FakeDoc(), FakeSection())}

    def __init__(self, mode="answer"):
        self.mode = mode

    def answer(self, question):
        if self.mode == "error":
            raise ConnectionError("ollama down")
        if self.mode == "empty":
            return Answer(question, REFUSAL, True, [], [], [], 2.0, 0.0, None)
        return Answer(question, "The worker retried twice [PM-001#root-cause].", False, [BLOCK],
                      ["PM-001#root-cause"], ["PM-001#root-cause"], 30.0, 20000.0, 0.62)


def client(mode="answer", ready=lambda: {"index": {"ok": True}}, index_problem=None):
    from pmrag.monitor import derive_thresholds

    mon = Monitor(derive_thresholds(baseline_result(), "synthetic"))
    app = create_app(settings=SETTINGS, pipeline=FakePipeline(mode), monitor=mon, ready=ready,
                     index_problem=index_problem)
    return TestClient(app), mon


def ask(c, question="Why did checkout time out?", key=KEY):
    return c.post("/ask", json={"question": question}, headers={"X-API-Key": key} if key else {})


def test_health_needs_no_key():
    c, _ = client()
    with c:
        assert c.get("/health").json() == {"status": "ok"}


@pytest.mark.parametrize("key", [None, "wrong"])
def test_ask_and_metrics_require_the_key(key):
    c, _ = client()
    with c:
        assert ask(c, key=key).status_code == 401
        assert c.get("/metrics", headers={"X-API-Key": key} if key else {}).status_code == 401


def test_ask_returns_answer_with_citations():
    c, mon = client()
    with c:
        r = ask(c)
    assert r.status_code == 200
    body = r.json()
    assert body["citations"] == ["PM-001#root-cause"] and not body["refused"]
    assert body["context_sections"] == ["PM-001#root-cause"] and body["alerts_firing"] == []
    assert mon.totals["requests"] == 1


def test_question_is_validated():
    c, _ = client()
    with c:
        assert ask(c, question="").status_code == 422
        assert ask(c, question="x" * 2001).status_code == 422


def test_empty_retrieval_is_a_200_refusal_but_fires_the_alert():
    c, _ = client(mode="empty")
    with c:
        r = ask(c)
        metrics = c.get("/metrics", headers={"X-API-Key": KEY}).json()
    assert r.status_code == 200 and r.json()["refused"]  # looks like a normal refusal to the caller
    assert "empty_retrieval_rate" in r.json()["alerts_firing"]
    assert metrics["totals"]["empty_retrieval"] == 1
    assert metrics["served"]["context"] == "incidents" and metrics["served"]["method"] == "dense"


def test_backend_failure_is_a_503_and_counted():
    c, mon = client(mode="error")
    with c:
        r = ask(c)
    assert r.status_code == 503 and "error_rate" in mon.active


def test_ready_reports_failing_checks():
    c, _ = client(ready=lambda: {"ollama": {"ok": False, "error": "ConnectError"}})
    with c:
        r = c.get("/ready")
    assert r.status_code == 503 and r.json()["detail"]["ollama"]["ok"] is False


def test_refuses_to_start_without_api_key():
    from pmrag.monitor import derive_thresholds

    app = create_app(settings=Settings.from_env({}), pipeline=FakePipeline(),
                     monitor=Monitor(derive_thresholds(baseline_result(), "synthetic")))
    with pytest.raises(RuntimeError, match="API_KEY"):
        with TestClient(app):
            pass


def test_search_returns_sections_without_the_llm():
    c, mon = client()
    with c:
        r = c.post("/search", json={"question": "Why did checkout time out?"}, headers={"X-API-Key": KEY})
        assert c.post("/search", json={"question": "Why did checkout time out?"}).status_code == 401
    body = r.json()
    assert r.status_code == 200
    assert [s["section_id"] for s in body["sections"]] == ["PM-001#root-cause", "PM-002#summary"]
    assert body["sections"][0]["score"] == 0.7  # best chunk of the section
    assert mon.totals["requests"] == 0          # /search is not part of the /ask monitor


def test_pinned_retriever_always_runs_on_the_same_thread():
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from pmrag.api import PinnedRetriever

    class Recorder:
        name = "dense"
        threads: set = set()

        def search(self, query, n=20):
            self.threads.add(threading.get_ident())
            return [query, n]

    inner = Recorder()
    pinned = PinnedRetriever(inner)
    with ThreadPoolExecutor(max_workers=4) as pool:   # many request threads
        results = list(pool.map(lambda i: pinned.search(f"q{i}", n=5), range(20)))
    assert results[3] == ["q3", 5] and pinned.name == "dense"
    assert len(inner.threads) == 1


def test_index_built_with_another_model_is_refused_loudly():
    c, mon = client(index_problem="the index was built with 'other-model'")
    with c:
        r = ask(c)
        s = c.post("/search", json={"question": "Why did checkout time out?"}, headers={"X-API-Key": KEY})
    assert r.status_code == 503 and "other-model" in r.json()["detail"]
    assert s.status_code == 503
    assert "error_rate" in mon.active   # pages on the first request instead of after ten
