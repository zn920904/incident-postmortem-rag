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
    last_doc_ids = None

    def search(self, question, n=20, doc_ids=None):
        from pmrag.retrieval import Hit

        FakeRetriever.last_doc_ids = doc_ids

        return [Hit("PM-001#root-cause/0", "PM-001#root-cause", "PM-001", "t", 0.7),
                Hit("PM-001#root-cause/1", "PM-001#root-cause", "PM-001", "t", 0.6),
                Hit("PM-002#summary/0", "PM-002#summary", "PM-002", "t", 0.5)]


class FakeSection:
    heading = "Root cause"
    text = "A retry without an idempotency key decremented stock twice."


class FakeDoc:
    title = "Inventory double-decrement"

    def __init__(self, services=("checkout-api",), severity="SEV2"):
        self.services, self.severity = services, severity


class FakePipeline:
    k = 4
    retriever = FakeRetriever()
    sections = {"PM-001#root-cause": (FakeDoc(), FakeSection()), "PM-002#summary": (FakeDoc(), FakeSection())}
    docs = {"PM-001": FakeDoc(("checkout-api", "redis-cache"), "SEV2"),
            "PM-002": FakeDoc(("orders-db", "checkout-api"), "SEV1")}

    def __init__(self, mode="answer"):
        self.mode = mode
        self.last_doc_ids = "not called"

    def answer(self, question, doc_ids=None):
        self.last_doc_ids = doc_ids
        if self.mode == "error":
            raise ConnectionError("ollama down")
        if self.mode == "empty":
            return Answer(question, REFUSAL, True, [], [], [], 2.0, 0.0, None)
        return Answer(question, "The worker retried twice [PM-001#root-cause].", False, [BLOCK],
                      ["PM-001#root-cause"], ["PM-001#root-cause"], 30.0, 20000.0, 0.62)


def client(mode="answer", ready=lambda: {"index": {"ok": True}}, index_problem=None):
    from pmrag.monitor import derive_thresholds

    mon = Monitor(derive_thresholds(baseline_result(), "synthetic"))
    pipe = FakePipeline(mode)
    app = create_app(settings=SETTINGS, pipeline=pipe, monitor=mon, ready=ready,
                     index_problem=index_problem)
    client.pipeline = pipe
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

        def search(self, query, n=20, doc_ids=None):
            self.threads.add(threading.get_ident())
            return [query, n, doc_ids]

    inner = Recorder()
    pinned = PinnedRetriever(inner)
    with ThreadPoolExecutor(max_workers=4) as pool:   # many request threads
        results = list(pool.map(lambda i: pinned.search(f"q{i}", n=5), range(20)))
    assert results[3] == ["q3", 5, None] and pinned.name == "dense"
    assert len(inner.threads) == 1


def test_index_built_with_another_model_is_refused_loudly():
    c, mon = client(index_problem="the index was built with 'other-model'")
    with c:
        r = ask(c)
        s = c.post("/search", json={"question": "Why did checkout time out?"}, headers={"X-API-Key": KEY})
    assert r.status_code == 503 and "other-model" in r.json()["detail"]
    assert s.status_code == 503
    assert "error_rate" in mon.active   # pages on the first request instead of after ten


def post(c, path, **body):
    return c.post(path, json={"question": "Why did checkout time out?", **body}, headers={"X-API-Key": KEY})


def test_filters_reach_the_pipeline_and_are_echoed():
    c, mon = client()
    with c:
        r = post(c, "/ask", services=["orders-db"], severity=["SEV1"])
    body = r.json()
    assert r.status_code == 200
    assert client.pipeline.last_doc_ids == frozenset({"PM-002"})
    assert body["filters"] == {"services": ["orders-db"], "severity": ["SEV1"]} and body["incidents_in_scope"] == 1


def test_no_filters_search_everything():
    c, _ = client()
    with c:
        body = post(c, "/ask").json()
    assert client.pipeline.last_doc_ids is None and body["filters"] is None and body["incidents_in_scope"] is None


def test_unknown_filter_values_are_rejected():
    c, mon = client()
    with c:
        r = post(c, "/ask", services=["checkout"])
        s = post(c, "/search", severity=["P1"])
    assert r.status_code == 422 and "unknown service 'checkout'" in r.json()["detail"]
    assert s.status_code == 422
    assert mon.totals["requests"] == 0


def test_a_filter_matching_nothing_is_not_an_empty_index():
    c, mon = client()
    with c:
        r = post(c, "/ask", services=["redis-cache"], severity=["SEV1"])
    body = r.json()
    assert r.status_code == 200 and body["refused"] and body["incidents_in_scope"] == 0
    assert body["answer"] == "No incidents match the selected filters."
    assert client.pipeline.last_doc_ids == "not called"
    assert mon.totals["requests"] == 0 and "empty_retrieval_rate" not in mon.active


def test_search_honours_filters_and_filters_endpoint_lists_values():
    c, _ = client()
    with c:
        s = post(c, "/search", services=["redis-cache"])
        values = c.get("/filters", headers={"X-API-Key": KEY}).json()
        assert c.get("/filters").status_code == 401
    assert FakeRetriever.last_doc_ids == frozenset({"PM-001"}) and s.json()["incidents_in_scope"] == 1
    assert values["services"]["checkout-api"] == 2 and values["severity"] == {"SEV1": 1, "SEV2": 1}


# ---------------------------------------------------------------- web page

def test_page_loads_without_a_key_and_carries_a_strict_policy():
    c, _ = client()
    with c:
        r = c.get("/")
        head = c.head("/")
        js = c.get("/static/app.js")
        health = c.get("/health")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    assert head.status_code == 200 and "content-security-policy" in head.headers  # curl -I works
    assert "Incident post-mortem search" in r.text
    csp = r.headers["content-security-policy"]
    assert "script-src 'self'" in csp and "default-src 'none'" in csp and "'unsafe-inline'" not in csp
    assert r.headers["x-content-type-options"] == "nosniff"
    assert js.status_code == 200 and "content-security-policy" in js.headers
    assert r.headers["cache-control"] == js.headers["cache-control"] == "no-cache"
    assert "content-security-policy" not in health.headers  # API responses unchanged


def test_section_text_needs_the_key_and_a_known_id():
    c, _ = client()
    with c:
        assert c.get("/sections/PM-001%23root-cause").status_code == 401
        r = c.get("/sections/PM-001%23root-cause", headers={"X-API-Key": KEY})
        missing = c.get("/sections/PM-404%23summary", headers={"X-API-Key": KEY})
    assert r.status_code == 200
    assert r.json() == {"section_id": "PM-001#root-cause", "doc_id": "PM-001", "title": "Inventory double-decrement",
                        "heading": "Root cause", "text": FakeSection.text}
    assert missing.status_code == 404


def test_page_never_renders_service_text_as_html_or_stores_the_key():
    """Answers and section text are model output and document text: the page must insert them
    as text. The key must stay in memory. The policy forbids inline script and style."""
    import re

    from pmrag.api import STATIC_DIR

    js = (STATIC_DIR / "app.js").read_text()
    for forbidden in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(",
                      "localStorage", "sessionStorage", "document.cookie"):
        assert forbidden not in js, forbidden
    html = (STATIC_DIR / "index.html").read_text()
    assert not re.search(r"<script(?![^>]*\bsrc=)", html)  # no inline scripts
    assert not re.search(r"\son[a-z]+=", html) and " style=" not in html  # no inline handlers or styles
