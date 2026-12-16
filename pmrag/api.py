"""HTTP service for on-call engineers: ask the post-mortem knowledge base a question.

    uvicorn pmrag.api:app --port 8080          # local (index in chroma_db/, reads .env)
    docker compose up -d --build               # app + Chroma server; Ollama stays on the host

Endpoints
  GET  /         web page for on-call engineers (static files in pmrag/static/; no key to load
                 it, the page sends the key the user types with every API call)
  GET  /health   liveness, no key needed (used by the Docker health check)
  GET  /ready    readiness: index non-empty and exact, Ollama reachable with the model pulled
  POST /ask      {"question": "..."} -> answer, citations, refusal flag, timings  (X-API-Key)
  POST /search   {"question": "..."} -> ranked sections and scores, no LLM; ~30 ms (X-API-Key)
  GET  /filters  services and severities a request may filter on               (X-API-Key)
  GET  /sections/{section_id}  one section's text, e.g. PM-008%23root-cause    (X-API-Key)

/ask and /search take optional "services" and "severity" lists (see pmrag.filters).
  GET  /metrics  request totals, sliding-window values and firing alerts      (X-API-Key)

The service refuses to start without API_KEY, and refuses to start when the alert
thresholds were measured on a different configuration than the one being served.
Logs are JSON lines; questions are logged as a hash and a length, never as text.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Callable

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from pmrag.config import PROJECT_ROOT, Settings
from pmrag.monitor import Monitor, Observation, check_served_config, load_thresholds

log = logging.getLogger("pmrag.api")


def log_event(event: dict) -> None:
    log.info(json.dumps(event, sort_keys=True))


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    services: list[str] | None = Field(default=None, max_length=20)
    severity: list[str] | None = Field(default=None, max_length=3)


class AskResponse(BaseModel):
    answer: str
    refused: bool
    citations: list[str]
    invalid_citations: list[str]
    context_sections: list[str]
    top_score: float | None
    retrieval_ms: float
    generation_ms: float
    alerts_firing: list[str]
    filters: dict | None = None
    incidents_in_scope: int | None = None


class SearchHit(BaseModel):
    section_id: str
    score: float
    title: str
    heading: str


class SearchResponse(BaseModel):
    sections: list[SearchHit]
    retrieval_ms: float
    filters: dict | None = None
    incidents_in_scope: int | None = None


class SectionText(BaseModel):
    section_id: str
    doc_id: str
    title: str
    heading: str
    text: str


NO_MATCH = "No incidents match the selected filters."

STATIC_DIR = Path(__file__).resolve().parent / "static"
# The page loads only its own script and stylesheet and talks only to this origin; model output
# is inserted as text, and this policy is the second line of defence if that ever slips.
PAGE_HEADERS = {
    "Content-Security-Policy": ("default-src 'none'; script-src 'self'; style-src 'self'; "
                                "connect-src 'self'; img-src 'self'; base-uri 'none'; "
                                "form-action 'none'; frame-ancestors 'none'"),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    # Revalidate on every load (a 304 when unchanged), so a rebuilt image never runs with a
    # stale app.js from the browser cache next to a new index.html.
    "Cache-Control": "no-cache",
}


def resolve_filters(body: AskRequest, docs) -> tuple[object, frozenset[str] | None]:
    """Validate the request's filters and turn them into incident ids (422 on unknown values)."""
    from pmrag.filters import Filters, matching_doc_ids, validate

    filters = Filters.of(body.services, body.severity)
    problems = validate(filters, docs)
    if problems:
        raise HTTPException(status_code=422, detail="; ".join(problems))
    return filters, matching_doc_ids(docs, filters)


# ---------------------------------------------------------------- production wiring

class PinnedRetriever:
    """Runs every search on one long-lived thread.

    The server handles each request on a worker thread from a pool whose idle threads are
    retired after a few seconds, so requests keep landing on fresh threads. On the dev
    laptop the first model call on a fresh thread took ~1 s against ~40 ms on a warm one:
    /search sent back to back (same worker) ran in ~40 ms while /ask, spaced by 20-40 s of
    generation, paid ~1 s on every request. Pinning the models to one warmed thread removes
    that cost; generation still runs on the request thread."""

    def __init__(self, inner) -> None:
        from concurrent.futures import ThreadPoolExecutor

        self.inner = inner
        self.name = inner.name
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="retrieval")

    def search(self, query: str, n: int = 20, doc_ids: frozenset[str] | None = None):
        return self._executor.submit(self.inner.search, query, n, doc_ids).result()

def connect_chroma(settings: Settings, attempts: int = 30, delay_s: float = 2.0):
    """The Chroma container can take a few seconds to accept connections."""
    from pmrag.index import make_client

    for i in range(attempts):
        try:
            client = make_client(settings)
            client.heartbeat()
            return client
        except Exception as exc:  # connection refused while the server starts
            if i == attempts - 1:
                raise RuntimeError(f"Chroma not reachable after {attempts} attempts: {exc}") from exc
            time.sleep(delay_s)


def build_pipeline(settings: Settings):
    """Open the index (building it from DATA_DIR when it is empty or predates the document
    registry), then assemble the served RAG pipeline from what the index holds: incidents
    added later with `python -m pmrag.ingest` are served after a restart, without a new image.

    Returns (pipeline, store, problem); problem says why the index must not be served."""
    from pmrag.evaluate import RetrieverFactory
    from pmrag.index import make_embeddings, open_store
    from pmrag.ingest import consistency_problem, load_indexed, open_registry, rebuild
    from pmrag.llm import OllamaLLM
    from pmrag.pipeline import RAGPipeline
    from pmrag.retrieval import BM25Retriever, DenseRetriever

    client = connect_chroma(settings)
    embeddings = make_embeddings(settings)
    store = open_store(settings, embeddings, client)
    if store._collection.count() == 0 or open_registry(client, settings, create=False) is None:
        start = time.perf_counter()
        report = rebuild([settings.data_dir], settings, embeddings, client)
        store = open_store(settings, embeddings, client)
        log_event({"event": "index_built", "vectors": report.vectors,
                   "seconds": round(time.perf_counter() - start, 1)})
    problem = consistency_problem(store, client, settings)
    docs, chunks = load_indexed(store, client, settings)
    log_event({"event": "index_loaded", "incidents": len(docs), "chunks": len(chunks)})
    factory = RetrieverFactory(settings, require_frozen=False)
    factory._dense = DenseRetriever(store)  # reuse the store opened above instead of a second client
    factory._bm25 = BM25Retriever(chunks)
    retriever = PinnedRetriever(factory(settings.retrieval_method))
    # The first call into the embedding model is slow (seconds: lazy init and allocation);
    # pay it at startup instead of in the first user's request.
    start = time.perf_counter()
    retriever.search("warm-up query for the retrieval models")
    log_event({"event": "warmed_up", "ms": round((time.perf_counter() - start) * 1000, 1)})
    llm = OllamaLLM(model=settings.gen_model, base_url=settings.ollama_host, timeout=settings.llm_timeout_s)
    pipeline = RAGPipeline(retriever, llm, docs, k=settings.top_k, context_mode=settings.context_mode)
    return pipeline, store, problem


def readiness(settings: Settings, store, registry_problem: str | None = None, incidents: int | None = None) -> dict:
    """Checks that do not change answers: index size and search settings, the document
    registry, Ollama and its model."""
    import httpx

    checks: dict[str, dict] = {}
    try:
        meta = store._collection.metadata or {}
        count = store._collection.count()
        checks["index"] = {"ok": count > 0, "vectors": count}
        checks["registry"] = {"ok": registry_problem is None, "incidents": incidents}
        if registry_problem:
            checks["registry"]["error"] = registry_problem
        checks["exact_search"] = {"ok": meta.get("hnsw:search_ef", 0) >= 100, "search_ef": meta.get("hnsw:search_ef")}
        checks["embedding_model"] = {"ok": meta.get("embedding_model") == settings.embedding_model,
                                     "index": meta.get("embedding_model"), "service": settings.embedding_model}
    except Exception as exc:
        checks["index"] = {"ok": False, "error": type(exc).__name__}
    try:
        tags = httpx.get(f"{settings.ollama_host}/api/tags", timeout=3).json()
        names = [m["name"] for m in tags.get("models", [])]
        has_model = any(n == settings.gen_model or n.startswith(settings.gen_model + ":") for n in names)
        checks["ollama"] = {"ok": has_model, "model": settings.gen_model, "pulled": has_model}
    except Exception as exc:
        checks["ollama"] = {"ok": False, "error": type(exc).__name__}
    return checks


# ---------------------------------------------------------------- app

def create_app(settings: Settings | None = None, pipeline=None, monitor: Monitor | None = None,
               ready: Callable[[], dict] | None = None, index_problem: str | None = None) -> FastAPI:
    """Production: create_app() builds everything at startup from the environment.
    Tests pass a fake pipeline, a monitor and a readiness function instead."""
    state: dict = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if settings is None:
            _load_dotenv()
        s = settings or Settings.from_env()
        if not s.api_key:
            raise RuntimeError("API_KEY is not set; refusing to start an unauthenticated service")
        mon = monitor
        if mon is None:
            thresholds = load_thresholds()
            check_served_config(thresholds, s)
            mon = Monitor(thresholds, log=log_event)
        pipe, ready_fn, problem = pipeline, ready, index_problem
        if pipe is None:
            from pmrag.index import embedding_mismatch

            pipe, store, registry_problem = build_pipeline(s)
            incidents = len(pipe.docs)
            ready_fn = ready_fn or (lambda: readiness(s, store, registry_problem, incidents))
            problem = embedding_mismatch(store, s) or registry_problem
            if problem:
                log_event({"event": "index_unusable", "reason": problem})
        state.update(settings=s, pipeline=pipe, monitor=mon, ready=ready_fn or (lambda: {}),
                     index_problem=problem)
        log_event({"event": "started", "method": s.retrieval_method, "context": s.context_mode,
                   "gen_model": s.gen_model})
        yield

    app = FastAPI(title="Incident post-mortem RAG", version="0.1.0", lifespan=lifespan)

    @app.middleware("http")
    async def page_headers(request: Request, call_next):
        response = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            response.headers.update(PAGE_HEADERS)
        return response

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
    def page() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon() -> Response:
        return Response(status_code=204)  # browsers ask for it; answer instead of logging a 404

    def require_key(x_api_key: str | None = Header(default=None)) -> None:
        expected = state["settings"].api_key
        if not x_api_key or not hmac.compare_digest(x_api_key.encode(), expected.encode()):
            raise HTTPException(status_code=401, detail="missing or invalid X-API-Key")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/ready")
    def ready_endpoint() -> dict:
        checks = state["ready"]()
        if not all(c.get("ok") for c in checks.values()):
            raise HTTPException(status_code=503, detail=checks)
        return {"status": "ready", "checks": checks}

    @app.post("/ask", response_model=AskResponse, dependencies=[Depends(require_key)])
    def ask(body: AskRequest, request: Request) -> AskResponse:
        mon: Monitor = state["monitor"]
        qhash = hashlib.sha256(body.question.encode()).hexdigest()[:12]
        if state.get("index_problem"):
            # Refuse loudly rather than answer from unrelated chunks.
            mon.record(Observation(ok=False))
            log_event({"event": "ask_refused_index", "question_sha": qhash})
            raise HTTPException(status_code=503, detail=f"index unusable: {state['index_problem']}")
        filters, doc_ids = resolve_filters(body, state["pipeline"].docs)
        scope = len(doc_ids) if doc_ids is not None else None
        if doc_ids is not None and not doc_ids:
            # The caller's filter excludes every incident: their choice, not an empty index,
            # so it is answered plainly and kept out of the monitor's empty-retrieval rule.
            log_event({"event": "ask_filter_no_match", "question_sha": qhash, "filters": filters.as_dict()})
            return AskResponse(answer=NO_MATCH, refused=True, citations=[], invalid_citations=[],
                               context_sections=[], top_score=None, retrieval_ms=0.0, generation_ms=0.0,
                               alerts_firing=sorted(mon.active), filters=filters.as_dict(), incidents_in_scope=0)
        start = time.perf_counter()
        try:
            ans = state["pipeline"].answer(body.question, doc_ids=doc_ids)
        except Exception as exc:
            started = mon.record(Observation(ok=False))
            log_event({"event": "ask_failed", "question_sha": qhash, "error": type(exc).__name__,
                       "ms": round((time.perf_counter() - start) * 1000, 1), "alerts_started": started})
            raise HTTPException(status_code=503, detail="answering backend unavailable") from exc
        empty = not ans.ranked_sections
        started = mon.record(Observation(
            ok=True, refused=ans.refused, empty_retrieval=empty, top_score=ans.top_score,
            retrieval_ms=ans.retrieval_ms, generation_ms=ans.generation_ms or None,
            invalid_citations=len(ans.invalid_citations), cited=bool(ans.citations)))
        log_event({"event": "ask", "question_sha": qhash, "question_chars": len(body.question),
                   "refused": ans.refused, "empty_retrieval": empty, "top_score": ans.top_score,
                   "context_sections": len(ans.context), "citations": len(ans.citations),
                   "invalid_citations": len(ans.invalid_citations),
                   "retrieval_ms": round(ans.retrieval_ms, 1), "generation_ms": round(ans.generation_ms, 1),
                   "filtered": doc_ids is not None, "incidents_in_scope": scope, "alerts_started": started})
        return AskResponse(
            answer=ans.text, refused=ans.refused, citations=ans.citations,
            invalid_citations=ans.invalid_citations, context_sections=ans.context_ids,
            top_score=round(ans.top_score, 4) if ans.top_score is not None else None,
            retrieval_ms=round(ans.retrieval_ms, 1), generation_ms=round(ans.generation_ms, 1),
            alerts_firing=sorted(mon.active),
            filters=None if filters.empty else filters.as_dict(), incidents_in_scope=scope)

    @app.post("/search", response_model=SearchResponse, dependencies=[Depends(require_key)])
    def search(body: AskRequest) -> SearchResponse:
        """Retrieval only: the best sections for a question, without waiting for the LLM.
        Not recorded by the monitor, whose rules describe /ask."""
        from pmrag.retrieval import CANDIDATES

        pipe = state["pipeline"]
        if state.get("index_problem"):
            raise HTTPException(status_code=503, detail=f"index unusable: {state['index_problem']}")
        filters, doc_ids = resolve_filters(body, pipe.docs)
        scope = len(doc_ids) if doc_ids is not None else None
        echo = None if filters.empty else filters.as_dict()
        if doc_ids is not None and not doc_ids:
            return SearchResponse(sections=[], retrieval_ms=0.0, filters=echo, incidents_in_scope=0)
        start = time.perf_counter()
        try:
            hits = pipe.retriever.search(body.question, n=CANDIDATES, doc_ids=doc_ids)
        except Exception as exc:
            log_event({"event": "search_failed", "error": type(exc).__name__})
            raise HTTPException(status_code=503, detail="retrieval backend unavailable") from exc
        ms = (time.perf_counter() - start) * 1000
        best: dict[str, float] = {}
        for h in hits:
            best.setdefault(h.section_id, h.score)
        sections = []
        for sid, score in list(best.items())[: pipe.k]:
            doc, section = pipe.sections[sid]
            sections.append(SearchHit(section_id=sid, score=round(score, 4), title=doc.title, heading=section.heading))
        log_event({"event": "search", "retrieval_ms": round(ms, 1), "sections": len(sections)})
        return SearchResponse(sections=sections, retrieval_ms=round(ms, 1), filters=echo, incidents_in_scope=scope)

    @app.get("/filters", dependencies=[Depends(require_key)])
    def filter_values() -> dict:
        from pmrag.filters import catalog

        return catalog(state["pipeline"].docs)

    @app.get("/sections/{section_id}", response_model=SectionText, dependencies=[Depends(require_key)])
    def section_text(section_id: str) -> SectionText:
        """The text behind a citation or a context entry, fetched when the page expands it."""
        found = state["pipeline"].sections.get(section_id)
        if found is None:
            raise HTTPException(status_code=404, detail=f"unknown section {section_id!r}")
        doc, section = found
        return SectionText(section_id=section_id, doc_id=section_id.split("#")[0], title=doc.title,
                           heading=section.heading, text=section.text)

    @app.get("/metrics", dependencies=[Depends(require_key)])
    def metrics() -> dict:
        from pmrag.pipeline import PROMPT_VERSION

        s: Settings = state["settings"]
        served = {"method": s.retrieval_method, "context": s.context_mode, "gen_model": s.gen_model,
                  "prompt_version": PROMPT_VERSION, "torch_threads": s.torch_threads}
        return {"served": served, **state["monitor"].snapshot()}

    return app


def _configure_logging() -> None:
    if not log.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        log.addHandler(handler)
        log.setLevel(logging.INFO)
        log.propagate = False


def _load_dotenv() -> None:
    """Local runs read .env; in Docker the environment comes from Compose and no .env exists."""
    try:
        from dotenv import load_dotenv

        load_dotenv(PROJECT_ROOT / ".env", override=False)
    except ImportError:
        pass


_configure_logging()
app = create_app()
