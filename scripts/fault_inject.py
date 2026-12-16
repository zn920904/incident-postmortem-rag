"""Fault injection against the Docker Compose deployment.

    python scripts/fault_inject.py                 # control run + all five faults (~30 min)
    python scripts/fault_inject.py --only empty_index --tag rerun   # writes *_rerun files
    python scripts/fault_inject.py --restore      # only rebuild the known-good state

For each scenario: restart the app (fresh monitor window), inject the fault, send the same
12 golden questions (10 answerable, 2 unanswerable) through POST /ask, read /metrics after
every request, then restore. Records what the caller saw (status codes, refusals), whether
/ready noticed, and which alerts fired after how many requests.

    control          no fault: the alerts must stay quiet on normal traffic
    llm_down         the app points at an address where no Ollama listens
    vector_db_down   the Chroma container is stopped
    empty_index      every vector is deleted; the collection itself stays
    wrong_embedding  the index is rebuilt with a different 384-dim embedding model
                     (paraphrase-MiniLM-L3-v2) while the service queries with all-MiniLM-L6-v2
    slow_llm         a local proxy in front of Ollama delays every generation request

Restore after every scenario, and on any error: start Chroma, delete the collection and
recreate the app with the default configuration, which re-indexes the corpus at startup.

Writes results/faults/fault_injection.json and reports/fault_injection.md.
Needs the stack running (make up), Ollama on the host, and API_KEY in .env.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pmrag.golden import load_questions  # noqa: E402

URL = "http://127.0.0.1:8080"
CHROMA_PORT = 8001                # the Chroma container as published on the host
PROXY_PORT = 11435
SLOW_DELAY_S = 90
QUESTION_IDS = [f"G-{i:02d}" for i in range(1, 11)] + ["G-25", "G-26"]
WRONG_MODEL = "sentence-transformers/paraphrase-MiniLM-L3-v2"
SCENARIOS = ("control", "llm_down", "vector_db_down", "empty_index", "wrong_embedding", "slow_llm")


# ---------------------------------------------------------------- docker and service helpers

def compose(*args: str, ollama_host: str | None = None) -> None:
    env = dict(os.environ)
    env.pop("DOCKER_OLLAMA_HOST", None)
    if ollama_host:
        env["DOCKER_OLLAMA_HOST"] = ollama_host
    subprocess.run(["docker", "compose", *args], cwd=ROOT, env=env, check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def wait_for(path: str, timeout_s: float = 240) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            if httpx.get(URL + path, timeout=5).status_code == 200:
                return True
        except httpx.HTTPError:
            pass
        time.sleep(2)
    return False


def chroma_client():
    import chromadb

    return chromadb.HttpClient(host="127.0.0.1", port=CHROMA_PORT)


def restore() -> None:
    """Known-good state: Chroma up, index rebuilt from data/postmortems by the app at startup
    (ingested incidents are gone), default config."""
    compose("start", "chroma")
    for _ in range(30):  # Chroma needs a few seconds after a restart
        try:
            client = chroma_client()
            client.heartbeat()
            break
        except Exception:
            time.sleep(2)
    else:
        raise RuntimeError("Chroma did not come back")
    for name in ("postmortems", "postmortems-docs"):  # chunks and document registry
        try:
            client.delete_collection(name)
        except Exception as exc:
            if "does not exist" not in str(exc).lower():
                raise  # never continue on a possibly broken index
    compose("up", "-d", "--force-recreate", "app")
    if not wait_for("/ready"):
        raise RuntimeError("service did not become ready after restore")


def fresh_app(ollama_host: str | None = None, ready: bool = True) -> None:
    compose("up", "-d", "--force-recreate", "app", ollama_host=ollama_host)
    if not wait_for("/ready" if ready else "/health"):
        raise RuntimeError("app did not come up")


# ---------------------------------------------------------------- slow LLM proxy

class SlowProxy:
    """TCP proxy to Ollama that holds every POST /api/chat for `delay` seconds."""

    def __init__(self, delay: float, port: int = PROXY_PORT, upstream: int = 11434) -> None:
        self.delay, self.port, self.upstream = delay, port, upstream
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self._run, daemon=True)

    async def _pipe(self, reader, writer, delay_chat: bool) -> None:
        try:
            while chunk := await reader.read(65536):
                if delay_chat and chunk.startswith(b"POST /api/chat"):
                    await asyncio.sleep(self.delay)
                writer.write(chunk)
                await writer.drain()
        except (ConnectionError, asyncio.CancelledError):
            pass
        finally:
            writer.close()

    async def _handle(self, reader, writer) -> None:
        up_reader, up_writer = await asyncio.open_connection("127.0.0.1", self.upstream)
        await asyncio.gather(self._pipe(reader, up_writer, True), self._pipe(up_reader, writer, False))

    def _run(self) -> None:
        asyncio.set_event_loop(self.loop)
        self.server = self.loop.run_until_complete(asyncio.start_server(self._handle, "127.0.0.1", self.port))
        self.loop.run_forever()

    def __enter__(self):
        self.thread.start()
        time.sleep(0.5)
        return self

    async def _shutdown(self) -> None:
        """Close the listener and finish every open connection before the loop stops."""
        self.server.close()
        tasks = [t for t in asyncio.all_tasks(self.loop) if t is not asyncio.current_task()]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    def __exit__(self, *exc):
        asyncio.run_coroutine_threadsafe(self._shutdown(), self.loop).result(timeout=10)
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(timeout=10)
        self.loop.close()


# ---------------------------------------------------------------- traffic and summary

def send_traffic(questions, headers) -> list[dict]:
    rows = []
    with httpx.Client(base_url=URL, timeout=600) as c:
        for i, q in enumerate(questions, start=1):
            start = time.perf_counter()
            r = c.post("/ask", json={"question": q.question}, headers=headers)
            body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
            alerts = c.get("/metrics", headers=headers).json()["alerts_firing"]
            row = {"n": i, "id": q.id, "answerable": q.answerable, "status": r.status_code,
                   "refused": body.get("refused"), "top_score": body.get("top_score"),
                   "context_sections": len(body.get("context_sections") or []),
                   "retrieval_ms": body.get("retrieval_ms"), "generation_ms": body.get("generation_ms"),
                   "seconds": round(time.perf_counter() - start, 1), "alerts_firing": alerts}
            rows.append(row)
            print(f"    [{i:>2}] {q.id} HTTP {r.status_code} refused={row['refused']} "
                  f"top={row['top_score']} {row['seconds']}s alerts={alerts}", flush=True)
    return rows


def _median(values: list[float]) -> float | None:
    import statistics

    return round(statistics.median(values), 4) if values else None


def summarize(name: str, rows: list[dict], ready_status: int) -> dict:
    first: dict[str, int] = {}
    for row in rows:
        for alert in row["alerts_firing"]:
            first.setdefault(alert, row["n"])
    statuses = sorted({r["status"] for r in rows})
    ok = [r for r in rows if r["status"] == 200]
    answerable_ok = [r for r in ok if r["answerable"]]
    return {
        "scenario": name,
        "requests": len(rows),
        "http_statuses": statuses,
        "ready_status": ready_status,
        "silent": statuses == [200] and ready_status == 200,
        "answerable_refused": sum(bool(r["refused"]) for r in answerable_ok),
        "answerable_ok": len(answerable_ok),
        "median_top_score": _median([r["top_score"] for r in ok if r["top_score"] is not None]),
        "alerts_first_fired_at_request": first,
        "rows": rows,
    }


def render_report(results: list[dict]) -> str:
    lines = [
        "# Fault injection",
        "",
        "Generated by `python scripts/fault_inject.py` against the Docker Compose deployment. Each scenario",
        f"restarts the app, injects one fault and sends the same {len(QUESTION_IDS)} golden questions "
        "(10 answerable, 2 unanswerable) through `POST /ask`.",
        "\"Silent\" means every request returned HTTP 200 and `/ready` still reported ready, so a caller or a",
        "health check alone would not notice. Alert columns give the request number at which the alert first fired.",
        "",
        "| Scenario | HTTP | /ready | Silent | Answerable refused | Median top score | Alerts (first fired at request) |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in results:
        alerts = ", ".join(f"{a} (#{n})" for a, n in sorted(r["alerts_first_fired_at_request"].items(),
                                                             key=lambda kv: kv[1])) or "none"
        refused = f"{r['answerable_refused']}/{r['answerable_ok']}" if r["answerable_ok"] else "-"
        top = f"{r['median_top_score']:.3f}" if r["median_top_score"] is not None else "-"
        lines.append(f"| {r['scenario']} | {', '.join(map(str, r['http_statuses']))} | {r['ready_status']} | "
                     f"{'yes' if r['silent'] else 'no'} | {refused} | {top} | {alerts} |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- scenarios

def run_scenario(name: str, questions, headers) -> dict:
    print(f"\n== {name}", flush=True)
    proxy = None
    try:
        if name == "llm_down":
            fresh_app(ollama_host="http://host.docker.internal:9", ready=False)
        elif name == "slow_llm":
            proxy = SlowProxy(SLOW_DELAY_S).__enter__()
            fresh_app(ollama_host=f"http://host.docker.internal:{PROXY_PORT}")
        elif name == "wrong_embedding":
            from pmrag.config import Settings
            from pmrag.index import make_client, make_embeddings
            from pmrag.ingest import rebuild

            wrong = Settings.from_env({"CHROMA_HOST": "127.0.0.1", "CHROMA_PORT": str(CHROMA_PORT),
                                       "EMBEDDING_MODEL": WRONG_MODEL})
            rebuild([wrong.data_dir], wrong, make_embeddings(wrong), make_client(wrong))
            # The service starts on the existing, wrongly embedded index. Wait only for liveness:
            # since the embedding-model check, /ready reports this index as unusable.
            fresh_app(ready=False)
        else:
            fresh_app()
            if name == "vector_db_down":
                compose("stop", "chroma")
            elif name == "empty_index":
                col = chroma_client().get_collection("postmortems")
                col.delete(ids=col.get()["ids"])
        ready_status = httpx.get(URL + "/ready", timeout=10).status_code
        print(f"    /ready -> {ready_status}", flush=True)
        rows = send_traffic(questions, headers)
        return summarize(name, rows, ready_status)
    finally:
        if proxy:
            proxy.__exit__()
        print("    restoring ...", flush=True)
        restore()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=SCENARIOS, action="append")
    parser.add_argument("--tag", help="suffix for the output files, so a partial rerun keeps the full results")
    parser.add_argument("--restore", action="store_true",
                        help="only restore the known-good state (re-index at startup) and exit")
    args = parser.parse_args()
    if args.restore:
        restore()
        print("restored: Chroma up, collection rebuilt by the app at startup, default configuration")
        return 0
    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env", override=False)
    except ImportError:
        pass
    headers = {"X-API-Key": os.environ.get("API_KEY", "")}
    by_id = {q.id: q for q in load_questions(ROOT / "eval" / "golden_set.yaml")}
    questions = [by_id[i] for i in QUESTION_IDS]
    results = [run_scenario(name, questions, headers) for name in (args.only or SCENARIOS)]

    stem = f"fault_injection_{args.tag}" if args.tag else "fault_injection"
    out = ROOT / "results" / "faults" / f"{stem}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2) + "\n")
    report = ROOT / "reports" / f"{stem}.md"
    report.write_text(render_report(results))
    print("\n" + render_report(results))
    print(f"written to {out.relative_to(ROOT)} and {report.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
