"""Check that incremental ingestion produces the same index as a full rebuild.

Two in-memory indexes are built from the same files with the same models:

    full         one rebuild of data/postmortems
    incremental  the first half of the incidents, then all of them (the second half is
                 added), the same files again (nothing may change), one incident edited and
                 restored (changed twice), two example incidents added and pruned again

The incremental index must end up identical to the full one: the same chunk IDs, texts and
metadata, the same vectors, the same document registry, the frozen corpus fingerprint, and
the same top-20 chunks with the same scores for every golden question under all six
retrieval methods. Nothing is written to the project's own index.

    python -m pmrag.ingest verify      # writes results/ingest/equivalence.json, reports/ingest_equivalence.md
"""

from __future__ import annotations

import dataclasses
import json
import shutil
import tempfile
import time
import uuid
from pathlib import Path

from pmrag.config import PROJECT_ROOT, Settings
from pmrag.ingest import frozen_corpus, ingest, load_indexed, open_registry, rebuild, registry_entries

METHODS = ("dense", "bm25", "hybrid", "hybrid-weighted", "rerank", "hybrid-rerank")
EXAMPLES = PROJECT_ROOT / "examples" / "new_postmortems"
EDITED = "PM-005"
SCORE_TOLERANCE = 1e-5


def _settings(base: Settings, tag: str) -> Settings:
    return dataclasses.replace(base, collection=f"verify-{tag}-{uuid.uuid4().hex[:8]}")


def _snapshot(store, client, settings: Settings) -> dict:
    got = store._collection.get(include=["documents", "metadatas", "embeddings"])
    rows = sorted(zip(got["ids"], got["documents"], got["metadatas"], got["embeddings"]), key=lambda r: r[0])
    registry = registry_entries(open_registry(client, settings, create=False))
    return {"rows": rows, "registry": registry}


def _max_vector_diff(a: list, b: list) -> float:
    return max((abs(x - y) for ra, rb in zip(a, b) for x, y in zip(ra[3], rb[3])), default=0.0)


def _retrievers(store, client, settings: Settings, score_pairs):
    from pmrag.evaluate import RetrieverFactory
    from pmrag.retrieval import BM25Retriever, DenseRetriever

    factory = RetrieverFactory(settings, require_frozen=False)
    factory._dense = DenseRetriever(store)
    factory._bm25 = BM25Retriever(load_indexed(store, client, settings)[1])
    factory.score_pairs = score_pairs
    return {m: factory(m) for m in METHODS}


def _edited_copy(data_dir: Path, into: Path) -> Path:
    folder = into / "edited"
    shutil.copytree(data_dir, folder)
    path = folder / f"{EDITED}.md"
    text = path.read_text(encoding="utf-8")
    marker = "## Lessons Learned\n"
    assert marker in text
    path.write_text(text.replace(marker, marker + "This sentence exists only to test change detection. "),
                    encoding="utf-8")
    return folder


def verify(base: Settings, embeddings, score_pairs, questions, client=None) -> dict:
    import chromadb

    from pmrag.retrieval import CANDIDATES

    client = client or chromadb.EphemeralClient()
    data = base.data_dir
    files = sorted(data.glob("PM-*.md"))
    half = len(files) // 2
    steps: list[dict] = []

    def step(name: str, report, expect: dict) -> None:
        counts = {k: len(v) for k, v in report.plan.as_dict().items()}
        counts["pruned"] = len(report.pruned)
        ok = all(counts[k] == v for k, v in expect.items())
        steps.append({"step": name, "counts": counts, "expected": expect, "ok": ok,
                      "chunks_added": report.chunks_added, "chunks_deleted": report.chunks_deleted,
                      "vectors": report.vectors, "seconds": round(report.seconds, 2)})

    full_s = _settings(base, "full")
    full_report = rebuild([data], full_s, embeddings, client)
    step("full rebuild", full_report, {"added": len(files)})

    inc = _settings(base, "incr")
    with tempfile.TemporaryDirectory() as tmp:
        edited = _edited_copy(data, Path(tmp))
        step("first half", ingest(files[:half], inc, embeddings, client), {"added": half})
        step("all incidents", ingest([data], inc, embeddings, client),
             {"added": len(files) - half, "unchanged": half})
        step("same files again", ingest([data], inc, embeddings, client),
             {"added": 0, "changed": 0, "unchanged": len(files)})
        step(f"{EDITED} edited", ingest([edited], inc, embeddings, client), {"changed": 1})
        step(f"{EDITED} restored", ingest([data], inc, embeddings, client), {"changed": 1})
    step("examples added", ingest([data, EXAMPLES], inc, embeddings, client), {"added": 2})
    step("examples kept without --prune", ingest([data], inc, embeddings, client), {"missing": 2, "pruned": 0})
    final = ingest([data], inc, embeddings, client, prune=True)
    step("examples pruned", final, {"missing": 2, "pruned": 2})

    from pmrag.index import open_store

    full_store = open_store(full_s, embeddings, client)
    inc_store = open_store(inc, embeddings, client)
    a, b = _snapshot(full_store, client, full_s), _snapshot(inc_store, client, inc)
    index = {
        "chunks": len(a["rows"]),
        "same_chunk_ids": [r[0] for r in a["rows"]] == [r[0] for r in b["rows"]],
        "same_texts": [r[1] for r in a["rows"]] == [r[1] for r in b["rows"]],
        "same_metadata": [r[2] for r in a["rows"]] == [r[2] for r in b["rows"]],
        "max_vector_diff": _max_vector_diff(a["rows"], b["rows"]) if len(a["rows"]) == len(b["rows"]) else None,
        "same_registry": a["registry"] == b["registry"],
        "frozen_fingerprint": final.fingerprint == frozen_corpus()["fingerprint"]
                              and full_report.fingerprint == final.fingerprint,
    }

    ra = _retrievers(full_store, client, full_s, score_pairs)
    rb = _retrievers(inc_store, client, inc, score_pairs)
    retrieval = {}
    for m in METHODS:
        differ, max_diff = [], 0.0
        for q in questions:
            ha, hb = ra[m].search(q.question, n=CANDIDATES), rb[m].search(q.question, n=CANDIDATES)
            if [h.chunk_id for h in ha] != [h.chunk_id for h in hb]:
                differ.append(q.id)
            else:
                max_diff = max([max_diff] + [abs(x.score - y.score) for x, y in zip(ha, hb)])
        retrieval[m] = {"questions": len(questions), "different_rankings": differ, "max_score_diff": max_diff}

    for s in (full_s, inc):
        for name in (s.collection, s.collection + "-docs"):
            client.delete_collection(name)

    ok = (all(s["ok"] for s in steps)
          and all(v for k, v in index.items() if k.startswith(("same", "frozen")))
          and index["max_vector_diff"] is not None and index["max_vector_diff"] <= SCORE_TOLERANCE
          and all(not r["different_rankings"] and r["max_score_diff"] <= SCORE_TOLERANCE for r in retrieval.values()))
    return {"ok": ok, "steps": steps, "index": index, "retrieval": retrieval}


def render(result: dict, meta: dict) -> str:
    lines = [
        "# Incremental ingestion vs full rebuild",
        "",
        f"Generated by `python -m pmrag.ingest verify` ({meta['embedding_model']}, {meta['rerank_model']}).",
        "Two in-memory indexes from the same files: one full rebuild, and one built incrementally",
        "(half, then all, then edits, additions and removals). They must be identical.",
        "",
        f"**Result: {'identical' if result['ok'] else 'DIFFERENT'}**",
        "",
        "## Incremental steps",
        "",
        "| step | added | changed | unchanged | missing | pruned | chunks +/- | vectors | seconds | as expected |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s in result["steps"]:
        c = s["counts"]
        lines.append(f"| {s['step']} | {c['added']} | {c['changed']} | {c['unchanged']} | {c['missing']} | "
                     f"{c['pruned']} | +{s['chunks_added']} / -{s['chunks_deleted']} | {s['vectors']} | "
                     f"{s['seconds']} | {'yes' if s['ok'] else 'NO'} |")
    ix = result["index"]
    lines += [
        "",
        "## Final index",
        "",
        f"- chunks: {ix['chunks']}; same IDs: {ix['same_chunk_ids']}, same texts: {ix['same_texts']}, "
        f"same metadata: {ix['same_metadata']}",
        f"- largest difference between vector components: {ix['max_vector_diff']:.2e}",
        f"- same document registry: {ix['same_registry']}; both match the frozen corpus fingerprint: "
        f"{ix['frozen_fingerprint']}",
        "",
        "## Retrieval on the golden set (top 20 chunks per question)",
        "",
        "| method | questions | different rankings | largest score difference |",
        "|---|---|---|---|",
    ]
    for m, r in result["retrieval"].items():
        lines.append(f"| {m} | {r['questions']} | {', '.join(r['different_rankings']) or 'none'} | "
                     f"{r['max_score_diff']:.2e} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    from pmrag.evaluate import RetrieverFactory
    from pmrag.golden import load_questions
    from pmrag.index import make_embeddings

    settings = Settings.from_env()
    questions = load_questions(PROJECT_ROOT / "eval" / "golden_set.yaml")
    reranker = RetrieverFactory(settings, require_frozen=False)
    start = time.perf_counter()
    result = verify(settings, make_embeddings(settings), reranker.score_pairs, questions)
    meta = {"embedding_model": settings.embedding_model, "rerank_model": settings.rerank_model,
            "seconds": round(time.perf_counter() - start, 1)}
    out = PROJECT_ROOT / "results" / "ingest" / "equivalence.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"meta": meta, **result}, indent=2) + "\n")
    report = PROJECT_ROOT / "reports" / "ingest_equivalence.md"
    report.write_text(render(result, meta))
    print(render(result, meta))
    print(f"wrote {out.relative_to(PROJECT_ROOT)} and {report.relative_to(PROJECT_ROOT)} ({meta['seconds']}s)")
    return 0 if result["ok"] else 1
