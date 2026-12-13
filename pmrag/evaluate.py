"""Evaluation command line.

    python -m pmrag.evaluate retrieval --method dense
    python -m pmrag.evaluate retrieval --method dense --set holdout --final

Retrieval evaluation fetches CANDIDATES chunks per question, collapses them to a
section ranking, and scores the top K sections against the frozen labels. Results are
written to results/retrieval/<set>_<method>.json with per-question detail, so every
number in the README can be traced to a file in the repository.

The holdout set is refused unless --final is given: it is evaluated once, at the end,
and never used to choose settings.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path

from pmrag.config import PROJECT_ROOT, Settings
from pmrag.golden import Question, load_questions
from pmrag.metrics import evaluate_rankings, first_relevant_rank, hit_at_k, recall_at_k
from pmrag.retrieval import CANDIDATES, Retriever, rank_sections

EVAL_DIR = PROJECT_ROOT / "eval"
RESULTS_DIR = PROJECT_ROOT / "results"
SETS = {"golden": "golden_set.yaml", "holdout": "holdout_set.yaml"}


def percentile(values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile (q in 0..100) of a non-empty list."""
    ordered = sorted(values)
    rank = max(1, min(len(ordered), math.ceil(q / 100 * len(ordered))))
    return ordered[rank - 1]


def timed_search(retriever: Retriever, query: str, repeats: int) -> tuple[list, float]:
    """Run the search `repeats` times; return the hits and the median latency in ms."""
    timings, hits = [], []
    for _ in range(repeats):
        start = time.perf_counter()
        hits = retriever.search(query, n=CANDIDATES)
        timings.append((time.perf_counter() - start) * 1000)
    return hits, statistics.median(timings)


def evaluate_retrieval(retriever: Retriever, questions: Sequence[Question], k: int = 4,
                       repeats: int = 3, warmup: int = 2) -> dict:
    for q in questions[:warmup]:  # load models and caches before timing
        retriever.search(q.question, n=CANDIDATES)

    rows, latencies = [], []
    for q in questions:
        hits, ms = timed_search(retriever, q.question, repeats)
        latencies.append(ms)
        ranked = rank_sections(hits)
        row = {
            "id": q.id,
            "use_case": q.use_case,
            "relevant": list(q.relevant_sections),
            "ranked_sections": ranked[:10],
            "top1_score": round(hits[0].score, 4) if hits else None,
            "latency_ms": round(ms, 2),
        }
        if q.answerable:
            row.update({
                "first_relevant_rank": first_relevant_rank(ranked, q.relevant_sections),
                f"hit@{k}": hit_at_k(ranked, q.relevant_sections, k),
                f"recall@{k}": round(recall_at_k(ranked, q.relevant_sections, k), 4),
            })
        rows.append((q, ranked, row))

    answerable = [(ranked, q.relevant_sections) for q, ranked, _ in rows if q.answerable]
    by_use_case = {}
    for uc in sorted({q.use_case for q, _, _ in rows if q.answerable}):
        subset = [(ranked, q.relevant_sections) for q, ranked, _ in rows if q.use_case == uc]
        by_use_case[uc] = _rounded(evaluate_rankings(subset, k).as_dict())

    return {
        "method": retriever.name,
        "k": k,
        "candidates": CANDIDATES,
        "questions_total": len(questions),
        "overall": _rounded(evaluate_rankings(answerable, k).as_dict()),
        "by_use_case": by_use_case,
        "latency_ms": {
            "p50": round(percentile(latencies, 50), 2),
            "p95": round(percentile(latencies, 95), 2),
            "repeats_per_question": repeats,
        },
        "questions": [row for _, _, row in rows],
    }


def _rounded(d: dict) -> dict:
    return {key: round(v, 4) if isinstance(v, float) else v for key, v in d.items()}


def load_set(name: str, final: bool) -> list[Question]:
    if name == "holdout" and not final:
        raise SystemExit("The holdout set is evaluated once at the end; pass --final to confirm.")
    return load_questions(EVAL_DIR / SETS[name])


def build_retriever(method: str, settings: Settings) -> Retriever:
    from pmrag.index import make_embeddings, open_store
    from pmrag.retrieval import DenseRetriever

    if method == "dense":
        store = open_store(settings, make_embeddings(settings))
        if store._collection.count() == 0:
            raise SystemExit("The index is empty; run `python -m pmrag.index` first.")
        return DenseRetriever(store)
    raise SystemExit(f"Unknown method {method!r}")


def print_summary(result: dict) -> None:
    k = result["k"]
    o = result["overall"]
    print(f"method {result['method']}  K={k}  answerable={o['n']}/{result['questions_total']}")
    print(f"  recall@{k} {o[f'recall@{k}']:.3f}  hit@{k} {o[f'hit@{k}']:.3f}  "
          f"top1 {o['top1_hits']}/{o['n']}  MRR {o['mrr']:.3f}  NDCG@{k} {o[f'ndcg@{k}']:.3f}")
    lat = result["latency_ms"]
    print(f"  latency p50 {lat['p50']:.1f} ms  p95 {lat['p95']:.1f} ms")
    print(f"  {'use case':<14}{'n':>3}{'recall':>9}{'hit':>7}{'MRR':>7}")
    for uc, s in result["by_use_case"].items():
        print(f"  {uc:<14}{s['n']:>3}{s[f'recall@{k}']:>9.3f}{s[f'hit@{k}']:>7.3f}{s['mrr']:>7.3f}")
    misses = [r for r in result["questions"] if r.get(f"recall@{k}", 1) < 1]
    if misses:
        print(f"  questions with recall@{k} < 1:")
        for r in misses:
            rank = r["first_relevant_rank"]
            where = f"first relevant section at rank {rank}" if rank else f"no relevant section in top {CANDIDATES} chunks"
            print(f"    {r['id']} {r['use_case']:<13} recall {r[f'recall@{k}']:.2f}  {where}")


def write_result(result: dict, set_name: str) -> Path:
    out = RESULTS_DIR / "retrieval" / f"{set_name}_{result['method']}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"set": set_name, **result}, indent=2) + "\n")
    return out


def main(argv: Sequence[str] | None = None, retriever_factory: Callable[[str, Settings], Retriever] = build_retriever) -> int:
    parser = argparse.ArgumentParser(prog="python -m pmrag.evaluate")
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("retrieval", help="score retrieval against the labelled sections")
    r.add_argument("--method", default="dense")
    r.add_argument("--set", dest="set_name", choices=sorted(SETS), default="golden")
    r.add_argument("--final", action="store_true", help="required to evaluate the holdout set")
    r.add_argument("--k", type=int, default=None, help="cutoff K (default: TOP_K setting)")
    r.add_argument("--repeats", type=int, default=3, help="timed runs per question; median is kept")
    r.add_argument("--no-write", action="store_true", help="print only, do not write results/")
    args = parser.parse_args(argv)

    settings = Settings.from_env()
    questions = load_set(args.set_name, args.final)
    retriever = retriever_factory(args.method, settings)
    result = evaluate_retrieval(retriever, questions, k=args.k or settings.top_k, repeats=args.repeats)
    result["config"] = {"embedding_model": settings.embedding_model, **_chunk_config()}
    print_summary(result)
    if not args.no_write:
        out = write_result(result, args.set_name)
        print(f"written to {os.path.relpath(out, PROJECT_ROOT)}")
    return 0


def _chunk_config() -> dict:
    from pmrag.chunking import ChunkConfig

    return ChunkConfig().as_dict()


if __name__ == "__main__":
    sys.exit(main())
