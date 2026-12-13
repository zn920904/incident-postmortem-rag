"""Evaluation command line.

    python -m pmrag.evaluate retrieval --method dense
    python -m pmrag.evaluate retrieval --method dense --set holdout --final
    python -m pmrag.evaluate judge-calibration
    python -m pmrag.evaluate generation --method dense [--limit 3]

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


def evaluate_generation(pipeline, judge, questions: Sequence[Question], progress: bool = True) -> dict:
    """Answer every question, judge faithfulness, and score refusals and citations."""
    rows = []
    for i, q in enumerate(questions, start=1):
        start = time.perf_counter()
        ans = pipeline.answer(q.question)
        context = "\n\n".join(b.render() for b in ans.context)
        faith = None if ans.refused else judge.faithfulness(ans.text, context)
        row = {
            "id": q.id,
            "use_case": q.use_case,
            "answerable": q.answerable,
            "answer": ans.text,
            "refused": ans.refused,
            "context_sections": ans.context_ids,
            "citations": ans.citations,
            "invalid_citations": ans.invalid_citations,
            "top_score": round(ans.top_score, 4) if ans.top_score is not None else None,
            "retrieval_ms": round(ans.retrieval_ms, 1),
            "generation_ms": round(ans.generation_ms, 1),
            "faithfulness": round(faith.score, 4) if faith and faith.score is not None else None,
            "judge_errors": faith.judge_errors if faith else 0,
            "claims": [c.__dict__ for c in faith.claims] if faith else [],
        }
        if q.answerable:
            relevant = set(q.relevant_sections)
            row["context_recall"] = round(len(relevant & set(ans.context_ids)) / len(relevant), 4)
            row["cites_relevant_section"] = bool(relevant & set(ans.citations))
        rows.append(row)
        if progress:
            took = time.perf_counter() - start
            faith_txt = "refused" if ans.refused else f"faithfulness {row['faithfulness']}"
            print(f"  [{i}/{len(questions)}] {q.id} {faith_txt}  ({took:.0f}s)", flush=True)
    return {"summary": summarize_generation(rows), "questions": rows}


def summarize_generation(rows: Sequence[dict]) -> dict:
    answerable = [r for r in rows if r["answerable"]]
    negatives = [r for r in rows if not r["answerable"]]
    answered = [r for r in rows if not r["refused"]]
    scored = [r for r in answered if r["faithfulness"] is not None]
    claims = [c for r in rows for c in r["claims"]]

    def rate(part: int, whole: int) -> float | None:
        return round(part / whole, 4) if whole else None

    gen_ms = [r["generation_ms"] for r in answered] or [0.0]
    return {
        "questions": len(rows),
        "faithfulness_mean": rate(sum(r["faithfulness"] for r in scored), len(scored)),
        "answers_fully_faithful": sum(r["faithfulness"] == 1.0 for r in scored),
        "answers_scored": len(scored),
        "claims_total": len(claims),
        "claims_unsupported": sum(not c["supported"] for c in claims),
        "judge_errors": sum(r["judge_errors"] for r in rows),
        "answerable_answered_rate": rate(sum(not r["refused"] for r in answerable), len(answerable)),
        "answerable_false_refusals": sum(r["refused"] for r in answerable),
        "negative_correct_refusals": sum(r["refused"] for r in negatives),
        "negative_total": len(negatives),
        "answers_citing_relevant_section": sum(r.get("cites_relevant_section", False) for r in answerable),
        "answers_without_citation": sum(not r["citations"] for r in answered),
        "invalid_citations": sum(len(r["invalid_citations"]) for r in rows),
        "generation_ms_p50": round(percentile(gen_ms, 50), 1),
        "generation_ms_p95": round(percentile(gen_ms, 95), 1),
    }


def print_generation_summary(result: dict) -> None:
    s = result["summary"]
    print(f"method {result['method']}  generator {result['gen_model']}  judge {result['judge_model']}")
    print(f"  faithfulness mean {s['faithfulness_mean']}  fully faithful {s['answers_fully_faithful']}/{s['answers_scored']}"
          f"  unsupported claims {s['claims_unsupported']}/{s['claims_total']}  judge errors {s['judge_errors']}")
    print(f"  answerable answered {s['answerable_answered_rate']}  false refusals {s['answerable_false_refusals']}"
          f"  negatives refused {s['negative_correct_refusals']}/{s['negative_total']}")
    print(f"  citing a relevant section {s['answers_citing_relevant_section']}  no citation {s['answers_without_citation']}"
          f"  invalid citations {s['invalid_citations']}")
    print(f"  generation latency p50 {s['generation_ms_p50'] / 1000:.1f}s  p95 {s['generation_ms_p95'] / 1000:.1f}s")


def run_generation(args, settings: Settings) -> int:
    from pmrag.corpus import load_corpus
    from pmrag.judge import JUDGE_PROMPT_VERSION, Judge
    from pmrag.llm import generator_llm, judge_llm
    from pmrag.pipeline import PROMPT_VERSION, RAGPipeline

    questions = load_set(args.set_name, args.final)
    if args.limit:
        questions = questions[: args.limit]
    docs = load_corpus(settings.data_dir, PROJECT_ROOT)
    k = args.k or settings.top_k
    pipeline = RAGPipeline(build_retriever(args.method, settings), generator_llm(settings), docs, k=k)
    judge = Judge(judge_llm(settings))
    print(f"answering {len(questions)} questions with {settings.gen_model}, judging with {settings.judge_model}")
    result = {
        "set": args.set_name,
        "method": args.method,
        "k": k,
        "gen_model": settings.gen_model,
        "judge_model": settings.judge_model,
        "prompt_version": PROMPT_VERSION,
        "judge_prompt_version": JUDGE_PROMPT_VERSION,
        **evaluate_generation(pipeline, judge, questions),
    }
    print_generation_summary(result)
    if args.limit:
        print("--limit given: smoke run, results not written")
        return 0
    out = RESULTS_DIR / "generation" / f"{args.set_name}_{args.method}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"written to {os.path.relpath(out, PROJECT_ROOT)}")
    return 0


def run_judge_calibration(args, settings: Settings) -> int:
    from pmrag.corpus import load_corpus
    from pmrag.golden import load_claims, section_index
    from pmrag.judge import JUDGE_PROMPT_VERSION, Judge, calibrate
    from pmrag.llm import judge_llm

    claims = load_claims(EVAL_DIR / "judge_calibration.yaml")
    sections = section_index(load_corpus(settings.data_dir, PROJECT_ROOT))
    print(f"judging {len(claims)} labelled claims with {settings.judge_model}")
    start = time.perf_counter()
    report = calibrate(Judge(judge_llm(settings)), claims, sections)
    took = time.perf_counter() - start
    d = report.as_dict()
    print(f"  agreement {d['agreement']:.3f}  Cohen's kappa {d['kappa']:.3f}  judge errors {d['judge_errors']}")
    print(f"  catching unsupported claims: precision {d['unsupported_precision']:.3f}  recall {d['unsupported_recall']:.3f}")
    for kind, v in d["by_kind"].items():
        print(f"    {kind:<14} n={v['n']:<3} agreement {v['agreement']:.3f}")
    for row in d["disagreements"]:
        print(f"    disagree {row['id']} ({row['kind']}): human={row['human']} judge={row['judge']}  {row['reason']}")
    print(f"  took {took:.0f}s")
    out = RESULTS_DIR / "judge_calibration.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"judge_model": settings.judge_model, "judge_prompt_version": JUDGE_PROMPT_VERSION,
                               **d}, indent=2) + "\n")
    print(f"written to {os.path.relpath(out, PROJECT_ROOT)}")
    return 0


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
    g = sub.add_parser("generation", help="answer with the LLM and judge faithfulness")
    g.add_argument("--method", default="dense")
    g.add_argument("--set", dest="set_name", choices=sorted(SETS), default="golden")
    g.add_argument("--final", action="store_true", help="required to evaluate the holdout set")
    g.add_argument("--k", type=int, default=None)
    g.add_argument("--limit", type=int, default=0, help="only the first N questions; nothing is written")
    sub.add_parser("judge-calibration", help="measure judge agreement with hand-labelled claims")
    args = parser.parse_args(argv)

    settings = Settings.from_env()
    if args.command == "generation":
        return run_generation(args, settings)
    if args.command == "judge-calibration":
        return run_judge_calibration(args, settings)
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
