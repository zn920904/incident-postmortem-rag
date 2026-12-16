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


METHODS = ("dense", "bm25", "hybrid", "hybrid-weighted", "rerank", "hybrid-rerank")


class RetrieverFactory:
    """Builds retrievers by name, sharing the expensive parts (vector store, BM25 index,
    cross-encoder) between methods within one run."""

    def __init__(self, settings: Settings, require_frozen: bool = True) -> None:
        """require_frozen: refuse an index that is not the frozen evaluation corpus
        (eval/corpus.json). Evaluations and gates keep it; the served pipeline does not."""
        self.settings = settings
        self.require_frozen = require_frozen
        self._dense = None
        self._bm25 = None
        self._cross_encoder = None

    def dense(self):
        if self._dense is None:
            from pmrag.index import make_client, make_embeddings, open_store
            from pmrag.ingest import frozen_corpus_problem
            from pmrag.retrieval import DenseRetriever

            client = make_client(self.settings)
            store = open_store(self.settings, make_embeddings(self.settings), client)
            if store._collection.count() == 0:
                raise SystemExit("The index is empty; run `python -m pmrag.index` first.")
            problem = frozen_corpus_problem(store, client, self.settings) if self.require_frozen else None
            if problem:
                raise SystemExit(f"Refusing to evaluate: {problem}.")
            self._dense = DenseRetriever(store)
        return self._dense

    def bm25(self):
        """BM25 over the chunks stored in the index, so keyword search covers exactly the
        incidents dense search covers, ingested ones included."""
        if self._bm25 is None:
            from pmrag.ingest import load_indexed
            from pmrag.retrieval import BM25Retriever

            store = self.dense().store
            _, chunks = load_indexed(store, store._client, self.settings)
            self._bm25 = BM25Retriever(chunks)
        return self._bm25

    def score_pairs(self, pairs):
        if self._cross_encoder is None:
            from sentence_transformers import CrossEncoder

            from pmrag.index import configure_torch

            configure_torch(self.settings)
            self._cross_encoder = CrossEncoder(self.settings.rerank_model)
        return self._cross_encoder.predict(pairs, batch_size=32, show_progress_bar=False)

    def __call__(self, method: str, settings: Settings | None = None) -> Retriever:
        from pmrag.retrieval import HybridRetriever, RerankRetriever

        if method == "dense":
            return self.dense()
        if method == "bm25":
            return self.bm25()
        if method == "hybrid":
            return HybridRetriever(self.dense(), self.bm25(), mode="rrf")
        if method == "hybrid-weighted":
            return HybridRetriever(self.dense(), self.bm25(), mode="weighted", alpha=0.5)
        if method == "rerank":
            return RerankRetriever(self.dense(), self.score_pairs)
        if method == "hybrid-rerank":
            return RerankRetriever(HybridRetriever(self.dense(), self.bm25(), mode="rrf"), self.score_pairs)
        raise SystemExit(f"Unknown method {method!r}; choose from {', '.join(METHODS)}")


def build_retriever(method: str, settings: Settings) -> Retriever:
    return RetrieverFactory(settings)(method)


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
    """Answer every question, judge faithfulness and correctness, and score refusals and citations."""
    from pmrag.judge import answer_correctness

    rows = []
    for i, q in enumerate(questions, start=1):
        start = time.perf_counter()
        ans = pipeline.answer(q.question)
        context = "\n\n".join(b.render() for b in ans.context)
        faith = None if ans.refused else judge.faithfulness(ans.text, context, question=q.question)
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
            corr = answer_correctness(judge, q.question, q.expected_answer, ans.text, ans.refused)
            row["correctness"] = round(corr.score, 4) if corr.score is not None else None
            row["correctness_judge_errors"] = corr.judge_errors
            row["expected_facts"] = [f.__dict__ for f in corr.facts]
        rows.append(row)
        if progress:
            took = time.perf_counter() - start
            faith_txt = "refused" if ans.refused else f"faithfulness {row['faithfulness']}"
            corr_txt = f"  correctness {row['correctness']}" if q.answerable else ""
            print(f"  [{i}/{len(questions)}] {q.id} {faith_txt}{corr_txt}  ({took:.0f}s)", flush=True)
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
    corr = [r["correctness"] for r in answerable if r.get("correctness") is not None]
    return {
        "correctness_mean": rate(sum(corr), len(corr)),
        "answers_fully_correct": sum(c == 1.0 for c in corr),
        "correctness_scored": len(corr),
        "correctness_judge_errors": sum(r.get("correctness_judge_errors", 0) for r in answerable),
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
    print(f"method {result['method']}  context {result.get('context', 'sections')}  "
          f"generator {result['gen_model']}  judge {result['judge_model']}")
    print(f"  correctness mean {s['correctness_mean']}  fully correct {s['answers_fully_correct']}/{s['correctness_scored']}"
          f"  judge errors {s['correctness_judge_errors']}")
    print(f"  faithfulness mean {s['faithfulness_mean']}  fully faithful {s['answers_fully_faithful']}/{s['answers_scored']}"
          f"  unsupported claims {s['claims_unsupported']}/{s['claims_total']}  judge errors {s['judge_errors']}")
    print(f"  answerable answered {s['answerable_answered_rate']}  false refusals {s['answerable_false_refusals']}"
          f"  negatives refused {s['negative_correct_refusals']}/{s['negative_total']}")
    print(f"  citing a relevant section {s['answers_citing_relevant_section']}  no citation {s['answers_without_citation']}"
          f"  invalid citations {s['invalid_citations']}")
    print(f"  generation latency p50 {s['generation_ms_p50'] / 1000:.1f}s  p95 {s['generation_ms_p95'] / 1000:.1f}s")


def run_generation(args, settings: Settings) -> int:
    from pmrag.corpus import load_corpus
    from pmrag.judge import JUDGE_PROMPT_VERSION, VERIFY_PROMPT_VERSION, Judge
    from pmrag.llm import generator_llm, judge_llm
    from pmrag.pipeline import PROMPT_VERSION, RAGPipeline

    questions = load_set(args.set_name, args.final)
    if args.limit:
        questions = questions[: args.limit]
    docs = load_corpus(settings.data_dir, PROJECT_ROOT)
    k = args.k or settings.top_k
    # Generation is never cached here: its latency is a reported metric. Judge calls are
    # cached, so an interrupted run resumes without repeating them.
    pipeline = RAGPipeline(build_retriever(args.method, settings), generator_llm(settings, cache=False), docs, k=k,
                           context_mode=args.context)
    judge = Judge(judge_llm(settings))
    print(f"answering {len(questions)} questions with {settings.gen_model}, judging with {settings.judge_model}")
    result = {
        "set": args.set_name,
        "method": args.method,
        "context": args.context,
        "k": k,
        "gen_model": settings.gen_model,
        "judge_model": settings.judge_model,
        "prompt_version": PROMPT_VERSION,
        "judge_prompt_version": JUDGE_PROMPT_VERSION,
        "verify_prompt_version": VERIFY_PROMPT_VERSION,
        **evaluate_generation(pipeline, judge, questions),
    }
    print_generation_summary(result)
    if args.limit:
        print("--limit given: smoke run, results not written")
        return 0
    suffix = "" if args.context == "sections" else f"_{args.context}"
    out = RESULTS_DIR / "generation" / f"{args.set_name}_{args.method}{suffix}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"written to {os.path.relpath(out, PROJECT_ROOT)}")
    return 0


def run_judge_calibration(args, settings: Settings) -> int:
    from pmrag.corpus import load_corpus
    from pmrag.golden import load_claims, section_index
    from pmrag.judge import VERIFY_PROMPT_VERSION, Judge, calibrate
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
    out.write_text(json.dumps({"judge_model": settings.judge_model, "verify_prompt_version": VERIFY_PROMPT_VERSION,
                               **d}, indent=2) + "\n")
    print(f"written to {os.path.relpath(out, PROJECT_ROOT)}")
    return 0


def _ratio(x: float) -> str:
    return "<0.1x" if x < 0.1 else f"{x:.1f}x"


def compare_table(results: Sequence[dict]) -> str:
    """Markdown report comparing retrieval methods on the same question set."""
    k = results[0]["k"]
    base = next((r for r in results if r["method"] == "dense"), results[0])
    base_p50 = base["latency_ms"]["p50"] or 1.0
    lines = [
        f"# Retrieval comparison ({results[0].get('set', 'golden')} set, K={k})",
        "",
        "Generated by `python -m pmrag.evaluate compare`. Section-level scores over "
        f"{results[0]['overall']['n']} answerable questions; latency is the median of repeated "
        "runs per question, then p50/p95 across questions, measured on the machine that produced this file.",
        "",
        f"| Method | Recall@{k} | Hit@{k} | Top-1 hits | MRR | NDCG@{k} | p50 ms | p95 ms | p50 vs dense |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        o, lat = r["overall"], r["latency_ms"]
        lines.append(
            f"| {r['method']} | {o[f'recall@{k}']:.3f} | {o[f'hit@{k}']:.3f} | {o['top1_hits']}/{o['n']} | "
            f"{o['mrr']:.3f} | {o[f'ndcg@{k}']:.3f} | {lat['p50']:.1f} | {lat['p95']:.1f} | "
            f"{_ratio(lat['p50'] / base_p50)} |"
        )
    use_cases = sorted({uc for r in results for uc in r["by_use_case"]})
    lines += ["", f"## Recall@{k} by use case", "",
              "| Method | " + " | ".join(f"{uc} (n={results[0]['by_use_case'][uc]['n']})" for uc in use_cases) + " |",
              "|---|" + "---|" * len(use_cases)]
    for r in results:
        lines.append(f"| {r['method']} | " + " | ".join(
            f"{r['by_use_case'][uc][f'recall@{k}']:.3f}" for uc in use_cases) + " |")
    lines += ["", "## Rank of the first relevant section per question", "",
              "`-` means no relevant section among the retrieved candidates.", "",
              "| Question | " + " | ".join(r["method"] for r in results) + " |",
              "|---|" + "---|" * len(results)]
    per_method = [{q["id"]: q for q in r["questions"]} for r in results]
    for q in results[0]["questions"]:
        if "first_relevant_rank" not in q:
            continue
        cells = [str(m[q["id"]]["first_relevant_rank"] or "-") for m in per_method]
        lines.append(f"| {q['id']} {q['use_case']} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def run_compare(args, settings: Settings) -> int:
    questions = load_set(args.set_name, args.final)
    factory = RetrieverFactory(settings)
    k = args.k or settings.top_k
    results = []
    for method in args.methods.split(","):
        print(f"\n== {method}")
        result = evaluate_retrieval(factory(method.strip()), questions, k=k, repeats=args.repeats)
        result["config"] = {"embedding_model": settings.embedding_model, "rerank_model": settings.rerank_model,
                            **_chunk_config()}
        print_summary(result)
        write_result(result, args.set_name)
        results.append({"set": args.set_name, **result})
    report = PROJECT_ROOT / "reports" / f"compare_{args.set_name}.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(compare_table(results))
    print(f"\nreport written to {os.path.relpath(report, PROJECT_ROOT)}")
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
    g.add_argument("--context", choices=("sections", "incidents"), default="sections",
                   help="give the LLM the top K sections, or every section of the top 2 incidents")
    sub.add_parser("judge-calibration", help="measure judge agreement with hand-labelled claims")
    c = sub.add_parser("compare", help="evaluate several retrieval methods and write reports/compare_<set>.md")
    c.add_argument("--methods", default=",".join(METHODS))
    c.add_argument("--set", dest="set_name", choices=sorted(SETS), default="golden")
    c.add_argument("--final", action="store_true", help="required to evaluate the holdout set")
    c.add_argument("--k", type=int, default=None)
    c.add_argument("--repeats", type=int, default=3)
    f = sub.add_parser("filters", help="retrieval with and without the filters in eval/filter_set.yaml")
    f.add_argument("--methods", default="dense,rerank")
    f.add_argument("--k", type=int, default=None)
    f.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args(argv)

    settings = Settings.from_env()
    if args.command == "filters":
        from pmrag import filter_eval

        return filter_eval.main(args, settings)
    if args.command == "generation":
        return run_generation(args, settings)
    if args.command == "judge-calibration":
        return run_judge_calibration(args, settings)
    if args.command == "compare":
        return run_compare(args, settings)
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
