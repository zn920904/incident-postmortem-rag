"""Regression gates: compare the system against a committed baseline.

    python -m pmrag.gates baseline   # write eval/baseline.json from the committed golden-set results
    python -m pmrag.gates show       # print the baseline and the thresholds derived from it

The gates themselves are pytest tests (tests/test_gates.py, marker `gate`, run with
`make gate` and in CI). There are two kinds:

Retrieval gate (live). Every retrieval method is re-run on the golden set and its
Recall@K, Hit@K and MRR must stay within a tolerance of the baseline. Retrieval needs no
LLM, so CI measures it for real on every push. Latency is not gated: it depends on the
machine.

Generation gate (replay). CI has no LLM, so it cannot regenerate answers. Instead it
replays the committed generation results through the current code and fails when they
no longer describe the current system:
  * a prompt hash or model name differs from the code (prompt edited, results not rerun);
  * re-running the deterministic steps (refusal detection, citation parsing) on the
    recorded answers gives different outcomes (post-processing changed, results stale);
  * the stored summary does not match the per-question rows (edited or truncated file);
  * the question IDs differ from the frozen golden set;
  * the scores fall below the baseline by more than the tolerance (a new run regressed).
So a change that would alter generation cannot reach main without a fresh run whose
numbers hold up.

Tolerances absorb run-to-run noise rather than hide regressions: they are about one
question's worth on the 24 answerable golden questions, and one negative refusal, which
is the variation seen between two runs of the same configuration (G-27).

A missing baseline or result file is a failure, never a skip.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from pmrag.config import PROJECT_ROOT

BASELINE_PATH = PROJECT_ROOT / "eval" / "baseline.json"
RESULTS_DIR = PROJECT_ROOT / "results"
GOLDEN_SET = PROJECT_ROOT / "eval" / "golden_set.yaml"

RETRIEVAL_METHODS = ("dense", "bm25", "hybrid", "hybrid-weighted", "rerank", "hybrid-rerank")
GENERATION_RUNS = ("golden_dense", "golden_dense_incidents")

RETRIEVAL_TOLERANCE = 0.05  # absolute drop allowed in Recall@K, Hit@K and MRR
GENERATION_TOLERANCE = {
    "faithfulness_mean": 0.05,         # may fall by at most this much
    "correctness_mean": 0.05,
    "negative_correct_refusals": 1,    # may fall by at most one question
    "answerable_false_refusals": 1,    # may rise by at most one question
    "invalid_citations": 3,            # may rise by at most this many
}
HIGHER_IS_BETTER = {"faithfulness_mean", "correctness_mean", "negative_correct_refusals"}


class GateError(Exception):
    """The gate cannot run: baseline or result file missing or malformed."""


@dataclass
class GateReport:
    name: str
    failures: list[str] = field(default_factory=list)
    checked: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.failures

    def __str__(self) -> str:
        head = f"{self.name}: {'PASS' if self.ok else 'FAIL'}"
        lines = [head] + [f"  ok   {c}" for c in self.checked] + [f"  FAIL {f}" for f in self.failures]
        return "\n".join(lines)


# ---------------------------------------------------------------- loading

def _show(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return path.name


def _read_json(path: Path, what: str) -> dict:
    if not path.exists():
        raise GateError(f"{what} not found: {_show(path)}")
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise GateError(f"{what} is not valid JSON: {_show(path)} ({exc})") from exc


def load_baseline(path: Path = BASELINE_PATH) -> dict:
    baseline = _read_json(path, "baseline")
    for key in ("retrieval", "generation"):
        if key not in baseline:
            raise GateError(f"baseline has no {key!r} section; regenerate it with `make baseline`")
    return baseline


def retrieval_result_path(method: str) -> Path:
    return RESULTS_DIR / "retrieval" / f"golden_{method}.json"


def generation_result_path(run: str) -> Path:
    return RESULTS_DIR / "generation" / f"{run}.json"


# ---------------------------------------------------------------- baseline

def retrieval_scores(result: dict) -> dict:
    k = result["k"]
    o = result["overall"]
    return {f"recall@{k}": o[f"recall@{k}"], f"hit@{k}": o[f"hit@{k}"], "mrr": o["mrr"]}


GENERATION_IDENTITY = ("gen_model", "judge_model", "prompt_version", "judge_prompt_version",
                       "verify_prompt_version", "method", "k")


def build_baseline() -> dict:
    """Baseline from the committed golden-set results. Run only as a deliberate step after
    a new evaluation run has been reviewed; the file is committed with the results."""
    methods, config, k = {}, None, None
    for method in RETRIEVAL_METHODS:
        result = _read_json(retrieval_result_path(method), f"retrieval result for {method}")
        if result.get("set") != "golden":
            raise GateError(f"{retrieval_result_path(method).name} is not a golden-set result")
        k = result["k"]
        methods[method] = retrieval_scores(result)
        config = config or {k2: v for k2, v in result.get("config", {}).items() if k2 != "rerank_model"}
    runs = {}
    for run in GENERATION_RUNS:
        result = _read_json(generation_result_path(run), f"generation result {run}")
        s = result["summary"]
        runs[run] = {
            **{key: result.get(key) for key in GENERATION_IDENTITY},
            "context": result.get("context", "sections"),
            **{metric: s[metric] for metric in GENERATION_TOLERANCE},
        }
    return {
        "note": "Written by `python -m pmrag.gates baseline` from the committed golden-set results. "
                "Update only together with new, reviewed results.",
        "retrieval": {"set": "golden", "k": k, "config": config, "tolerance": RETRIEVAL_TOLERANCE,
                      "methods": methods},
        "generation": {"tolerance": GENERATION_TOLERANCE, "runs": runs},
    }


# ---------------------------------------------------------------- retrieval gate

def check_retrieval(method: str, current: dict, baseline: dict) -> GateReport:
    report = GateReport(f"retrieval {method}")
    section = baseline["retrieval"]
    if method not in section["methods"]:
        report.failures.append(f"no baseline for method {method!r}")
        return report
    if current["k"] != section["k"]:
        report.failures.append(f"K is {current['k']}, baseline was measured at K={section['k']}")
        return report
    for key, expected in (section.get("config") or {}).items():
        actual = current.get("config", {}).get(key)
        if actual != expected:
            report.failures.append(f"config {key} is {actual!r}, baseline used {expected!r}; "
                                   "re-run the comparison and update the baseline")
    tol = section["tolerance"]
    now = retrieval_scores(current)
    for metric, base in section["methods"][method].items():
        value = now[metric]
        line = f"{metric} {value:.3f} vs baseline {base:.3f} (floor {base - tol:.3f})"
        (report.checked if value >= base - tol - 1e-9 else report.failures).append(line)
    return report


def rank_changes(current: dict, recorded: dict) -> list[str]:
    """Per-question first-relevant-rank differences, to explain a failing gate."""
    before = {q["id"]: q.get("first_relevant_rank") for q in recorded["questions"]}
    lines = []
    for q in current["questions"]:
        if "first_relevant_rank" not in q:
            continue
        old, new = before.get(q["id"]), q["first_relevant_rank"]
        if old != new:
            lines.append(f"{q['id']}: first relevant rank {old or '-'} -> {new or '-'}")
    return lines


# ---------------------------------------------------------------- generation gate

def current_identity() -> dict:
    from pmrag.config import Settings
    from pmrag.judge import JUDGE_PROMPT_VERSION, VERIFY_PROMPT_VERSION
    from pmrag.pipeline import PROMPT_VERSION

    s = Settings.from_env({})  # defaults only: CI must not depend on local overrides
    return {"gen_model": s.gen_model, "judge_model": s.judge_model, "prompt_version": PROMPT_VERSION,
            "judge_prompt_version": JUDGE_PROMPT_VERSION, "verify_prompt_version": VERIFY_PROMPT_VERSION,
            "k": s.top_k}


def replay_rows(rows: Sequence[dict]) -> list[str]:
    """Re-run the deterministic post-processing on recorded answers; list any outcome that
    the current code would record differently."""
    from pmrag.pipeline import is_refusal, parse_citations

    diffs = []
    for r in rows:
        refused = is_refusal(r["answer"])
        if refused != r["refused"]:
            diffs.append(f"{r['id']}: refusal detection now says {refused}, recorded {r['refused']}")
        cites = parse_citations(r["answer"])
        if cites != r["citations"]:
            diffs.append(f"{r['id']}: citations now parse as {cites}, recorded {r['citations']}")
        invalid = [c for c in cites if c not in set(r["context_sections"])]
        if invalid != r["invalid_citations"]:
            diffs.append(f"{r['id']}: invalid citations now {invalid}, recorded {r['invalid_citations']}")
    return diffs


def check_generation(run: str, result: dict, baseline: dict, golden_ids: Sequence[str],
                     identity: dict | None = None) -> GateReport:
    from pmrag.evaluate import summarize_generation

    report = GateReport(f"generation {run}")
    runs = baseline["generation"]["runs"]
    if run not in runs:
        report.failures.append(f"no baseline for generation run {run!r}")
        return report
    base = runs[run]
    identity = identity or current_identity()

    for key, expected in identity.items():
        if result.get(key) != expected:
            report.failures.append(
                f"{key} in results is {result.get(key)!r} but the code now has {expected!r}: "
                "the results no longer describe this system; rerun the generation evaluation")
    if not report.failures:
        report.checked.append("prompt hashes, models and K match the code")

    ids = [r["id"] for r in result["questions"]]
    if ids != list(golden_ids):
        missing = sorted(set(golden_ids) - set(ids))
        extra = sorted(set(ids) - set(golden_ids))
        report.failures.append(f"questions differ from the golden set (missing {missing}, unexpected {extra})")
    else:
        report.checked.append(f"all {len(ids)} golden questions present")

    diffs = replay_rows(result["questions"])
    if diffs:
        report.failures.append("replaying recorded answers through the current code changes outcomes:")
        report.failures.extend(f"  {d}" for d in diffs)
    else:
        report.checked.append("refusal detection and citation parsing reproduce the recorded outcomes")

    recomputed = summarize_generation(result["questions"])
    mismatched = [k for k, v in recomputed.items() if result["summary"].get(k) != v]
    if mismatched:
        report.failures.append(f"stored summary disagrees with the per-question rows on {mismatched}")
    else:
        report.checked.append("summary recomputed from the rows matches the stored summary")

    tolerance = baseline["generation"]["tolerance"]
    for metric, tol in tolerance.items():
        value, ref = recomputed.get(metric), base.get(metric)
        if value is None or ref is None:
            report.failures.append(f"{metric} missing (result {value!r}, baseline {ref!r})")
            continue
        if metric in HIGHER_IS_BETTER:
            ok, bound = value >= ref - tol - 1e-9, f"floor {ref - tol:g}"
        else:
            ok, bound = value <= ref + tol + 1e-9, f"ceiling {ref + tol:g}"
        (report.checked if ok else report.failures).append(f"{metric} {value:g} vs baseline {ref:g} ({bound})")
    if recomputed["judge_errors"] or recomputed["correctness_judge_errors"]:
        report.failures.append("judge errors in the recorded run; scores are incomplete")
    return report


# ---------------------------------------------------------------- dense search exactness

def exactness_report(store, embeddings, questions, n: int) -> tuple[list[str], dict]:
    """Compare the vector store's top-n chunks with brute-force cosine over every stored
    vector. Returns one line per question whose top-n misses a true neighbour, and the
    collection metadata (which holds the HNSW settings)."""
    import numpy as np

    col = store._collection
    data = col.get(include=["embeddings"])
    ids, matrix = data["ids"], np.asarray(data["embeddings"], dtype=float)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    lines = []
    for q in questions:
        vec = np.asarray(embeddings.embed_query(q.question), dtype=float)
        vec /= np.linalg.norm(vec)
        sims = matrix @ vec
        got = col.query(query_embeddings=[vec.tolist()], n_results=n)["ids"][0]
        weakest = min(sims[ids.index(c)] for c in got)
        # A chunk is missing only if it scores strictly better than the weakest returned one;
        # chunks tied at the cut-off may legitimately go either way.
        missing = [ids[j] for j in np.argsort(-sims, kind="stable")[:n]
                   if ids[j] not in set(got) and sims[j] > weakest + 1e-6]
        if missing:
            lines.append(f"{q.id}: {len(missing)} of the true top {n} not returned, e.g. {missing[0]}")
    return lines, dict(col.metadata or {})


# ---------------------------------------------------------------- generation context replay

def context_diffs(rows: Sequence[dict], selected: dict[str, list[str]]) -> list[str]:
    """Questions whose recorded LLM context differs from what retrieval selects now. Any
    difference means the recorded answers came from a different input."""
    diffs = []
    for r in rows:
        now = selected.get(r["id"])
        if now != r["context_sections"]:
            diffs.append(f"{r['id']}: context now {now}, recorded {r['context_sections']}")
    return diffs


def select_contexts(result: dict, retriever, docs, questions) -> dict[str, list[str]]:
    """Re-run retrieval and context selection (no LLM) for every question in a generation result."""
    from pmrag.pipeline import RAGPipeline
    from pmrag.retrieval import CANDIDATES, rank_sections

    pipe = RAGPipeline(retriever, llm=None, docs=docs, k=result["k"], context_mode=result.get("context", "sections"))
    return {q.id: pipe.select_sections(rank_sections(retriever.search(q.question, n=CANDIDATES)))
            for q in questions}


def golden_question_ids() -> list[str]:
    from pmrag.golden import load_questions

    return [q.id for q in load_questions(GOLDEN_SET)]


# ---------------------------------------------------------------- command line

def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m pmrag.gates")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("baseline", help="write eval/baseline.json from the committed golden-set results")
    sub.add_parser("show", help="print the baseline and its thresholds")
    sub.add_parser("exactness", help="compare dense search with brute-force cosine on the golden set")
    ctx = sub.add_parser("contexts", help="check whether recorded generation contexts match current retrieval")
    ctx.add_argument("files", nargs="+", help="results/generation/*.json")
    args = parser.parse_args(argv)
    if args.command in ("exactness", "contexts"):
        return _run_live(args)
    try:
        if args.command == "baseline":
            baseline = build_baseline()
            BASELINE_PATH.write_text(json.dumps(baseline, indent=2) + "\n")
            print(f"written to {BASELINE_PATH.relative_to(PROJECT_ROOT)}")
        else:
            baseline = load_baseline()
        r = baseline["retrieval"]
        print(f"retrieval (golden, K={r['k']}, tolerance {r['tolerance']}):")
        for method, scores in r["methods"].items():
            print(f"  {method:<16}" + "  ".join(f"{m} {v:.3f}" for m, v in scores.items()))
        g = baseline["generation"]
        print("generation (replayed; tolerance " + ", ".join(f"{m} {t}" for m, t in g["tolerance"].items()) + "):")
        for run, b in g["runs"].items():
            print(f"  {run:<24}prompt {b['prompt_version']}  judge {b['judge_prompt_version']}  "
                  + "  ".join(f"{m} {b[m]}" for m in g["tolerance"]))
    except GateError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


def _run_live(args) -> int:
    from pmrag.config import Settings
    from pmrag.evaluate import RetrieverFactory, load_set
    from pmrag.retrieval import CANDIDATES

    settings = Settings.from_env()
    factory = RetrieverFactory(settings)
    if args.command == "exactness":
        from pmrag.index import make_embeddings

        questions = load_set("golden", final=False)
        lines, meta = exactness_report(factory.dense().store, make_embeddings(settings), questions, CANDIDATES)
        print(f"collection metadata: {meta}")
        print(f"{len(lines)} of {len(questions)} golden questions miss a true top-{CANDIDATES} chunk")
        for line in lines:
            print(f"  {line}")
        return 1 if lines else 0

    from pmrag.corpus import load_corpus

    docs = load_corpus(settings.data_dir, PROJECT_ROOT)
    failed = 0
    for name in args.files:
        path = Path(name)
        result = json.loads(path.read_text())
        questions = load_set(result["set"], final=True)
        selected = select_contexts(result, factory(result["method"]), docs, questions)
        diffs = context_diffs(result["questions"], selected)
        failed += bool(diffs)
        print(f"{path.name}: {len(diffs)} of {len(result['questions'])} questions would get a different context")
        for line in diffs:
            print(f"  {line}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
