"""Retrieval diagnostics computed from committed evaluation results.

    python -m pmrag.diagnose            # writes reports/diagnose_golden.md and results/diagnostics/golden.json

Reads results/retrieval/golden_<method>.json (written by `python -m pmrag.evaluate compare`)
and the corpus; loads no models and calls no LLM, so every number here can be recomputed
from files in the repository.

Four analyses, all declared before they were first run:

1. Threshold: can a relevance-score threshold on the top hit separate answerable
   questions from questions the corpus cannot answer? Reported as ROC AUC (probability
   that a random answerable question scores above a random negative one; 0.5 = chance)
   and the best balanced accuracy over all thresholds.
2. Truncation: recall at K = 1..10, and every question with recall@4 < 1 classified as
   truncated (first relevant section at rank 5-10), deep (rank > 10) or not retrieved.
3. Incident-level hit@K: is the right incident among the top K sections, regardless of
   which section? Secondary to the section-level metrics, never a replacement.
4. Label audit candidates: unlabelled sections of a labelled incident whose coverage of
   the expected answer's key terms is at least that of the least-covered labelled
   section. Candidates are reviewed by hand; this module never changes a label.
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from pmrag.config import PROJECT_ROOT, Settings
from pmrag.corpus import load_corpus
from pmrag.golden import Question, load_questions, section_index
from pmrag.metrics import dedupe, recall_at_k
from pmrag.retrieval import tokenize

RESULTS = PROJECT_ROOT / "results"
REPORTS = PROJECT_ROOT / "reports"
THRESHOLD_METHODS = ("dense", "rerank")   # scores comparable across queries
ALL_METHODS = ("dense", "bm25", "hybrid", "hybrid-weighted", "rerank", "hybrid-rerank")
K_CURVE = (1, 2, 4, 6, 8, 10)


# ------------------------------------------------------------------ 1. threshold

def roc_auc(positive: Sequence[float], negative: Sequence[float]) -> float:
    """P(score of a random positive > score of a random negative); ties count half."""
    if not positive or not negative:
        raise ValueError("need scores for both classes")
    wins = sum((p > n) + 0.5 * (p == n) for p in positive for n in negative)
    return wins / (len(positive) * len(negative))


def threshold_sweep(positive: Sequence[float], negative: Sequence[float]) -> dict:
    """Try every observed score as a threshold (answer if top score >= threshold)."""
    best = None
    rows = []
    for t in sorted(set(positive) | set(negative)):
        kept = sum(p >= t for p in positive) / len(positive)       # answerable still answered
        rejected = sum(n < t for n in negative) / len(negative)    # negatives refused
        row = {"threshold": round(t, 4), "answerable_kept": round(kept, 4),
               "negatives_rejected": round(rejected, 4), "balanced_accuracy": round((kept + rejected) / 2, 4)}
        rows.append(row)
        if best is None or row["balanced_accuracy"] > best["balanced_accuracy"]:
            best = row
    all_rejected = [r for r in rows if r["negatives_rejected"] == 1.0]
    return {
        "auc": round(roc_auc(positive, negative), 4),
        "best": best,
        "reject_all_negatives": all_rejected[0] if all_rejected else None,
        "highest_negative": round(max(negative), 4),
        "answerable_below_highest_negative": sum(p <= max(negative) for p in positive),
        "answerable_n": len(positive),
        "negative_n": len(negative),
    }


# ------------------------------------------------------------------ 2. truncation

def classify_miss(first_rank: int | None, k: int, shown: int = 10) -> str:
    if first_rank is None:
        return "not-retrieved"
    if first_rank <= k:
        return "partial"        # something relevant in top K, but not every labelled section
    if first_rank <= shown:
        return "truncated"      # relevant section just below the cut-off
    return "deep"


def truncation(result: dict, k: int) -> dict:
    rows = [q for q in result["questions"] if q.get("relevant")]
    curve = {kk: round(sum(recall_at_k(dedupe(q["ranked_sections"]), q["relevant"], kk) for q in rows) / len(rows), 4)
             for kk in K_CURVE}
    misses = []
    for q in rows:
        if q[f"recall@{k}"] < 1:
            misses.append({"id": q["id"], "use_case": q["use_case"], f"recall@{k}": q[f"recall@{k}"],
                           "first_relevant_rank": q["first_relevant_rank"],
                           "kind": classify_miss(q["first_relevant_rank"], k)})
    counts = {kind: sum(m["kind"] == kind for m in misses) for kind in ("partial", "truncated", "deep", "not-retrieved")}
    return {"recall_at_k": curve, "misses": misses, "miss_counts": counts}


# ------------------------------------------------------------------ 3. incident level

def incident_hit_at_k(result: dict, k: int) -> float:
    rows = [q for q in result["questions"] if q.get("relevant")]
    hits = 0
    for q in rows:
        wanted = {s.split("#")[0] for s in q["relevant"]}
        top_docs = {s.split("#")[0] for s in dedupe(q["ranked_sections"])[:k]}
        hits += bool(wanted & top_docs)
    return round(hits / len(rows), 4)


# ------------------------------------------------------------------ 4. label audit candidates

def key_terms(expected_answer: str, doc_text: str) -> set[str]:
    """Answer terms that also occur in the incident: words of 4+ characters, identifiers and
    numbers of 2+ digits. Incident IDs (pm-008, 008) are dropped."""
    doc_tokens = set(tokenize(doc_text))
    terms = set()
    for t in tokenize(expected_answer):
        if t.startswith("pm-") or t not in doc_tokens:
            continue
        if t.isdigit():
            if len(t) >= 2 and not (len(t) == 3 and t.startswith("0")):
                terms.add(t)
        elif len(t) >= 4:
            terms.add(t)
    return terms


def coverage(terms: set[str], text: str) -> float:
    return len(terms & set(tokenize(text))) / len(terms) if terms else 0.0


def audit_candidates(questions: Sequence[Question], sections: dict[str, str]) -> list[dict]:
    candidates = []
    for q in questions:
        if not q.answerable:
            continue
        for doc_id in dedupe(s.split("#")[0] for s in q.relevant_sections):
            doc_sections = {sid: text for sid, text in sections.items() if sid.startswith(doc_id + "#")}
            terms = key_terms(q.expected_answer, " ".join(doc_sections.values()))
            labelled = [s for s in q.relevant_sections if s.startswith(doc_id + "#")]
            floor = min(coverage(terms, sections[s]) for s in labelled)
            for sid, text in doc_sections.items():
                if sid in q.relevant_sections:
                    continue
                cov = coverage(terms, text)
                if cov >= floor and cov > 0:
                    candidates.append({
                        "question": q.id, "section": sid, "coverage": round(cov, 3),
                        "least_covered_label": round(floor, 3), "labelled": labelled,
                        "terms_total": len(terms),
                    })
    return sorted(candidates, key=lambda c: (c["question"], -c["coverage"]))


# ------------------------------------------------------------------ report

def load_results(set_name: str) -> dict[str, dict]:
    out = {}
    for m in ALL_METHODS:
        path = RESULTS / "retrieval" / f"{set_name}_{m}.json"
        if path.exists():
            out[m] = json.loads(path.read_text())
    if "dense" not in out:
        raise SystemExit("results/retrieval/golden_dense.json is missing; run `make compare` first.")
    return out


def run(set_name: str = "golden") -> dict:
    settings = Settings.from_env()
    results = load_results(set_name)
    k = results["dense"]["k"]
    docs = load_corpus(settings.data_dir, PROJECT_ROOT)
    questions = load_questions(PROJECT_ROOT / "eval" / f"{set_name}_set.yaml")

    thresholds = {}
    for m in THRESHOLD_METHODS:
        if m in results:
            rows = results[m]["questions"]
            pos = [q["top1_score"] for q in rows if q.get("relevant") and q["top1_score"] is not None]
            neg = [q["top1_score"] for q in rows if not q.get("relevant") and q["top1_score"] is not None]
            thresholds[m] = threshold_sweep(pos, neg)

    return {
        "set": set_name,
        "k": k,
        "threshold": thresholds,
        "truncation": {m: truncation(r, k) for m, r in results.items()},
        "incident_hit": {m: {f"hit@{kk}": incident_hit_at_k(r, kk) for kk in (1, k)} for m, r in results.items()},
        "section_hit": {m: {f"hit@{k}": r["overall"][f"hit@{k}"]} for m, r in results.items()},
        "label_audit_candidates": audit_candidates(questions, section_index(docs)),
    }


def report_markdown(d: dict) -> str:
    k = d["k"]
    out = [f"# Retrieval diagnostics ({d['set']} set, K={k})", "",
           "Generated by `python -m pmrag.diagnose` from the committed files in `results/retrieval/`. "
           "No model is loaded; every number can be recomputed from the repository.", ""]

    out += ["## 1. Can a score threshold separate answerable from unanswerable questions?", "",
            "Score of the top-ranked chunk per question. AUC 0.5 means the score carries no information.", "",
            "| Method | AUC | Highest negative score | Answerable at or below it | Best balanced accuracy (threshold) | Rejecting all negatives keeps |",
            "|---|---|---|---|---|---|"]
    for m, t in d["threshold"].items():
        b, r = t["best"], t["reject_all_negatives"]
        keep = f"{r['answerable_kept']:.0%} of answerable (t={r['threshold']})" if r else "n/a"
        out.append(f"| {m} | {t['auc']:.3f} | {t['highest_negative']} | "
                   f"{t['answerable_below_highest_negative']}/{t['answerable_n']} | "
                   f"{b['balanced_accuracy']:.3f} (t={b['threshold']}) | {keep} |")

    out += ["", "## 2. Are misses caused by top-K truncation?", "",
            "Mean section-level recall as K grows:", "",
            "| Method | " + " | ".join(f"K={kk}" for kk in K_CURVE) + " |",
            "|---|" + "---|" * len(K_CURVE)]
    for m, t in d["truncation"].items():
        out.append(f"| {m} | " + " | ".join(f"{t['recall_at_k'][kk]:.3f}" for kk in K_CURVE) + " |")
    out += ["", f"Questions with recall@{k} < 1, by where the first relevant section was ranked "
            f"(partial: one relevant section in the top {k} but not all; truncated: rank {k + 1}-10; "
            "deep: rank above 10; not retrieved: not among the candidates):", "",
            "| Method | partial | truncated | deep | not retrieved |", "|---|---|---|---|---|"]
    for m, t in d["truncation"].items():
        c = t["miss_counts"]
        out.append(f"| {m} | {c['partial']} | {c['truncated']} | {c['deep']} | {c['not-retrieved']} |")

    out += ["", "## 3. Right incident, wrong section? (secondary metric)", "",
            f"Section-level hit@{k} requires a labelled section; incident-level hit@K only requires a "
            "section from the right incident.", "",
            f"| Method | Section hit@{k} | Incident hit@1 | Incident hit@{k} |", "|---|---|---|---|"]
    for m in d["incident_hit"]:
        out.append(f"| {m} | {d['section_hit'][m][f'hit@{k}']:.3f} | {d['incident_hit'][m]['hit@1']:.3f} | "
                   f"{d['incident_hit'][m][f'hit@{k}']:.3f} |")

    out += ["", "## 4. Label audit candidates", "",
            "Unlabelled sections whose coverage of the expected answer's key terms is at least that of "
            "the least-covered labelled section of the same incident. This is a review list, not a "
            "verdict: a label changes only if a reviewer finds the section alone contains every key "
            "fact of the expected answer (see eval/README.md).", "",
            "| Question | Candidate section | Coverage | Least-covered label | Labelled |", "|---|---|---|---|---|"]
    for c in d["label_audit_candidates"]:
        out.append(f"| {c['question']} | {c['section']} | {c['coverage']:.2f} | {c['least_covered_label']:.2f} | "
                   f"{', '.join(c['labelled'])} |")
    return "\n".join(out) + "\n"


def review_sheet(candidates: Sequence[dict], questions: Sequence[Question], sections: dict[str, str]) -> str:
    """Side-by-side sheet for a human reviewer to decide each candidate independently."""
    by_id = {q.id: q for q in questions}
    out = ["# Label audit review sheet", "",
           "For each candidate, answer one question: **does this section, on its own, state every key "
           "fact of the expected answer?** Write `yes` or `no` in the Verdict line, without looking at "
           "anyone else's verdicts. Only `yes` verdicts confirmed by both reviewers lead to a label "
           "change, recorded in eval/CHANGELOG.md.", ""]
    for qid in dedupe(c["question"] for c in candidates):
        q = by_id[qid]
        out += [f"## {qid} ({q.use_case})", "", f"**Question:** {q.question}", "",
                f"**Expected answer:** {q.expected_answer}", ""]
        for sid in q.relevant_sections:
            out += [f"**Labelled `{sid}`:** {sections[sid]}", ""]
        for c in (c for c in candidates if c["question"] == qid):
            out += [f"### Candidate `{c['section']}` (coverage {c['coverage']:.2f})", "",
                    sections[c["section"]], "", "Verdict: ", ""]
    return "\n".join(out) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    d = run("golden")
    json_out = RESULTS / "diagnostics" / "golden.json"
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(d, indent=2) + "\n")
    md_out = REPORTS / "diagnose_golden.md"
    md_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.write_text(report_markdown(d))
    settings = Settings.from_env()
    sections = section_index(load_corpus(settings.data_dir, PROJECT_ROOT))
    questions = load_questions(PROJECT_ROOT / "eval" / "golden_set.yaml")
    sheet = REPORTS / "label_audit_review.md"
    sheet.write_text(review_sheet(d["label_audit_candidates"], questions, sections))
    print(report_markdown(d))
    for path in (md_out, sheet, json_out):
        print(f"written to {os.path.relpath(path, PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
