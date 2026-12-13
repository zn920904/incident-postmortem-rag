"""Human audit of the LLM judge on real answers.

The calibration set (eval/judge_calibration.yaml) checks the judge on clean, hand-written
claims. This audit checks it where it is actually used: claims extracted from generated
answers, verified against the context the generator saw.

    python -m pmrag.judge_audit sheet   # sample claims, write the blind review sheet
    python -m pmrag.judge_audit score   # compare the filled sheet with the judge

`sheet` copies the source results to results/judge_audit/source_generation.json, so later
evaluation runs cannot change what was audited, and samples 20 claims the judge marked
supported and 20 it marked unsupported (fixed seed). The sheet shows the context and the
claim, never the judge's verdict. `score` reports agreement per stratum and an estimate
for the whole run, weighting each stratum by its share of all claims.
"""

from __future__ import annotations

import json
import os
import random
import re
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path

from pmrag.config import PROJECT_ROOT, Settings
from pmrag.corpus import load_corpus

SOURCE = PROJECT_ROOT / "results" / "generation" / "golden_dense.json"
AUDIT_DIR = PROJECT_ROOT / "results" / "judge_audit"
SHEET = PROJECT_ROOT / "reports" / "judge_audit_sheet.md"
SEED = 20261213
PER_STRATUM = 20
# The verdict is the first word after "Human:"; a reason may follow, with or without a space ("Yes(...)").
HUMAN_LINE = re.compile(r"^Human:\s*(?:(yes|no|y|n|supported|unsupported)\b)?", re.IGNORECASE)
ITEM_LINE = re.compile(r"^\*\*(J-\d{2})\*\*")


def collect_claims(result: dict) -> list[dict]:
    items = []
    for q in result["questions"]:
        for i, c in enumerate(q.get("claims", [])):
            items.append({"question": q["id"], "claim_index": i, "claim": c["claim"],
                          "judge_supported": bool(c["supported"]), "context_sections": q["context_sections"]})
    return items


def sample(items: Sequence[dict], per_stratum: int = PER_STRATUM, seed: int = SEED) -> list[dict]:
    rng = random.Random(seed)
    chosen = []
    for flag in (True, False):
        stratum = [it for it in items if it["judge_supported"] is flag]
        chosen += rng.sample(stratum, min(per_stratum, len(stratum)))
    chosen.sort(key=lambda it: (it["question"], it["claim_index"]))
    for n, it in enumerate(chosen, start=1):
        it["item"] = f"J-{n:02d}"
    return chosen


def render_sheet(chosen: Sequence[dict], questions: dict[str, str], section_text: dict[str, tuple[str, str]]) -> str:
    out = ["# Judge audit sheet", "",
           "For each claim, decide one thing: **does the CONTEXT shown for that question support the claim?** "
           "Use only the context. Supported means the context states it, in the same or different words. "
           "Not supported means the context contradicts it, gives a different number or name, or does not "
           "say it. Write `yes` or `no` after `Human:`. The judge's verdicts are deliberately not shown.", ""]
    by_question: dict[str, list[dict]] = {}
    for it in chosen:
        by_question.setdefault(it["question"], []).append(it)
    for qid, its in by_question.items():
        out += [f"## {qid}", "", f"**Question:** {questions[qid]}", "", "**CONTEXT**", ""]
        for sid in its[0]["context_sections"]:
            title, text = section_text[sid]
            out += [f"> **[{sid}] {title}**", ">"] + [f"> {line}" if line else ">" for line in text.splitlines()] + [""]
        for it in its:
            out += [f"**{it['item']}** {it['claim']}", "", "Human: ", ""]
    return "\n".join(out) + "\n"


def build_sheet() -> int:
    if not SOURCE.exists():
        raise SystemExit(f"{SOURCE.relative_to(PROJECT_ROOT)} not found; run the generation evaluation first.")
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    frozen = AUDIT_DIR / "source_generation.json"
    if frozen.exists():
        raise SystemExit("results/judge_audit/source_generation.json already exists; the audit sample is fixed.")
    shutil.copyfile(SOURCE, frozen)
    result = json.loads(frozen.read_text())
    chosen = sample(collect_claims(result))
    (AUDIT_DIR / "sample.json").write_text(json.dumps(
        [{k: it[k] for k in ("item", "question", "claim_index", "claim")} for it in chosen], indent=2) + "\n")

    from pmrag.golden import load_questions

    docs = load_corpus(Settings.from_env().data_dir, PROJECT_ROOT)
    section_text = {s.section_id: (f"{d.id}: {d.title} | {s.heading}", s.text) for d in docs for s in d.sections.values()}
    questions = {q.id: q.question for q in load_questions(PROJECT_ROOT / "eval" / "golden_set.yaml")}
    SHEET.parent.mkdir(parents=True, exist_ok=True)
    SHEET.write_text(render_sheet(chosen, questions, section_text))
    print(f"sampled {len(chosen)} claims from {os.path.relpath(frozen, PROJECT_ROOT)}")
    print(f"written to {os.path.relpath(SHEET, PROJECT_ROOT)} and results/judge_audit/sample.json")
    return 0


def parse_sheet(text: str) -> dict[str, bool | None]:
    """Map item id -> True (yes), False (no) or None (blank / unreadable)."""
    answers: dict[str, bool | None] = {}
    current = None
    for line in text.splitlines():
        m = ITEM_LINE.match(line)
        if m:
            current = m.group(1)
            continue
        h = HUMAN_LINE.match(line)
        if h and current:
            word = (h.group(1) or "").lower()
            answers[current] = True if word in ("yes", "y", "supported") else False if word in ("no", "n", "unsupported") else None
            current = None
    return answers


def score(chosen: Sequence[dict], human: dict[str, bool | None], population: dict[bool, int]) -> dict:
    rows = [(it, human.get(it["item"])) for it in chosen]
    missing = [it["item"] for it, h in rows if h is None]
    rows = [(it, h) for it, h in rows if h is not None]
    strata = {}
    for flag, name in ((True, "judge_supported"), (False, "judge_unsupported")):
        sub = [(it, h) for it, h in rows if it["judge_supported"] is flag]
        agree = sum(h == flag for _, h in sub)
        strata[name] = {"n": len(sub), "human_agrees": agree, "agreement": round(agree / len(sub), 4) if sub else None}
    total = sum(population.values())
    weighted = sum(
        population[flag] / total * (strata[name]["agreement"] or 0.0)
        for flag, name in ((True, "judge_supported"), (False, "judge_unsupported"))
    )
    disagreements = [{"item": it["item"], "question": it["question"], "claim": it["claim"],
                      "judge": it["judge_supported"], "human": h} for it, h in rows if h != it["judge_supported"]]
    return {
        "items_scored": len(rows),
        "items_missing": missing,
        "sample_agreement": round(sum(h == it["judge_supported"] for it, h in rows) / len(rows), 4) if rows else None,
        "strata": strata,
        "population_claims": {"judge_supported": population[True], "judge_unsupported": population[False]},
        "estimated_agreement_all_claims": round(weighted, 4),
        "judge_false_rejections": sum(1 for d in disagreements if d["human"] and not d["judge"]),
        "judge_false_acceptances": sum(1 for d in disagreements if not d["human"] and d["judge"]),
        "disagreements": disagreements,
    }


def score_sheet() -> int:
    frozen = json.loads((AUDIT_DIR / "source_generation.json").read_text())
    items = collect_claims(frozen)
    population = {True: sum(it["judge_supported"] for it in items), False: sum(not it["judge_supported"] for it in items)}
    by_key = {(it["question"], it["claim_index"]): it for it in items}
    chosen = []
    for s in json.loads((AUDIT_DIR / "sample.json").read_text()):
        it = dict(by_key[(s["question"], s["claim_index"])])
        it["item"] = s["item"]
        chosen.append(it)
    result = score(chosen, parse_sheet(SHEET.read_text()), population)
    (AUDIT_DIR / "score.json").write_text(json.dumps(result, indent=2) + "\n")
    st = result["strata"]
    print(f"scored {result['items_scored']} items, missing {len(result['items_missing'])}")
    print(f"  judge said supported:   human agrees {st['judge_supported']['human_agrees']}/{st['judge_supported']['n']}")
    print(f"  judge said unsupported: human agrees {st['judge_unsupported']['human_agrees']}/{st['judge_unsupported']['n']}")
    print(f"  sample agreement {result['sample_agreement']}  estimated agreement over all "
          f"{sum(population.values())} claims {result['estimated_agreement_all_claims']}")
    print(f"  judge false rejections {result['judge_false_rejections']}  false acceptances {result['judge_false_acceptances']}")
    for d in result["disagreements"]:
        print(f"    {d['item']} {d['question']} judge={d['judge']} human={d['human']}: {d['claim']}")
    print("written to results/judge_audit/score.json")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv == ["sheet"]:
        return build_sheet()
    if argv == ["score"]:
        return score_sheet()
    print("usage: python -m pmrag.judge_audit sheet|score")
    return 2


if __name__ == "__main__":
    sys.exit(main())
