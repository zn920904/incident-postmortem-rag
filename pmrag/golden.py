"""Load and validate the evaluation sets.

Three files under eval/ are written and committed before any retrieval code exists:

* golden_set.yaml       questions used to measure and compare retrieval methods
* holdout_set.yaml      questions evaluated once at the end, never used for tuning
* judge_calibration.yaml claims labelled by hand as supported or not by a section,
                         used to measure how far the LLM judge can be trusted

Labels refer to section IDs (``PM-014#root-cause``), so they stay valid when chunking
changes. Validation checks every label against the corpus.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from pmrag.corpus import PostMortem

USE_CASES = (
    "debug-symptom",   # on-call: describe a symptom, find similar incidents
    "debug-error",     # on-call: paste an error message
    "pattern",         # post-mortem review: same failure pattern across incidents
    "open-actions",    # post-mortem review: follow-ups not done yet
    "change-risk",     # before a risky change: has this caused incidents?
    "history",         # onboarding: incidents of a component
    "negative",        # the corpus has no answer; the system must say so
)
CLAIM_KINDS = ("verbatim", "paraphrase", "wrong-number", "contradiction", "not-mentioned")
QUESTION_ID = re.compile(r"^[GH]-\d{2}$")
CLAIM_ID = re.compile(r"^C-\d{2}$")
NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


class EvalSetError(ValueError):
    """Raised when an evaluation set is malformed or inconsistent with the corpus."""


@dataclass(frozen=True)
class Question:
    id: str
    use_case: str
    question: str
    expected_answer: str
    relevant_sections: tuple[str, ...]

    @property
    def answerable(self) -> bool:
        return bool(self.relevant_sections)


@dataclass(frozen=True)
class Claim:
    id: str
    section: str
    claim: str
    supported: bool
    kind: str


def _read_yaml(path: Path, key: str) -> list[dict]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    items = data.get(key)
    if not isinstance(items, list) or not items:
        raise EvalSetError(f"{path.name}: expected a non-empty '{key}' list")
    return items


def load_questions(path: Path) -> list[Question]:
    questions, errors = [], []
    for raw in _read_yaml(path, "questions"):
        qid = str(raw.get("id", "?"))
        missing = [f for f in ("id", "use_case", "question", "expected_answer", "relevant_sections") if f not in raw]
        if missing:
            errors.append(f"{qid}: missing fields {missing}")
            continue
        q = Question(
            id=qid,
            use_case=raw["use_case"],
            question=" ".join(str(raw["question"]).split()),
            expected_answer=" ".join(str(raw["expected_answer"]).split()),
            relevant_sections=tuple(raw["relevant_sections"] or ()),
        )
        if not QUESTION_ID.match(q.id):
            errors.append(f"{q.id}: id must look like G-01 or H-01")
        if q.use_case not in USE_CASES:
            errors.append(f"{q.id}: unknown use_case {q.use_case!r}")
        if (q.use_case == "negative") == q.answerable:
            errors.append(f"{q.id}: negative questions must have no relevant_sections and others at least one")
        if len(set(q.relevant_sections)) != len(q.relevant_sections):
            errors.append(f"{q.id}: duplicate relevant_sections")
        questions.append(q)
    ids = [q.id for q in questions]
    if len(set(ids)) != len(ids):
        errors.append(f"{path.name}: duplicate question ids")
    if errors:
        raise EvalSetError(f"{path.name}: " + "; ".join(errors))
    return questions


def load_claims(path: Path) -> list[Claim]:
    claims, errors = [], []
    for raw in _read_yaml(path, "claims"):
        c = Claim(
            id=str(raw.get("id", "?")),
            section=str(raw.get("section", "")),
            claim=" ".join(str(raw.get("claim", "")).split()),
            supported=raw.get("supported"),
            kind=str(raw.get("kind", "")),
        )
        if not CLAIM_ID.match(c.id):
            errors.append(f"{c.id}: id must look like C-01")
        if not isinstance(c.supported, bool):
            errors.append(f"{c.id}: supported must be true or false")
        if c.kind not in CLAIM_KINDS:
            errors.append(f"{c.id}: unknown kind {c.kind!r}")
        if c.supported != (c.kind in ("verbatim", "paraphrase")):
            errors.append(f"{c.id}: kind {c.kind} is inconsistent with supported={c.supported}")
        claims.append(c)
    if len({c.id for c in claims}) != len(claims):
        errors.append("duplicate claim ids")
    if errors:
        raise EvalSetError(f"{path.name}: " + "; ".join(errors))
    return claims


def section_index(docs: list[PostMortem]) -> dict[str, str]:
    """Map every section ID to its text."""
    return {s.section_id: s.text for d in docs for s in d.sections.values()}


def check_against_corpus(questions: list[Question], docs: list[PostMortem]) -> None:
    """Every label must exist, and every number in an expected answer must appear in
    the labelled sections. The second rule catches labels that miss a section the
    answer actually depends on."""
    sections = section_index(docs)
    errors = []
    for q in questions:
        unknown = [s for s in q.relevant_sections if s not in sections]
        if unknown:
            errors.append(f"{q.id}: unknown sections {unknown}")
            continue
        if not q.answerable:
            continue
        evidence = " ".join(sections[s] for s in q.relevant_sections)
        evidence_numbers = {n.replace(",", "") for n in NUMBER.findall(evidence)}
        doc_ids = {s.split("#")[0] for s in q.relevant_sections}
        for n in NUMBER.findall(q.expected_answer):
            plain = n.replace(",", "")
            if plain in evidence_numbers:
                continue
            if any(plain == d.split("-")[1] or plain == d.split("-")[1].lstrip("0") for d in doc_ids):
                continue  # part of an incident ID such as PM-008
            errors.append(f"{q.id}: number {n} in expected_answer not found in {list(q.relevant_sections)}")
    if errors:
        raise EvalSetError("\n".join(errors))


def check_claims_against_corpus(claims: list[Claim], docs: list[PostMortem]) -> None:
    sections = section_index(docs)
    unknown = [f"{c.id}: {c.section}" for c in claims if c.section not in sections]
    if unknown:
        raise EvalSetError("unknown sections: " + ", ".join(unknown))
