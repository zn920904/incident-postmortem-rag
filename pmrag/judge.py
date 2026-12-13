"""LLM-as-judge faithfulness scoring.

Faithfulness asks one question: is every factual claim in the answer supported by
the context the generator was given? Two judge calls per answer:

1. extract: split the answer into short standalone claims (citations ignored);
2. verify: for all claims at once, decide supported / not supported by the context.

faithfulness = supported claims / claims. Refusals have no claims and are scored by
refusal metrics instead. Both calls ask for JSON; a reply that cannot be parsed is
retried once with a reminder, and claims the judge leaves without a verdict count as
not supported and are reported as judge errors, never silently dropped.

The same verify step is run on the hand-labelled calibration set to measure how far
the judge agrees with a human.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field

from pmrag.golden import Claim
from pmrag.llm import LLM, sha256

EXTRACT_SYSTEM = """You split an answer into atomic factual claims for fact-checking.

Rules:
- Each claim is one short, standalone sentence that can be checked on its own.
- Replace pronouns with the names they refer to.
- Use the question only to make short answers explicit. For example, if the question asks
  "Which incidents were caused by X?" and the answer is "PM-015 and PM-027", the claims are
  "PM-015 was caused by X" and "PM-027 was caused by X".
- Never write claims about citations, section IDs or where information comes from; ignore
  markers such as [PM-008#root-cause] completely.
- Never copy times, dates, names or other details from the question into a claim unless the
  answer itself states them.
- Do not add anything that the answer does not say.
- If the answer only says that the information could not be found, return no claims.

Reply with JSON only: {"claims": ["...", "..."]}"""

EXTRACT_USER = "Question:\n{question}\n\nAnswer:\n{answer}"

VERIFY_SYSTEM = """You check claims against a context, strictly.

For each numbered claim decide whether the CONTEXT supports it:
- supported = true only if the context states it, in the same or different words.
- supported = false if the context contradicts it, gives a different number, unit, name or cause, or does not mention it.
- Use only the context. Do not use outside knowledge, even if the claim sounds plausible.

Reply with JSON only:
{"verdicts": [{"id": 1, "supported": true, "reason": "short reason"}, ...]}
Give exactly one verdict for every claim id."""

VERIFY_USER = """CONTEXT:
{context}

CLAIMS:
{claims}"""

RETRY_NOTE = "\n\nYour previous reply was not valid JSON in the required format. Reply with JSON only."
EXTRACT_PROMPT_VERSION = sha256(EXTRACT_SYSTEM + "\n" + EXTRACT_USER)[:12]
VERIFY_PROMPT_VERSION = sha256(VERIFY_SYSTEM + "\n" + VERIFY_USER)[:12]  # the only prompt calibration uses
JUDGE_PROMPT_VERSION = sha256(EXTRACT_PROMPT_VERSION + VERIFY_PROMPT_VERSION)[:12]


@dataclass
class ClaimVerdict:
    claim: str
    supported: bool
    reason: str = ""
    judge_error: bool = False


@dataclass
class Faithfulness:
    claims: list[ClaimVerdict] = field(default_factory=list)

    @property
    def score(self) -> float | None:
        if not self.claims:
            return None
        return sum(c.supported for c in self.claims) / len(self.claims)

    @property
    def judge_errors(self) -> int:
        return sum(c.judge_error for c in self.claims)


def parse_json_object(text: str) -> dict | None:
    """Parse a JSON object, tolerating code fences or text around it."""
    text = text.strip()
    for candidate in (text, *re.findall(r"\{.*\}", text, flags=re.DOTALL)):
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return None


def _ask_json(llm: LLM, system: str, user: str, key: str) -> list | None:
    for attempt in range(2):
        reply = llm.complete(system, user + (RETRY_NOTE if attempt else ""), json_mode=True)
        data = parse_json_object(reply)
        if data is not None and isinstance(data.get(key), list):
            return data[key]
    return None


class Judge:
    def __init__(self, llm: LLM) -> None:
        self.llm = llm

    def extract_claims(self, answer: str, question: str = "") -> list[str] | None:
        """Claims in the answer, or None if the judge never produced valid JSON."""
        user = EXTRACT_USER.format(question=question or "(not given)", answer=answer)
        raw = _ask_json(self.llm, EXTRACT_SYSTEM, user, "claims")
        if raw is None:
            return None
        return [" ".join(str(c).split()) for c in raw if str(c).strip()]

    def verify(self, claims: Sequence[str], context: str) -> list[ClaimVerdict]:
        if not claims:
            return []
        numbered = "\n".join(f"{i}. {c}" for i, c in enumerate(claims, start=1))
        raw = _ask_json(self.llm, VERIFY_SYSTEM, VERIFY_USER.format(context=context, claims=numbered), "verdicts")
        by_id: dict[int, dict] = {}
        for v in raw or []:
            try:
                by_id.setdefault(int(v["id"]), v)
            except (KeyError, TypeError, ValueError):
                continue
        verdicts = []
        for i, claim in enumerate(claims, start=1):
            v = by_id.get(i)
            if v is None or not isinstance(v.get("supported"), bool):
                verdicts.append(ClaimVerdict(claim, False, "no valid verdict from judge", judge_error=True))
            else:
                verdicts.append(ClaimVerdict(claim, v["supported"], str(v.get("reason", ""))))
        return verdicts

    def faithfulness(self, answer: str, context: str, question: str = "") -> Faithfulness:
        claims = self.extract_claims(answer, question)
        if claims is None:
            return Faithfulness([ClaimVerdict(answer, False, "claim extraction failed", judge_error=True)])
        return Faithfulness(self.verify(claims, context))


# ------------------------------------------------------------------ answer correctness

@dataclass
class Correctness:
    """How many key facts of the expected answer the generated answer states."""

    facts: list[ClaimVerdict] = field(default_factory=list)

    @property
    def score(self) -> float | None:
        if not self.facts:
            return None
        return sum(f.supported for f in self.facts) / len(self.facts)

    @property
    def judge_errors(self) -> int:
        return sum(f.judge_error for f in self.facts)


def answer_correctness(judge: "Judge", question: str, expected: str, answer: str, refused: bool) -> Correctness:
    """Split the expected answer into facts with the extract prompt, then check each fact
    against the generated answer with the verify prompt (the answer plays the context).

    Reusing the two judge prompts means the human audit of the verify step also bounds
    the reliability of this metric. A refusal covers none of the facts."""
    facts = judge.extract_claims(expected, question)
    if facts is None:
        return Correctness([ClaimVerdict(expected, False, "fact extraction failed", judge_error=True)])
    if refused:
        return Correctness([ClaimVerdict(f, False, "answer was a refusal") for f in facts])
    return Correctness(judge.verify(facts, f"[generated answer]\n{answer}"))


# ------------------------------------------------------------------ calibration

@dataclass(frozen=True)
class CalibrationReport:
    n: int
    agreement: float
    kappa: float
    unsupported_precision: float  # of claims the judge rejected, share truly unsupported
    unsupported_recall: float     # of truly unsupported claims, share the judge rejected
    confusion: dict
    by_kind: dict
    judge_errors: int
    disagreements: list

    def as_dict(self) -> dict:
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in self.__dict__.items()}


def _safe_div(a: float, b: float) -> float:
    return a / b if b else 0.0


def agreement_report(claims: Sequence[Claim], predicted: Sequence[ClaimVerdict]) -> CalibrationReport:
    """Compare judge verdicts with human labels. Cohen's kappa corrects for chance agreement."""
    if len(claims) != len(predicted) or not claims:
        raise ValueError("need one prediction per labelled claim")
    pairs = [(c.supported, p.supported) for c, p in zip(claims, predicted)]
    n = len(pairs)
    tp = sum(h and j for h, j in pairs)          # both say supported
    tn = sum(not h and not j for h, j in pairs)  # both say unsupported
    fp = sum(not h and j for h, j in pairs)      # judge accepted an unsupported claim
    fn = sum(h and not j for h, j in pairs)      # judge rejected a supported claim
    observed = (tp + tn) / n
    p_human = (tp + fn) / n
    p_judge = (tp + fp) / n
    expected = p_human * p_judge + (1 - p_human) * (1 - p_judge)
    kappa = _safe_div(observed - expected, 1 - expected) if expected < 1 else 1.0

    kinds = Counter(c.kind for c in claims)
    correct = Counter(c.kind for c, p in zip(claims, predicted) if c.supported == p.supported)
    return CalibrationReport(
        n=n,
        agreement=observed,
        kappa=kappa,
        unsupported_precision=_safe_div(tn, tn + fn),
        unsupported_recall=_safe_div(tn, tn + fp),
        confusion={"human_supported_judge_supported": tp, "human_supported_judge_unsupported": fn,
                   "human_unsupported_judge_supported": fp, "human_unsupported_judge_unsupported": tn},
        by_kind={k: {"n": kinds[k], "agreement": round(correct[k] / kinds[k], 4)} for k in sorted(kinds)},
        judge_errors=sum(p.judge_error for p in predicted),
        disagreements=[
            {"id": c.id, "kind": c.kind, "human": c.supported, "judge": p.supported, "reason": p.reason}
            for c, p in zip(claims, predicted) if c.supported != p.supported
        ],
    )


def calibrate(judge: Judge, claims: Sequence[Claim], section_text: dict[str, str]) -> CalibrationReport:
    """Verify every labelled claim against its section, batching claims that share a section."""
    groups: dict[str, list[int]] = {}
    for i, c in enumerate(claims):
        groups.setdefault(c.section, []).append(i)
    predicted: list[ClaimVerdict | None] = [None] * len(claims)
    for section, indexes in groups.items():
        context = f"[{section}]\n{section_text[section]}"
        verdicts = judge.verify([claims[i].claim for i in indexes], context)
        for i, v in zip(indexes, verdicts):
            predicted[i] = v
    return agreement_report(claims, predicted)  # type: ignore[arg-type]
