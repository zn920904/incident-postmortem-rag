"""Retrieval-augmented answering over post-mortem sections.

1. Retrieve candidate chunks and collapse them to a ranking of sections.
2. Give the top K sections, in full, to the LLM as numbered context blocks labelled
   with their section ID.
3. The LLM must answer only from the context, cite section IDs in square brackets,
   and reply with a fixed sentence when the context does not contain the answer.

If retrieval returns nothing, the pipeline refuses without calling the LLM. Answers
carry everything needed to evaluate them later: the context, citations, whether the
answer was a refusal, and latencies.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from pmrag.corpus import PostMortem
from pmrag.llm import LLM, sha256
from pmrag.retrieval import CANDIDATES, Retriever, rank_sections

REFUSAL = "I could not find this in the post-mortems."

SYSTEM_PROMPT = f"""You help on-call engineers by answering questions from past incident post-mortems.

Rules:
- Use ONLY the context blocks below. Do not use outside knowledge.
- After every sentence that uses the context, cite the block it came from in square brackets, for example [PM-008#root-cause].
- Name the incident ID (for example PM-008) when you describe an incident.
- Be concise: at most 6 sentences. Keep exact names, error messages, settings and numbers as written.
- If the context does not contain the answer, reply with exactly: {REFUSAL}"""

USER_TEMPLATE = """Context:
{context}

Question: {question}

Answer:"""

PROMPT_VERSION = sha256(SYSTEM_PROMPT + "\n" + USER_TEMPLATE)[:12]
CITATION = re.compile(r"PM-\d{3}#[a-z][a-z-]*")
BRACKETS = re.compile(r"\[([^\]]+)\]")


@dataclass(frozen=True)
class ContextBlock:
    section_id: str
    title: str
    heading: str
    text: str

    def render(self) -> str:
        return f"[{self.section_id}] {self.title} | {self.heading}\n{self.text}"


@dataclass
class Answer:
    question: str
    text: str
    refused: bool
    context: list[ContextBlock]
    citations: list[str]
    ranked_sections: list[str]
    retrieval_ms: float
    generation_ms: float
    top_score: float | None = None
    invalid_citations: list[str] = field(default_factory=list)

    @property
    def context_ids(self) -> list[str]:
        return [b.section_id for b in self.context]


def parse_citations(text: str) -> list[str]:
    """Section IDs cited inside square brackets, in order of first appearance."""
    found: list[str] = []
    for group in BRACKETS.findall(text):
        for sid in CITATION.findall(group):
            if sid not in found:
                found.append(sid)
    return found


NOT_FOUND = re.compile(
    r"could not find|can ?not find|no (?:mention|indication|information|record|post-?mortem|incident)s?\b"
    r"|(?:is|are) not mentioned|does not (?:mention|contain|describe)|do not (?:mention|contain|describe)"
)
SHORT_ANSWER_WORDS = 40


def is_refusal(text: str) -> bool:
    """The fixed refusal sentence anywhere, or a short answer whose first sentence says the
    post-mortems do not contain the answer ("There is no mention of ... in the context").

    The model sometimes paraphrases the refusal sentence; counting only the exact sentence
    scored correct refusals as answers. Longer answers that mention missing details in
    passing are not refusals."""
    normalized = " ".join(text.lower().split())
    if "could not find this in the post-mortems" in normalized:
        return True
    first_sentence = re.split(r"(?<=[.!?])\s", normalized, maxsplit=1)[0]
    return len(normalized.split()) <= SHORT_ANSWER_WORDS and bool(NOT_FOUND.search(first_sentence))


class RAGPipeline:
    def __init__(self, retriever: Retriever, llm: LLM, docs: list[PostMortem], k: int = 4) -> None:
        self.retriever = retriever
        self.llm = llm
        self.k = k
        self.sections = {s.section_id: (d, s) for d in docs for s in d.sections.values()}

    def context_for(self, section_ids: list[str]) -> list[ContextBlock]:
        blocks = []
        for sid in section_ids:
            doc, section = self.sections[sid]
            blocks.append(ContextBlock(sid, f"{doc.id}: {doc.title}", section.heading, section.text))
        return blocks

    def answer(self, question: str) -> Answer:
        start = time.perf_counter()
        hits = self.retriever.search(question, n=CANDIDATES)
        ranked = rank_sections(hits)
        retrieval_ms = (time.perf_counter() - start) * 1000
        context = self.context_for(ranked[: self.k])
        top_score = hits[0].score if hits else None

        if not context:
            return Answer(question, REFUSAL, True, [], [], ranked, retrieval_ms, 0.0, top_score)

        user = USER_TEMPLATE.format(context="\n\n".join(b.render() for b in context), question=question)
        start = time.perf_counter()
        text = self.llm.complete(SYSTEM_PROMPT, user)
        generation_ms = (time.perf_counter() - start) * 1000

        citations = parse_citations(text)
        allowed = {b.section_id for b in context}
        return Answer(
            question=question,
            text=text,
            refused=is_refusal(text),
            context=context,
            citations=citations,
            ranked_sections=ranked,
            retrieval_ms=retrieval_ms,
            generation_ms=generation_ms,
            top_score=top_score,
            invalid_citations=[c for c in citations if c not in allowed],
        )
