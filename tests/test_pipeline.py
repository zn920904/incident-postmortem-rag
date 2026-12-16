import json

import pytest

from pmrag.llm import CachedLLM
from pmrag.pipeline import (
    PROMPT_VERSION,
    REFUSAL,
    SYSTEM_PROMPT,
    RAGPipeline,
    is_refusal,
    parse_citations,
)
from pmrag.retrieval import Hit


class ScriptedLLM:
    """Returns a fixed reply and records every prompt it receives."""

    model = "scripted"

    def __init__(self, reply: str):
        self.reply = reply
        self.prompts: list[tuple[str, str]] = []

    def complete(self, system: str, user: str, json_mode: bool = False) -> str:
        self.prompts.append((system, user))
        return self.reply


class FixedRetriever:
    name = "fixed"

    def __init__(self, section_ids: list[str]):
        self.section_ids = section_ids

    def search(self, query: str, n: int = 20, doc_ids=None) -> list[Hit]:
        return [Hit(f"{s}/0", s, s.split("#")[0], "", 0.9 - i / 100) for i, s in enumerate(self.section_ids)]


def test_parse_citations_handles_lists_and_repeats():
    text = "Cause [PM-008#root-cause]. Fix [PM-008#resolution, PM-008#root-cause]. Again [PM-008#root-cause]."
    assert parse_citations(text) == ["PM-008#root-cause", "PM-008#resolution"]


def test_parse_citations_ignores_unbracketed_ids():
    assert parse_citations("See PM-008#root-cause for details.") == []


def test_refusal_detection():
    assert is_refusal(REFUSAL)
    assert is_refusal("I could not find this in the\npost-mortems.")
    assert not is_refusal("PM-008 was caused by an unbounded cache [PM-008#root-cause].")


@pytest.mark.parametrize("text", [
    # paraphrased refusals produced by the generator on negative questions (G-26, G-28)
    "There is no mention of restoring a database backup failing in the provided context.",
    "There is no indication in the post-mortem that a Kubernetes control plane or etcd failure "
    "caused an outage. [PM-009#timeline]",
    "The post-mortems do not describe a GraphQL schema change.",
])
def test_paraphrased_refusals_are_detected(text):
    assert is_refusal(text)


def test_long_answer_mentioning_a_gap_is_not_a_refusal():
    text = ("PM-021 was caused by CPU throttling under the CFS quota [PM-021#root-cause]. The limit was "
            "removed while keeping requests [PM-021#resolution]. The post-mortem does not mention the "
            "exact quota value, but latency returned to normal after the change in every zone.")
    assert not is_refusal(text)


def test_answer_that_only_mentions_a_gap_later_is_not_a_refusal():
    text = "PM-008 was caused by an unbounded cache. There is no mention of a second incident."
    assert not is_refusal(text)


def test_pipeline_builds_context_from_top_k_sections(docs):
    sections = ["PM-008#root-cause", "PM-008#root-cause", "PM-008#resolution", "PM-021#root-cause",
                "PM-003#summary", "PM-017#impact"]
    llm = ScriptedLLM("The cache was unbounded [PM-008#root-cause]. Bad cite [PM-999#summary].")
    answer = RAGPipeline(FixedRetriever(sections), llm, docs, k=4).answer("OOMKilled pods?")

    # duplicates collapse, then the first 4 distinct sections are used
    assert answer.context_ids == ["PM-008#root-cause", "PM-008#resolution", "PM-021#root-cause", "PM-003#summary"]
    system, user = llm.prompts[0]
    assert system == SYSTEM_PROMPT
    assert "[PM-008#root-cause] PM-008: search-service OOMKilled restart loop" in user
    assert "SuggestionCache" in user           # full section text is in the context
    assert user.rstrip().endswith("Question: OOMKilled pods?\n\nAnswer:")
    assert answer.citations == ["PM-008#root-cause", "PM-999#summary"]
    assert answer.invalid_citations == ["PM-999#summary"]
    assert not answer.refused


def test_empty_retrieval_refuses_without_calling_llm(docs):
    llm = ScriptedLLM("should not be used")
    answer = RAGPipeline(FixedRetriever([]), llm, docs).answer("anything")
    assert answer.refused and answer.text == REFUSAL
    assert llm.prompts == []


def test_llm_refusal_is_detected(docs):
    answer = RAGPipeline(FixedRetriever(["PM-001#summary"]), ScriptedLLM(REFUSAL), docs).answer("etcd outage?")
    assert answer.refused
    assert answer.citations == []


def test_prompt_version_is_stable():
    assert len(PROMPT_VERSION) == 12


def test_cached_llm_replays_identical_calls(tmp_path):
    inner = ScriptedLLM("first")
    cached = CachedLLM(inner, cache_dir=tmp_path)
    assert cached.complete("s", "u") == "first"
    inner.reply = "second"
    assert cached.complete("s", "u") == "first"       # served from cache
    assert cached.complete("s", "other") == "second"  # different prompt, new call
    assert (cached.hits, cached.misses) == (1, 2)
    assert len(list(tmp_path.glob("*.json"))) == 2
    stored = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert stored["model"] == "scripted"


def test_cache_key_includes_json_mode(tmp_path):
    inner = ScriptedLLM("x")
    cached = CachedLLM(inner, cache_dir=tmp_path)
    cached.complete("s", "u", json_mode=False)
    cached.complete("s", "u", json_mode=True)
    assert cached.misses == 2


@pytest.mark.llm
def test_real_ollama_answers_with_citation(docs, hashing_store):
    """Manual check against the local Ollama server: pytest -m llm"""
    from pmrag.config import Settings
    from pmrag.llm import generator_llm
    from pmrag.retrieval import DenseRetriever

    llm = generator_llm(Settings.from_env(), cache=False)
    answer = RAGPipeline(DenseRetriever(hashing_store), llm, docs).answer(
        "Why did max_slot_wal_keep_size matter in the orders database disk incident?")
    assert "PM-002" in answer.text


def test_incident_context_includes_whole_top_incidents_in_order(docs):
    from pmrag.corpus import SECTION_ORDER

    ranked = ["PM-008#timeline", "PM-021#root-cause", "PM-008#summary", "PM-003#impact"]
    llm = ScriptedLLM("answer [PM-008#root-cause]")
    pipe = RAGPipeline(FixedRetriever(ranked), llm, docs, context_mode="incidents", incidents=2)
    answer = pipe.answer("q")
    expected = [f"PM-008#{s}" for s in SECTION_ORDER] + [f"PM-021#{s}" for s in SECTION_ORDER]
    assert answer.context_ids == expected
    assert answer.invalid_citations == []


def test_unknown_context_mode_is_rejected(docs):
    with pytest.raises(ValueError):
        RAGPipeline(FixedRetriever([]), ScriptedLLM(""), docs, context_mode="documents")
