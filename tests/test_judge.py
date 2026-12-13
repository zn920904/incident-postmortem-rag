import json

import pytest

from pmrag import evaluate
from pmrag.golden import Claim, Question
from pmrag.judge import (
    EXTRACT_SYSTEM,
    VERIFY_SYSTEM,
    ClaimVerdict,
    Faithfulness,
    Judge,
    agreement_report,
    calibrate,
    parse_json_object,
)
from pmrag.pipeline import REFUSAL, RAGPipeline
from tests.test_pipeline import FixedRetriever, ScriptedLLM


class RoutingLLM:
    """Replies to the extract and verify prompts from separate queues."""

    model = "routing"

    def __init__(self, extract: list[str], verify: list[str]):
        self.extract = list(extract)
        self.verify = list(verify)
        self.calls: list[str] = []

    def complete(self, system: str, user: str, json_mode: bool = False) -> str:
        assert json_mode, "judge calls must request JSON"
        if system == EXTRACT_SYSTEM:
            self.calls.append("extract")
            return self.extract.pop(0)
        if system == VERIFY_SYSTEM:
            self.calls.append("verify")
            return self.verify.pop(0)
        raise AssertionError("unexpected prompt")


def verdicts(*flags: bool) -> str:
    return json.dumps({"verdicts": [{"id": i, "supported": f, "reason": "r"} for i, f in enumerate(flags, 1)]})


def test_parse_json_object_tolerates_fences_and_noise():
    assert parse_json_object('{"a": 1}') == {"a": 1}
    assert parse_json_object('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json_object("Sure! {\"a\": 1} hope this helps") == {"a": 1}
    assert parse_json_object("no json here") is None
    assert parse_json_object("[1, 2]") is None


def test_extractor_receives_the_question():
    class Recorder(RoutingLLM):
        def complete(self, system, user, json_mode=False):
            if system == EXTRACT_SYSTEM:
                self.extract_user = user
            return super().complete(system, user, json_mode)

    llm = Recorder([json.dumps({"claims": ["PM-015 was caused by a shared pool"]})], [verdicts(True)])
    Judge(llm).faithfulness("PM-015 and PM-027.", "ctx", question="Which incidents exhausted a shared pool?")
    assert llm.calls == ["extract", "verify"]
    assert "Question:\nWhich incidents exhausted a shared pool?" in llm.extract_user
    assert llm.extract_user.endswith("Answer:\nPM-015 and PM-027.")


def test_extract_prompt_forbids_claims_about_citations():
    assert "Never write claims about citations" in EXTRACT_SYSTEM


def test_faithfulness_counts_supported_claims():
    llm = RoutingLLM([json.dumps({"claims": ["c1", "c2", "c3", "c4"]})], [verdicts(True, True, False, True)])
    result = Judge(llm).faithfulness("answer", "context")
    assert result.score == pytest.approx(0.75)
    assert result.judge_errors == 0
    assert llm.calls == ["extract", "verify"]


def test_invalid_json_is_retried_once():
    llm = RoutingLLM(["not json", json.dumps({"claims": ["c1"]})], [verdicts(True)])
    assert Judge(llm).faithfulness("answer", "ctx").score == 1.0
    assert llm.calls == ["extract", "extract", "verify"]


def test_missing_verdicts_count_as_unsupported_judge_errors():
    reply = json.dumps({"verdicts": [{"id": 1, "supported": True}, {"id": 3, "supported": "yes"}]})
    llm = RoutingLLM([json.dumps({"claims": ["a", "b", "c"]})], [reply])
    result = Judge(llm).faithfulness("answer", "ctx")
    assert [c.supported for c in result.claims] == [True, False, False]
    assert result.judge_errors == 2  # id 2 missing, id 3 not a boolean


def test_failed_extraction_is_a_judge_error_not_a_pass():
    llm = RoutingLLM(["oops", "still oops"], [])
    result = Judge(llm).faithfulness("answer", "ctx")
    assert result.score == 0.0 and result.judge_errors == 1


def test_answer_without_claims_has_no_score():
    assert Faithfulness([]).score is None


def claim(cid: str, supported: bool, kind: str, section: str = "PM-003#root-cause") -> Claim:
    return Claim(cid, section, f"claim {cid}", supported, kind)


def test_agreement_report_by_hand():
    claims = [claim("C-01", True, "verbatim"), claim("C-02", True, "paraphrase"),
              claim("C-03", False, "wrong-number"), claim("C-04", False, "not-mentioned")]
    predicted = [ClaimVerdict("", True), ClaimVerdict("", False), ClaimVerdict("", False), ClaimVerdict("", True)]
    r = agreement_report(claims, predicted)
    # agree on C-01 and C-03 -> 2/4
    assert r.agreement == 0.5
    # p_human = 0.5, p_judge = 0.5 -> expected 0.5 -> kappa (0.5-0.5)/(1-0.5) = 0
    assert r.kappa == pytest.approx(0.0)
    # judge rejected C-02, C-03; truly unsupported among them: C-03 -> precision 1/2
    assert r.unsupported_precision == 0.5
    # truly unsupported C-03, C-04; judge rejected C-03 -> recall 1/2
    assert r.unsupported_recall == 0.5
    assert [d["id"] for d in r.disagreements] == ["C-02", "C-04"]
    assert r.by_kind["verbatim"]["agreement"] == 1.0


def test_perfect_judge_has_kappa_one():
    claims = [claim("C-01", True, "verbatim"), claim("C-02", False, "contradiction")]
    r = agreement_report(claims, [ClaimVerdict("", True), ClaimVerdict("", False)])
    assert r.agreement == 1.0 and r.kappa == pytest.approx(1.0)


def test_calibrate_batches_claims_by_section():
    claims = [claim("C-01", True, "verbatim", "PM-003#root-cause"),
              claim("C-02", False, "wrong-number", "PM-003#root-cause"),
              claim("C-03", True, "verbatim", "PM-005#root-cause")]
    llm = RoutingLLM([], [verdicts(True, False), verdicts(True)])
    report = calibrate(Judge(llm), claims, {"PM-003#root-cause": "text a", "PM-005#root-cause": "text b"})
    assert llm.calls == ["verify", "verify"]  # one call per section, not per claim
    assert report.agreement == 1.0


def test_evaluate_generation_scores_refusals_and_citations(docs):
    questions = [
        Question("G-01", "debug-symptom", "q1", "a", ("PM-008#root-cause",)),
        Question("G-25", "negative", "q2", "a", ()),
    ]

    class TwoAnswerLLM(ScriptedLLM):
        def complete(self, system, user, json_mode=False):
            return REFUSAL if "q2" in user else "Unbounded cache [PM-008#root-cause]."

    pipeline = RAGPipeline(FixedRetriever(["PM-008#root-cause", "PM-008#summary"]), TwoAnswerLLM(""), docs)
    judge = Judge(RoutingLLM(
        # faithfulness claims of the answer, then key facts of the expected answer
        [json.dumps({"claims": ["cache unbounded"]}), json.dumps({"claims": ["fact one", "fact two"]})],
        # faithfulness verdict, then correctness verdicts (one fact covered of two)
        [verdicts(True), verdicts(True, False)],
    ))
    result = evaluate.evaluate_generation(pipeline, judge, questions, progress=False)
    s = result["summary"]
    assert s["faithfulness_mean"] == 1.0
    assert s["correctness_mean"] == 0.5 and s["answers_fully_correct"] == 0
    assert s["negative_correct_refusals"] == 1 and s["negative_total"] == 1
    assert s["answerable_false_refusals"] == 0
    assert s["answers_citing_relevant_section"] == 1
    assert s["invalid_citations"] == 0
    row = result["questions"][0]
    assert row["context_recall"] == 1.0 and row["claims"][0]["supported"] is True


def test_answer_correctness_checks_expected_facts_against_the_answer():
    from pmrag.judge import VERIFY_USER, answer_correctness

    class Recorder(RoutingLLM):
        def complete(self, system, user, json_mode=False):
            if system == VERIFY_SYSTEM:
                self.verify_user = user
            return super().complete(system, user, json_mode)

    llm = Recorder([json.dumps({"claims": ["cause was X", "fix was Y", "owner was Z"]})], [verdicts(True, True, False)])
    corr = answer_correctness(Judge(llm), "q", "expected text", "generated text", refused=False)
    assert corr.score == pytest.approx(2 / 3)
    assert "[generated answer]\ngenerated text" in llm.verify_user  # the answer is the context


def test_refusal_covers_no_expected_facts_without_verify_call():
    from pmrag.judge import answer_correctness

    llm = RoutingLLM([json.dumps({"claims": ["a", "b"]})], [])
    corr = answer_correctness(Judge(llm), "q", "expected", "I could not find this.", refused=True)
    assert corr.score == 0.0 and llm.calls == ["extract"]


def test_extract_prompt_forbids_copying_question_details():
    assert "Never copy times, dates, names or other details from the question" in EXTRACT_SYSTEM
