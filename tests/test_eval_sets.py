"""Validate the frozen evaluation sets against the corpus and against their fingerprints."""

import hashlib
import json
from collections import Counter

import pytest

from pmrag.config import PROJECT_ROOT, Settings
from pmrag.corpus import load_corpus
from pmrag.golden import (
    USE_CASES,
    check_against_corpus,
    check_claims_against_corpus,
    load_claims,
    load_questions,
)

EVAL = PROJECT_ROOT / "eval"


@pytest.fixture(scope="module")
def docs():
    return load_corpus(Settings.from_env({}).data_dir, PROJECT_ROOT)


@pytest.fixture(scope="module")
def golden():
    return load_questions(EVAL / "golden_set.yaml")


@pytest.fixture(scope="module")
def holdout():
    return load_questions(EVAL / "holdout_set.yaml")


@pytest.fixture(scope="module")
def claims():
    return load_claims(EVAL / "judge_calibration.yaml")


def test_golden_set_composition(golden):
    assert len(golden) == 30
    assert sum(q.answerable for q in golden) == 24
    assert {q.use_case for q in golden} == set(USE_CASES)
    assert all(q.id.startswith("G-") for q in golden)


def test_holdout_set_composition(holdout):
    assert len(holdout) == 12
    assert sum(q.answerable for q in holdout) == 10
    assert all(q.id.startswith("H-") for q in holdout)


def test_labels_exist_and_numbers_are_covered(docs, golden, holdout):
    check_against_corpus(golden, docs)
    check_against_corpus(holdout, docs)


def test_holdout_does_not_repeat_golden_questions(golden, holdout):
    assert not {q.question.lower() for q in golden} & {q.question.lower() for q in holdout}


def test_most_answerable_questions_point_at_root_cause_or_fix(golden):
    # The main use case is debugging, so most labels should be root-cause or resolution.
    slugs = Counter(s.split("#")[1] for q in golden for s in q.relevant_sections)
    assert slugs["root-cause"] + slugs["resolution"] > sum(slugs.values()) / 2


def test_claims_are_balanced_and_valid(docs, claims):
    check_claims_against_corpus(claims, docs)
    assert len(claims) == 40
    supported = sum(c.supported for c in claims)
    assert 15 <= supported <= 25
    assert {c.kind for c in claims} == {"verbatim", "paraphrase", "wrong-number", "contradiction", "not-mentioned"}


def test_eval_sets_match_frozen_fingerprints():
    """Any change to a frozen set must update eval/frozen.json in the same commit and
    be recorded in eval/CHANGELOG.md, so label changes are always deliberate and visible."""
    frozen = json.loads((EVAL / "frozen.json").read_text())
    for name, expected in frozen.items():
        actual = hashlib.sha256((EVAL / name).read_bytes()).hexdigest()
        assert actual == expected, f"{name} changed; update eval/frozen.json and eval/CHANGELOG.md"


def test_filter_set_follows_its_rule(docs):
    """paged-service: the first service listed for the question's relevant incident;
    every filtered question exists in the golden set with its labels unchanged."""
    from pmrag.filter_eval import load_filter_set
    from pmrag.golden import load_questions

    golden = {q.id: q for q in load_questions(EVAL / "golden_set.yaml")}
    by_id = {d.id: d for d in docs}
    known = {s for d in docs for s in d.services}
    entries = load_filter_set()
    assert [e["id"] for e in entries if e["group"] == "paged-service"] == [f"G-{i:02d}" for i in range(1, 15)]
    for e in entries:
        q = golden[e["id"]]
        assert q.answerable and set(e["filters"].services) <= known
        if e["group"] == "paged-service":
            incident = by_id[q.relevant_sections[0].split("#")[0]]
            assert e["filters"].services == (incident.services[0],), e["id"]
