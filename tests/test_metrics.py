"""Metric tests with values worked out by hand (shown in comments)."""

import math

import pytest

from pmrag.metrics import (
    dcg_at_k,
    dedupe,
    evaluate_rankings,
    first_relevant_rank,
    hit_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)

RETRIEVED = ["A", "B", "C", "D", "E"]
RELEVANT = {"A", "C", "F"}


def test_dedupe_keeps_first_occurrence_order():
    assert dedupe(["s1", "s2", "s1", "s3", "s2"]) == ["s1", "s2", "s3"]


def test_hit_at_k():
    assert hit_at_k(RETRIEVED, RELEVANT, 1) == 1.0   # A is relevant
    assert hit_at_k(["B", "C"], RELEVANT, 1) == 0.0  # B is not
    assert hit_at_k(["B", "C"], RELEVANT, 2) == 1.0


def test_recall_at_k():
    # top 5 contains A and C out of {A, C, F}: 2/3
    assert recall_at_k(RETRIEVED, RELEVANT, 5) == pytest.approx(2 / 3)
    # top 1 contains A only: 1/3
    assert recall_at_k(RETRIEVED, RELEVANT, 1) == pytest.approx(1 / 3)


def test_recall_requires_relevant_items():
    with pytest.raises(ValueError):
        recall_at_k(RETRIEVED, set(), 5)


def test_precision_at_k_divides_by_k():
    # 2 relevant in top 5: 2/5
    assert precision_at_k(RETRIEVED, RELEVANT, 5) == pytest.approx(0.4)
    # fewer retrieved than K still divides by K: 1 relevant of K=4 -> 0.25
    assert precision_at_k(["A"], RELEVANT, 4) == pytest.approx(0.25)


def test_reciprocal_rank_and_first_rank():
    assert reciprocal_rank(RETRIEVED, RELEVANT) == 1.0
    assert reciprocal_rank(["X", "Y", "C"], RELEVANT) == pytest.approx(1 / 3)
    assert reciprocal_rank(["X", "Y"], RELEVANT) == 0.0
    assert first_relevant_rank(["X", "Y", "C"], RELEVANT) == 3
    assert first_relevant_rank(["X"], RELEVANT) is None


def test_dcg_matches_hand_calculation():
    # relevant at ranks 1 and 3: 1/log2(2) + 1/log2(4) = 1 + 0.5 = 1.5
    assert dcg_at_k(RETRIEVED, RELEVANT, 5) == pytest.approx(1.5)


def test_ndcg_matches_hand_calculation():
    # ideal for 3 relevant within K=5: 1 + 1/log2(3) + 1/log2(4) = 1 + 0.63093 + 0.5 = 2.13093
    ideal = 1 + 1 / math.log2(3) + 0.5
    assert ndcg_at_k(RETRIEVED, RELEVANT, 5) == pytest.approx(1.5 / ideal)


def test_ndcg_perfect_and_second_place():
    assert ndcg_at_k(["A", "X"], {"A"}, 5) == 1.0
    # single relevant item at rank 2: (1/log2(3)) / 1 = 0.63093
    assert ndcg_at_k(["X", "A"], {"A"}, 5) == pytest.approx(1 / math.log2(3))


def test_ndcg_ideal_is_capped_at_k():
    # 3 relevant but K=2: ideal = 1 + 1/log2(3); retrieved A, C both relevant -> perfect
    assert ndcg_at_k(["A", "C", "X"], RELEVANT, 2) == pytest.approx(1.0)


@pytest.mark.parametrize("fn", [hit_at_k, recall_at_k, precision_at_k, dcg_at_k, ndcg_at_k])
def test_k_must_be_positive(fn):
    with pytest.raises(ValueError):
        fn(RETRIEVED, RELEVANT, 0)


def test_evaluate_rankings_dedupes_and_skips_negatives():
    rankings = [
        # duplicates of s1 collapse: deduped = [s1, s2, s3]; relevant {s1, s3}
        (["s1", "s1", "s2", "s3"], {"s1", "s3"}),
        # first relevant at rank 2
        (["x", "y", "z"], {"y"}),
        # negative question: skipped
        (["a", "b"], set()),
    ]
    scores = evaluate_rankings(rankings, k=2)
    assert scores.n == 2
    # q1: recall@2 = 1/2 (s1 yes, s3 at rank 3); q2: recall@2 = 1 -> mean 0.75
    assert scores.recall == pytest.approx(0.75)
    # q1 hit@2 = 1, q2 hit@2 = 1
    assert scores.hit == 1.0
    # q1 RR = 1, q2 RR = 1/2 -> MRR 0.75
    assert scores.mrr == pytest.approx(0.75)
    # only q1 has a relevant item at rank 1
    assert scores.top1_hits == 1
    # q1 precision@2 = 1/2, q2 = 1/2
    assert scores.precision == pytest.approx(0.5)
    d = scores.as_dict()
    assert d["recall@2"] == pytest.approx(0.75) and d["n"] == 2


def test_evaluate_rankings_without_answerable_questions_fails():
    with pytest.raises(ValueError):
        evaluate_rankings([(["a"], set())], k=4)
