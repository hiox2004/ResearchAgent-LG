"""Hand-checked tests for the retrieval metrics.

Each expected value below is worked out on paper in the comment above it, so a
failure means the formula is wrong, not that the test was copied from the code.
"""

import math

import pytest

from research_agent.evals.metrics import (
    bootstrap_ci,
    mean,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
)


def test_single_hit_at_rank_3():
    # One target, found at rank 3 (flags index 2), inside k=5.
    flags = [0, 0, 1, 0, 0]
    # Recall: 1 hit out of 1 target.
    assert recall_at_k(flags, n_relevant=1, k=5) == pytest.approx(1.0)
    # RR: first hit at rank 3, so 1/3.
    assert reciprocal_rank(flags, k=5) == pytest.approx(1 / 3)
    # nDCG: DCG = 1/log2(3+1) = 1/log2(4) = 0.5.
    # IDCG = one hit at rank 1 = 1/log2(2) = 1. So nDCG = 0.5 / 1 = 0.5.
    assert ndcg_at_k(flags, n_relevant=1, k=5) == pytest.approx(0.5)


def test_hit_outside_k_is_not_counted():
    # The only hit is at rank 6, one past the cut-off k=5.
    flags = [0, 0, 0, 0, 0, 1]
    assert recall_at_k(flags, n_relevant=1, k=5) == 0.0
    assert reciprocal_rank(flags, k=5) == 0.0
    assert ndcg_at_k(flags, n_relevant=1, k=5) == 0.0
    # Without a cut-off the same hit is found at rank 6: RR = 1/6.
    assert reciprocal_rank(flags) == pytest.approx(1 / 6)


def test_two_targets_both_found():
    # Targets at ranks 1 and 3, with k=3 and n_relevant=2.
    flags = [1, 0, 1]
    assert recall_at_k(flags, n_relevant=2, k=3) == pytest.approx(1.0)
    # DCG = 1/log2(2) + 1/log2(4) = 1 + 0.5 = 1.5.
    # IDCG = two ideal hits at ranks 1 and 2 = 1 + 1/log2(3).
    expected = (1 + 1 / 2) / (1 + 1 / math.log2(3))
    assert ndcg_at_k(flags, n_relevant=2, k=3) == pytest.approx(expected)


def test_all_zero_flags_score_zero():
    flags = [0, 0, 0, 0]
    assert recall_at_k(flags, n_relevant=2, k=4) == 0.0
    assert reciprocal_rank(flags) == 0.0
    assert ndcg_at_k(flags, n_relevant=2, k=4) == 0.0


def test_no_relevant_targets_scores_zero():
    # A question with zero targets must not divide by zero in any metric.
    flags = [0, 0, 0]
    assert recall_at_k(flags, n_relevant=0, k=3) == 0.0
    assert ndcg_at_k(flags, n_relevant=0, k=3) == 0.0


def test_perfect_ranking_has_ndcg_one():
    # Every rank is a hit and there are exactly that many targets, so the list
    # matches the ideal list and nDCG must be exactly 1.0.
    flags = [1, 1, 1]
    assert ndcg_at_k(flags, n_relevant=3, k=3) == pytest.approx(1.0)
    assert recall_at_k(flags, n_relevant=3, k=3) == pytest.approx(1.0)


def test_mean_of_empty_is_zero():
    assert mean([]) == 0.0
    assert mean([0.0, 1.0, 0.5]) == pytest.approx(0.5)


def test_bootstrap_is_deterministic_for_a_fixed_seed():
    values = [0.1, 0.4, 0.9, 0.7, 0.3, 0.6]
    first = bootstrap_ci(values, seed=42)
    second = bootstrap_ci(values, seed=42)
    assert first == second


def test_bootstrap_interval_brackets_the_mean():
    values = [0.1, 0.4, 0.9, 0.7, 0.3, 0.6]
    m, low, high = bootstrap_ci(values)
    assert m == pytest.approx(mean(values))
    assert low <= m <= high


def test_bootstrap_of_constant_list_collapses_to_one_point():
    # Every resample of identical values has the same mean, so the interval has no width.
    m, low, high = bootstrap_ci([0.5] * 10)
    assert m == pytest.approx(0.5)
    assert low == pytest.approx(0.5)
    assert high == pytest.approx(0.5)


def test_bootstrap_of_empty_list_is_zeros():
    assert bootstrap_ci([]) == (0.0, 0.0, 0.0)
