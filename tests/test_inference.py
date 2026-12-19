import itertools
import math

import numpy as np
import pytest

from aer.evaluation.inference import (
    _WEBB_WEIGHTS,
    MIN_BLOCKS,
    _ci_given_weights,
    _cr1_se,
    blinded_design_effect,
    block_balanced_accuracy,
    block_mcc,
    block_means,
    block_permutation_test,
    block_sign_flip_test,
    cluster_design_effect,
    design_effect,
    mcc,
    pesaran_timmermann,
    pt_scores,
    pt_scores_by_date,
    pt_scores_within,
    sign_flip_test_on_estimates,
    wild_cluster_bootstrap_ci,
)


def _table(tp: int, fp: int, fn: int, tn: int) -> tuple[np.ndarray, np.ndarray]:
    pred = np.array([1] * tp + [1] * fp + [0] * fn + [0] * tn)
    actual = np.array([1] * tp + [0] * fp + [1] * fn + [0] * tn)
    return pred, actual


def _layout(k: int, tickers: int, offsets: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    slots = list(itertools.product(range(tickers), range(offsets)))
    block = np.repeat(np.arange(k), len(slots))
    ticker = np.tile([s[0] for s in slots], k)
    offset = np.tile([s[1] for s in slots], k)
    return block, ticker, offset


def _centred_hits(p: np.ndarray, a: np.ndarray) -> float:
    return float(np.sum(p == a)) - p.size / 2


def test_exact_enumeration_matches_hand_count() -> None:
    rng = np.random.default_rng(1)
    block, ticker, offset = _layout(3, 2, 2)
    pred = rng.integers(0, 2, block.size)
    actual = rng.integers(0, 2, block.size)
    observed = _centred_hits(pred, actual)
    count = 0
    for perm in itertools.islice(itertools.permutations(range(3)), 1, None):
        total = 0.0
        for row in range(block.size):
            partner = perm[block[row]] * 4 + (row % 4)
            total += float(pred[row] == actual[partner]) - 0.5
        count += abs(total) >= abs(observed)
    expected = (1 + count) / 6
    for seed in (2, 3):
        t_obs, p_value = block_permutation_test(
            _centred_hits, pred, actual, block, ticker, offset, 1000, np.random.default_rng(seed)
        )
        assert t_obs == observed
        assert p_value == pytest.approx(expected, abs=1e-12)


def test_p_value_is_positive_and_at_most_one() -> None:
    rng = np.random.default_rng(4)
    block, ticker, offset = _layout(10, 2, 2)
    actual = rng.integers(0, 2, block.size)
    t_obs, p_value = block_permutation_test(mcc, actual, actual, block, ticker, offset, 199, rng)
    assert t_obs == 1.0
    assert 1 / 200 <= p_value <= 1.0


def test_rows_of_one_block_move_together_and_keep_their_slot() -> None:
    k, size = 9, 6
    block, ticker, offset = _layout(k, 3, 2)
    ids = np.arange(block.size)
    seen: list[tuple[np.ndarray, np.ndarray]] = []

    def spy(p: np.ndarray, a: np.ndarray) -> float:
        seen.append((p.copy(), a.copy()))
        return 0.0

    block_permutation_test(spy, ids, ids, block, ticker, offset, 25, np.random.default_rng(5))
    assert len(seen) == 26
    for p, a in seen[1:]:
        assert np.array_equal(p % size, a % size)
        for b in range(k):
            partner_blocks = np.unique(a[p // size == b] // size)
            assert partner_blocks.size == 1


def test_unmatched_rows_drop() -> None:
    block = np.array([0, 0, 1])
    ticker = np.array([0, 1, 0])
    offset = np.array([0, 0, 0])
    sizes: list[int] = []

    def spy(p: np.ndarray, a: np.ndarray) -> float:
        sizes.append(p.size)
        return 0.0

    block_permutation_test(spy, np.ones(3), np.ones(3), block, ticker, offset, 5, np.random.default_rng(0))
    assert sizes == [3, 2]


def test_duplicate_rows_rejected() -> None:
    with pytest.raises(ValueError):
        block_permutation_test(mcc, [1, 0], [1, 0], [0, 0], [0, 0], [0, 0], 5, np.random.default_rng(0))


def test_mcc_and_pt_on_fixed_table() -> None:
    pred, actual = _table(30, 10, 20, 40)
    assert mcc(pred, actual) == pytest.approx(1000 / math.sqrt(6_000_000), rel=1e-12)
    var_hit = 0.5 * 0.5 / 100
    var_expected = 0.04 * 0.25 / 100 + 4 * 0.5 * 0.4 * 0.5 * 0.6 / 100**2
    assert pesaran_timmermann(pred, actual) == pytest.approx(0.2 / math.sqrt(var_hit - var_expected), rel=1e-12)


def test_statistics_return_zero_when_undefined() -> None:
    assert mcc([1, 1, 1], [1, 0, 1]) == 0.0
    assert pesaran_timmermann([1, 1, 1], [1, 1, 1]) == 0.0


@pytest.mark.parametrize("m", [3, 5])
def test_design_effect_equals_m_for_identical_calls_within_date(m: int) -> None:
    dates = 40
    flags = np.tile([1, 1, 0, 1, 0], 8)[:dates]
    assert design_effect(np.repeat(flags, m), np.repeat(np.arange(dates), m)) == pytest.approx(m, rel=1e-12)


def test_design_effect_near_one_for_independent_rows() -> None:
    rng = np.random.default_rng(6)
    n = 20_000
    assert abs(design_effect(rng.random(n) < 0.55, np.repeat(np.arange(n // 10), 10)) - 1) < 0.15


@pytest.mark.parametrize("value", [0, 1])
def test_design_effect_rejects_degenerate_hit_rate(value: int) -> None:
    with pytest.raises(ValueError):
        design_effect(np.full(10, value), np.arange(10))


@pytest.mark.parametrize(("clusters", "scheme"), [(11, "webb"), (12, "rademacher"), (6, "webb")])
def test_bootstrap_weight_scheme_switches_at_12(clusters: int, scheme: str) -> None:
    rng = np.random.default_rng(7)
    d = rng.normal(size=clusters * 5)
    result = wild_cluster_bootstrap_ci(d, np.repeat(np.arange(clusters), 5), 99, rng)
    assert result.weights == scheme


def test_bootstrap_is_seeded_and_contains_estimate() -> None:
    d = np.random.default_rng(8).normal(0.1, 1.0, 200)
    cluster = np.tile(np.arange(20), 10)
    first = wild_cluster_bootstrap_ci(d, cluster, 199, np.random.default_rng(9))
    second = wild_cluster_bootstrap_ci(d, cluster, 199, np.random.default_rng(9))
    assert first == second
    assert first.lower <= first.estimate <= first.upper
    assert first.estimate == pytest.approx(d.mean())


def test_bootstrap_needs_two_clusters() -> None:
    with pytest.raises(ValueError):
        wild_cluster_bootstrap_ci(np.arange(6.0), np.zeros(6), 9, np.random.default_rng(0))


def _studentised(estimates: list[float]) -> float:
    return math.sqrt(len(estimates)) * float(np.mean(estimates)) / float(np.std(estimates, ddof=1))


def test_sign_flip_exact_enumeration_matches_hand_count() -> None:
    score = np.array([0.4, 0.6, 0.2, 0.3, -0.1, -0.1, 0.5, 0.1, 0.3, 0.1, 0.2, 0.0])
    block = np.repeat(np.arange(6), 2)
    estimates = [0.5, 0.25, -0.1, 0.3, 0.2, 0.1]
    observed = _studentised(estimates)
    count = sum(
        abs(_studentised([s * e for s, e in zip(signs, estimates, strict=True)])) >= abs(observed) - 1e-12
        for signs in itertools.product((1, -1), repeat=6)
    )
    assert count == 6
    for seed in (1, 2):
        t_obs, p_value = block_sign_flip_test(score, block, 0.0, 999, np.random.default_rng(seed))
        assert t_obs == pytest.approx(observed, rel=1e-12)
        assert p_value == pytest.approx(count / 64, abs=1e-12)


def test_sign_flip_subtracts_the_null() -> None:
    score = np.array([0.9, 1.1, 0.7, 0.8, 0.4, 0.4, 0.6, 0.9, 0.5, 0.8, 0.7, 0.2])
    block = np.repeat(np.arange(6), 2)
    shifted = block_sign_flip_test(score, block, 0.5, 9, np.random.default_rng(0))
    plain = block_sign_flip_test(score - 0.5, block, 0.0, 9, np.random.default_rng(0))
    assert shifted == plain


@pytest.mark.parametrize("blocks", [6, 20])
def test_sign_flip_p_value_is_positive_and_at_most_one(blocks: int) -> None:
    rng = np.random.default_rng(3)
    score = rng.random(blocks * 3)
    _, p_value = block_sign_flip_test(score, np.repeat(np.arange(blocks), 3), 0.5, 199, rng)
    assert 1 / 200 <= p_value <= 1.0


def test_sign_flip_rows_of_one_block_share_a_sign() -> None:
    rng = np.random.default_rng(4)
    estimates = rng.normal(0.1, 1.0, 14)
    single = block_sign_flip_test(estimates, np.arange(14), 0.0, 999, np.random.default_rng(5))
    block = np.repeat(np.arange(14), 3)
    tripled = block_sign_flip_test(np.repeat(estimates, 3), block, 0.0, 999, np.random.default_rng(5))
    assert single[0] == pytest.approx(tripled[0], rel=1e-12)
    assert single[1] == tripled[1]


def test_sign_flip_sampled_matches_exact_when_forced() -> None:
    rng = np.random.default_rng(6)
    score = rng.normal(0.3, 1.0, 16)
    block = np.repeat(np.arange(8), 2)
    exact = block_sign_flip_test(score, block, 0.0, 10, rng)
    sampled = block_sign_flip_test(score, block, 0.0, 20_000, rng, exact_max_blocks=0)
    assert exact[0] == sampled[0]
    assert abs(exact[1] - sampled[1]) < 0.02


_SYMMETRIC_WEIGHTS = [
    [1, 1, 1, 1, 1, 1],
    [-1, 1, -1, 1, -1, 1],
    [1, -1, 1, -1, 1, -1],
    [1, 1, -1, -1, 1, -1],
    [-1, -1, 1, 1, -1, 1],
    [1, -1, -1, 1, 1, 1],
    [-1, 1, 1, -1, -1, -1],
    [1, 1, 1, -1, -1, 1],
    [-1, -1, -1, 1, 1, -1],
]
_ASYMMETRIC_WEIGHTS = [
    [1, 1, 1, 1, 1, 1],
    [-1, 1, -1, 1, -1, 1],
    [1, -1, 1, -1, 1, -1],
    [1, 1, -1, -1, 1, -1],
    [1, -1, -1, 1, 1, 1],
    [1, 1, 1, -1, -1, 1],
    [-1, -1, -1, 1, 1, -1],
    [1, 1, -1, 1, 1, 1],
]


@pytest.mark.parametrize(
    ("weights", "lower", "upper"),
    [
        (_SYMMETRIC_WEIGHTS, -0.11877551334550757, 0.49377551334550757),
        (_ASYMMETRIC_WEIGHTS, -0.08476432068235923, 0.4946433068412993),
    ],
)
def test_bootstrap_endpoints_match_hand_computation_with_fixed_weights(
    weights: list[list[int]], lower: float, upper: float
) -> None:
    x = np.array([0.5, -0.5, 1.0, 0.0, 0.5, -1.0, 0.25, 0.75])
    cluster = np.array([0, 0, 1, 1, 2, 3, 4, 5])
    ci = _ci_given_weights(x, cluster, np.array(weights, dtype=float), "fixed")
    # estimate 0.1875 and CR1 se 0.210328983380798; endpoints from a scalar-loop oracle with linear quantiles
    assert ci.estimate == pytest.approx(0.1875, abs=1e-12)
    assert ci.lower == pytest.approx(lower, abs=1e-9)
    assert ci.upper == pytest.approx(upper, abs=1e-9)
    assert (ci.weights, ci.degenerate) == ("fixed", 0)


def test_cr1_standard_error_has_the_small_cluster_factor() -> None:
    assert float(_cr1_se(np.array([1.0, -1.0, 2.0, 0.0, 0.0, -2.0]), 8)) == pytest.approx(math.sqrt(12) / 8, abs=1e-12)


def test_bootstrap_counts_draws_with_zero_standard_error() -> None:
    ci = wild_cluster_bootstrap_ci(np.full(12, 0.5), np.repeat(np.arange(6), 2), 25, np.random.default_rng(0))
    assert ci.degenerate == 25
    assert ci.lower == ci.upper == pytest.approx(0.5)


def test_webb_weights_have_unit_second_moment() -> None:
    assert float(np.mean(_WEBB_WEIGHTS**2)) == pytest.approx(1.0, abs=1e-12)


def test_bootstrap_rejects_degenerate_inputs() -> None:
    rng = np.random.default_rng(0)
    d, six = np.arange(12.0), np.repeat(np.arange(6), 2)
    with pytest.raises(ValueError):
        wild_cluster_bootstrap_ci(d, six, 0, rng)
    with pytest.raises(ValueError):
        wild_cluster_bootstrap_ci(d[:10], np.repeat(np.arange(MIN_BLOCKS - 1), 2), 9, rng)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_non_finite_values_raise_in_all_three_functions(bad: float) -> None:
    rng = np.random.default_rng(0)
    score = np.linspace(0.1, 0.9, 12)
    block = np.repeat(np.arange(6), 2)
    score[3] = bad
    with pytest.raises(ValueError):
        block_sign_flip_test(score, block, 0.5, 9, rng)
    with pytest.raises(ValueError):
        wild_cluster_bootstrap_ci(score, block, 9, rng)
    with pytest.raises(ValueError):
        design_effect(score, block)
    with pytest.raises(ValueError):
        sign_flip_test_on_estimates(np.array([0.1, 0.2, 0.3, 0.4, 0.5, bad]), 0.0, 9, rng)


@pytest.mark.parametrize("k", [1, 5])
def test_fewer_than_six_blocks_is_not_testable(k: int) -> None:
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="not testable: fewer than 6 blocks"):
        block_sign_flip_test(np.arange(2.0 * k), np.repeat(np.arange(k), 2), 0.0, 9, rng)
    with pytest.raises(ValueError, match="not testable: fewer than 6 blocks"):
        sign_flip_test_on_estimates(np.ones(k), 0.0, 9, rng)


def test_zero_spread_is_tested_not_raised() -> None:
    rng = np.random.default_rng(0)
    assert block_sign_flip_test(np.zeros(12), np.repeat(np.arange(6), 2), 0.0, 9, rng) == (0.0, 1.0)
    for k in (6, 8):
        t, p = block_sign_flip_test(np.full(2 * k, 0.5), np.repeat(np.arange(k), 2), 0.0, 9, rng)
        assert t == math.inf
        assert p == 2 / 2**k


def test_sign_flip_with_unequal_block_sizes_tests_the_mean_of_block_means() -> None:
    means = [0.9, 0.3, 0.3, -0.1, 0.2, 0.1]
    sizes = [1, 2, 3, 4, 5, 6]
    score = np.concatenate([m + np.linspace(-0.1, 0.1, s) if s > 1 else [m] for m, s in zip(means, sizes, strict=True)])
    block = np.repeat(np.arange(6), sizes)
    by_rows = block_sign_flip_test(score, block, 0.0, 9, np.random.default_rng(0))
    by_means = sign_flip_test_on_estimates(np.array(means), 0.0, 9, np.random.default_rng(0))
    assert by_rows[0] == pytest.approx(by_means[0], rel=1e-12)
    assert by_rows[1] == by_means[1]
    assert by_rows[0] != pytest.approx(_studentised([float(v) for v in score]), rel=1e-3)


def test_sampled_branch_counts_ties_and_adds_one() -> None:
    zeros = sign_flip_test_on_estimates(np.zeros(13), 0.0, 9, np.random.default_rng(1))
    assert zeros == (0.0, 1.0)
    equal = sign_flip_test_on_estimates(np.full(13, 0.5), 0.0, 9, np.random.default_rng(1))
    assert equal == (math.inf, 1 / 10)


def test_thirteen_blocks_use_the_sampled_branch() -> None:
    rng = np.random.default_rng(2)
    estimates = rng.normal(0.2, 1.0, 13)
    with pytest.raises(ValueError, match="n_flip"):
        sign_flip_test_on_estimates(estimates, 0.0, 0, rng)
    assert 0.0 < sign_flip_test_on_estimates(estimates[:12], 0.0, 0, rng)[1] <= 1.0
    with pytest.raises(ValueError, match="n_flip"):
        block_sign_flip_test(np.repeat(estimates, 2), np.repeat(np.arange(13), 2), 0.0, 0, rng)


def test_block_mcc_scores_one_class_blocks_zero_and_counts_them() -> None:
    block = np.array([0] * 8 + [1] * 4 + [2] * 4)
    pred = np.array([1, 1, 1, 0, 1, 0, 0, 0] + [1, 1, 1, 1] + [1, 0, 0, 0])
    actual = np.array([1, 1, 1, 0, 0, 0, 1, 0] + [1, 0, 1, 0] + [0, 0, 0, 0])
    scores, degenerate = block_mcc(pred, actual, block)
    assert scores == pytest.approx([0.5, 0.0, 0.0])
    assert degenerate == 2
    third, none = block_mcc([1, 0, 0, 0, 1, 1, 1, 0], [0, 1, 1, 1, 1, 0, 0, 0], [0] * 8)
    assert (third[0], none) == (pytest.approx(-0.5), 0)
    with pytest.raises(ValueError):
        block_mcc([1, 0], [1], [0, 0])


def test_block_balanced_accuracy_drops_one_class_blocks_and_counts_them() -> None:
    pred = np.array([1, 0, 0, 0] + [1, 1] + [0, 1] + [0, 1])
    actual = np.array([1, 1, 0, 0] + [1, 1] + [0, 0] + [1, 0])
    block = np.array([0] * 4 + [1] * 2 + [2] * 2 + [3] * 2)
    scores, dropped = block_balanced_accuracy(pred, actual, block)
    assert scores == pytest.approx([0.75, 0.0])
    assert dropped == 2
    with pytest.raises(ValueError):
        block_balanced_accuracy([1, 0], [1], [0, 0])


def test_pt_scores_on_a_hand_computed_table() -> None:
    pred = np.array([1, 1, 0, 0, 1, 0])
    actual = np.array([1, 0, 0, 1, 1, 0])
    scores = pt_scores(pred, actual)
    assert scores == pytest.approx([0.5, -0.5, 0.5, -0.5, 0.5, 0.5], abs=1e-15)
    assert scores.mean() == pytest.approx(2 * (2 / 6 - 0.25), abs=1e-15)
    skewed = pt_scores([1, 1, 1, 0], [1, 0, 1, 1])
    assert skewed == pytest.approx([0.125, -0.375, 0.125, -0.375], abs=1e-15)


def test_pt_scores_mean_is_twice_the_covariance_and_an_all_up_caller_scores_zero() -> None:
    rng = np.random.default_rng(3)
    pred, actual = rng.random(200) < 0.6, rng.random(200) < 0.4
    assert pt_scores(pred, actual).mean() == pytest.approx(2 * np.cov(pred, actual, ddof=0)[0, 1], abs=1e-12)
    assert np.array_equal(pt_scores(np.ones(200), actual), np.zeros(200))
    with pytest.raises(ValueError):
        pt_scores([1, 0], [1])
    with pytest.raises(ValueError):
        pt_scores([], [])


def test_block_means_are_in_sorted_block_order() -> None:
    assert block_means([1.0, 3.0, 5.0, 7.0, 9.0], [7, 2, 7, 2, 2]) == pytest.approx([19 / 3, 3.0])
    with pytest.raises(ValueError):
        block_means([1.0], [0, 0])
    with pytest.raises(ValueError, match="non-finite"):
        block_means([1.0, float("nan")], [0, 1])


def test_cluster_design_effect_matches_the_binary_formula_and_needs_spread() -> None:
    flags = np.array([1, 0, 1, 1, 0, 0, 1, 0], dtype=float)
    date_id = np.repeat(np.arange(4), 2)
    assert cluster_design_effect(flags, date_id) == pytest.approx(design_effect(flags, date_id), rel=1e-12)
    values = np.array([0.5, -0.5, 0.5, -0.5, 0.5, 0.5])
    assert cluster_design_effect(values, [0, 0, 1, 1, 2, 2]) == pytest.approx(0.5, abs=1e-12)
    with pytest.raises(ValueError):
        cluster_design_effect(np.zeros(6), np.arange(6))
    with pytest.raises(ValueError):
        cluster_design_effect([], [])


def test_pt_scores_within_uses_block_margins_and_scores_constant_blocks_zero() -> None:
    pred = [1, 1, 0, 0, 1, 1, 1, 0, 1]
    actual = [1, 0, 0, 0, 1, 0, 1, 1, 0]
    block = [0, 0, 0, 0, 1, 1, 1, 2, 2]
    scores = pt_scores_within(pred, actual, block)
    # Block 0: p = 0.5, a = 0.25; block 1: every call up; block 2: p = 0.5, a = 0.5.
    assert scores == pytest.approx([0.75, -0.25, 0.25, 0.25, 0.0, 0.0, 0.0, -0.5, -0.5], abs=1e-12)
    assert not np.allclose(scores, pt_scores(pred, actual))
    assert pt_scores_within(pred, actual, np.zeros(9)) == pytest.approx(pt_scores(pred, actual), abs=1e-12)
    with pytest.raises(ValueError, match="same length"):
        pt_scores_within(pred, actual, block[:-1])


def test_blinded_design_effect_reads_a_block_level_trend_and_needs_twenty_blocks() -> None:
    block = np.repeat(np.arange(20), 10)
    actual = (np.arange(200) % 10) < np.where(np.arange(20) % 2 == 0, 8, 2)[block]
    assert cluster_design_effect(actual.astype(float), block) == pytest.approx(20 * 3.0**2 / (200 * 0.25), abs=1e-12)
    assert blinded_design_effect(actual, block) == pytest.approx(3.6, abs=1e-12)
    with pytest.raises(ValueError, match="fewer than 20 blocks"):
        blinded_design_effect(actual[:190], block[:190])
    with pytest.raises(ValueError, match="same length"):
        blinded_design_effect(actual, block[:-1])


def test_blinded_design_effect_is_two_for_independent_outcomes_over_twenty_blocks() -> None:
    block = np.repeat(np.arange(20), 10)
    actual = (np.arange(200) % 10) < 5
    assert blinded_design_effect(actual, block) == 2.0


def test_blinded_design_effect_raises_below_twenty_blocks() -> None:
    block = np.repeat(np.arange(19), 10)
    actual = (np.arange(190) % 10) < 5
    with pytest.raises(ValueError, match="fewer than 20 blocks"):
        blinded_design_effect(actual, block)


def test_pt_scores_by_date_centres_within_each_date_and_scores_degenerate_dates_zero() -> None:
    pred = [1, 1, 0, 0, 1, 0, 1, 1, 1, 1, 0]
    actual = [1, 0, 0, 0, 1, 1, 0, 0, 1, 0, 1]
    date = [0, 0, 0, 0, 1, 1, 1, 2, 3, 3, 4]
    scores = pt_scores_by_date(pred, actual, date)
    # Date 0: p = 0.5, a = 0.25. Date 1: p = a = 2/3. Date 2 has one row. Date 3 has a constant call. Date 4 has one row.
    expected = [0.75, -0.25, 0.25, 0.25, 2 / 9, -4 / 9, -4 / 9, 0.0, 0.0, 0.0, 0.0]
    assert scores == pytest.approx(expected, abs=1e-12)
    assert pt_scores_by_date(pred, actual, np.zeros(11)) == pytest.approx(pt_scores(pred, actual), abs=1e-12)
    with pytest.raises(ValueError, match="same length"):
        pt_scores_by_date(pred, actual, date[:-1])


def test_pt_scores_by_date_sum_within_a_date_is_twice_n_times_the_date_covariance() -> None:
    rng = np.random.default_rng(7)
    pred, actual, date = rng.random(60) < 0.6, rng.random(60) < 0.5, np.repeat(np.arange(6), 10)
    scores = pt_scores_by_date(pred, actual, date)
    for d in range(6):
        u, y = pred[date == d].astype(float), actual[date == d].astype(float)
        assert scores[date == d].sum() == pytest.approx(2 * u.size * np.cov(u, y, bias=True)[0, 1], abs=1e-12)


def test_the_later_study_rule_does_not_call_the_blinded_design_effect(monkeypatch: pytest.MonkeyPatch) -> None:
    import aer.evaluation.inference as inference
    import aer.evaluation.scoring as scoring

    def refuse(*args: object) -> float:
        raise AssertionError("contract v17 does not use the blinded design effect")

    monkeypatch.setattr(inference, "blinded_design_effect", refuse)
    monkeypatch.setattr(scoring, "blinded_design_effect", refuse, raising=False)
    assert scoring.later_study_ready(2349, 20, scoring.LATER_STUDY_DESIGN_EFFECT, 12)
