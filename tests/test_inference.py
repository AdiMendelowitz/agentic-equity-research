import itertools
import math

import numpy as np
import pytest

from aer.evaluation.inference import (
    block_permutation_test,
    block_sign_flip_test,
    design_effect,
    mcc,
    pesaran_timmermann,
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


@pytest.mark.parametrize(("clusters", "scheme"), [(11, "webb"), (12, "rademacher"), (2, "webb")])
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
    score = np.array([0.4, 0.6, 0.2, 0.3, -0.1, -0.1])
    block = np.array([0, 0, 1, 1, 2, 2])
    estimates = [0.5, 0.25, -0.1]
    observed = _studentised(estimates)
    count = sum(
        abs(_studentised([s * e for s, e in zip(signs, estimates, strict=True)])) >= abs(observed) - 1e-12
        for signs in itertools.product((1, -1), repeat=3)
    )
    assert count == 4
    for seed in (1, 2):
        t_obs, p_value = block_sign_flip_test(score, block, 0.0, 999, np.random.default_rng(seed))
        assert t_obs == pytest.approx(observed, rel=1e-12)
        assert p_value == pytest.approx(count / 8, abs=1e-12)


def test_sign_flip_subtracts_the_null() -> None:
    score = np.array([0.9, 1.1, 0.7, 0.8, 0.4, 0.4])
    block = np.array([0, 0, 1, 1, 2, 2])
    shifted = block_sign_flip_test(score, block, 0.5, 9, np.random.default_rng(0))
    plain = block_sign_flip_test(score - 0.5, block, 0.0, 9, np.random.default_rng(0))
    assert shifted == plain


@pytest.mark.parametrize("blocks", [4, 20])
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


def test_sign_flip_needs_two_blocks_and_some_spread() -> None:
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        block_sign_flip_test([1.0, 2.0], [0, 0], 0.0, 9, rng)
    with pytest.raises(ValueError):
        block_sign_flip_test([1.0, 1.0, 1.0, 1.0], [0, 0, 1, 1], 0.0, 9, rng)
