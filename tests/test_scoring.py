from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aer.evaluation.scoring import (
    HIT_RATE_CAVEAT,
    NOT_TESTABLE,
    RowResult,
    ScoringConfig,
    _holm,
    assign_blocks,
    bound_template,
    build_frame,
    later_study_block_count,
    later_study_ready,
    merge_small_blocks,
    score,
    score_with_sensitivity,
)
from aer.utils.trading_calendar import add_trading_days

ANCHOR = date(2025, 1, 2)
# The pins below were recorded at 10-session blocks; the contract v13 default is 20 (rule C8, power-sim-v3).
TEN = ScoringConfig(block_length_sessions=10, sensitivity_block_lengths=(5, 3))


def _rows(sessions: int, optional: bool = False) -> pd.DataFrame:
    records = []
    for i in range(sessions):
        for j, ticker in enumerate("ABC"):
            actual = ((i * 7 + j * 5) % 11) < 5
            record = [add_trading_days(ANCHOR, i), ticker, actual if (i * 3 + j) % 4 else not actual, actual]
            if optional:
                record += [((i * 5 + j * 3) % 7 - 3) / 100, 0.0, (i * 2 + j) % 3 != 0, True]
            records.append(record)
    columns = ["brief_date", "ticker", "pred_up", "actual_up"]
    if optional:
        columns += ["ticker_return", "spy_return", "bench_momentum_up", "bench_baserate_up"]
    return pd.DataFrame(records, columns=columns)


def _row(p: float | None) -> RowResult:
    return RowResult("tested" if p is not None else NOT_TESTABLE, None, None, p, None, 8, 0)


def _pt_by_block(rows: pd.DataFrame, config: ScoringConfig) -> list[float]:
    u, y = rows["pred_up"].to_numpy(float), rows["actual_up"].to_numpy(float)
    day = rows["brief_date"].to_numpy()
    block = assign_blocks(rows["brief_date"], config)
    score = np.zeros_like(u)
    for d in np.unique(day):
        m = day == d
        score[m] = 2 * (u[m] - u[m].mean()) * (y[m] - y[m].mean())
    return [float(score[block == b].mean()) for b in np.unique(block)]


def _assert_shared_output(result: object) -> None:
    assert (result.block_length, result.n_rows, result.blocks, result.small_blocks) == (10, 240, 8, 0)  # type: ignore[attr-defined]
    pt, hit, d = result.pt, result.hit, result.descriptive  # type: ignore[attr-defined]
    assert (pt.status, pt.k, pt.degenerate, pt.p_value, pt.p_holm) == ("tested", 8, 0, 2 / 256, None)
    assert pt.estimate == pytest.approx(0.22222222222222227, abs=1e-12)
    assert pt.statistic == pytest.approx(14.675987714106858, rel=1e-12)
    assert (hit.k, hit.p_value, hit.p_holm) == (8, 2 / 256, None)
    assert hit.estimate == pytest.approx(0.75, abs=1e-12)
    assert hit.statistic == pytest.approx(39.68626966596874, rel=1e-12)
    assert result.hit_caveat == HIT_RATE_CAVEAT  # type: ignore[attr-defined]
    assert (result.ci_status, result.ci_weights, result.ci_degenerate) == ("tested", "webb", 0)  # type: ignore[attr-defined]
    assert result.ci_lower == pytest.approx(0.1868352345859972, abs=1e-9)  # type: ignore[attr-defined]
    assert result.ci_upper == pytest.approx(0.25883584581139296, abs=1e-9)  # type: ignore[attr-defined]
    assert result.design_effect == pytest.approx(0.4875, abs=1e-12)  # type: ignore[attr-defined]
    assert d.pooled_mcc == pytest.approx(0.4975915141188484, abs=1e-12)
    assert d.pooled_balanced_accuracy == pytest.approx(0.7494222284473703, abs=1e-12)
    assert (d.hit_rate, d.n_pred_up, d.n_actual_up) == (0.75, 113, 109)
    assert d.always_up_hit_rate == pytest.approx(109 / 240, abs=1e-12)
    assert d.always_down_hit_rate == pytest.approx(131 / 240, abs=1e-12)
    assert (d.pred_up_share, d.actual_up_share) == pytest.approx((113 / 240, 109 / 240), abs=1e-12)
    assert d.chance_hit_rate == pytest.approx(0.5026736111111111, abs=1e-12)
    assert d.leave_one_block_out == pytest.approx(
        (
            0.22857142857142862,
            0.22222222222222227,
            0.22222222222222227,
            0.21587301587301594,
            0.22857142857142862,
            0.2190476190476191,
            0.22857142857142862,
            0.21269841269841275,
        ),
        abs=1e-12,
    )
    assert d.fold_wide_pt_mean == pytest.approx(0.24732638888888892, abs=1e-12)
    assert d.within_date_pt_mean == pytest.approx(0.22222222222222227, abs=1e-12)
    assert d.between_date_pt_mean == pytest.approx(d.fold_wide_pt_mean - d.within_date_pt_mean, abs=1e-12)
    assert d.zero_score_date_count == 20


def test_full_score_output_is_pinned_without_optional_columns() -> None:
    result = score(_rows(80), TEN)
    _assert_shared_output(result)
    assert (result.market_hit, result.momentum, result.base_rate) == (None, None, None)


def test_full_score_output_is_pinned_with_optional_columns() -> None:
    result = score(_rows(80, optional=True), TEN)
    _assert_shared_output(result)
    row7, momentum, base_rate = result.market_hit, result.momentum, result.base_rate
    assert row7 is not None and momentum is not None and base_rate is not None
    assert (row7.k, row7.degenerate, row7.p_value, row7.p_holm) == (8, 35, 0.875, None)
    assert row7.estimate == pytest.approx(0.5036538461538462, abs=1e-12)
    assert row7.statistic == pytest.approx(0.12934750922763644, rel=1e-12)
    assert (momentum.p_value, momentum.p_holm) == (4 / 128, 4 / 128)
    assert momentum.estimate == pytest.approx(0.26249999999999996, abs=1e-12)
    assert momentum.statistic == pytest.approx(3.4672854466674026, rel=1e-12)
    assert (base_rate.p_value, base_rate.p_holm) == (2 / 256, 4 / 256)
    assert base_rate.estimate == pytest.approx(0.2958333333333333, abs=1e-12)
    assert base_rate.statistic == pytest.approx(39.1690871900833, rel=1e-12)


def test_row_one_is_the_mean_of_date_centred_block_means() -> None:
    rows, config = _rows(80), TEN
    per_block = _pt_by_block(rows, config)
    result = score(rows, TEN)
    assert result.pt.estimate == pytest.approx(sum(per_block) / len(per_block), abs=1e-12)
    pooled = sum(per_block) / len(per_block)
    assert result.descriptive.leave_one_block_out[0] == pytest.approx((8 * pooled - per_block[0]) / 7, abs=1e-12)


def test_all_up_caller_scores_exactly_zero_on_every_row() -> None:
    rows = _rows(80, optional=True)
    rows["pred_up"] = True
    result = score(rows, TEN)
    assert result.pt.estimate == 0.0
    assert (result.pt.statistic, result.pt.p_value) == (0.0, 1.0)
    assert (result.ci_lower, result.ci_upper) == (0.0, 0.0)
    assert result.descriptive.pooled_mcc == 0.0
    assert result.descriptive.leave_one_block_out == (0.0,) * 8


def test_row_eight_is_zero_when_the_call_equals_the_momentum_benchmark() -> None:
    rows = _rows(80, optional=True)
    rows["bench_momentum_up"] = rows["pred_up"]
    result = score(rows, TEN)
    assert result.momentum is not None and result.base_rate is not None
    assert (result.momentum.estimate, result.momentum.statistic, result.momentum.p_value) == (0.0, 0.0, 1.0)
    assert result.momentum.p_holm == 1.0
    assert result.base_rate.estimate == pytest.approx(0.2958333333333333, abs=1e-12)
    assert result.base_rate.p_holm == pytest.approx(4 / 256, abs=1e-12)


def test_row_seven_excludes_exact_ties_and_counts_them() -> None:
    rows = _rows(80, optional=True)
    rows["spy_return"] = rows["ticker_return"]
    rows.loc[rows.index[:3], "spy_return"] = rows["ticker_return"].iloc[:3] - 0.01
    result = score(rows).market_hit
    assert result is not None
    assert (result.status, result.k, result.degenerate, result.estimate) == (NOT_TESTABLE, 1, 237, None)


def test_row_seven_scores_direction_against_the_sign_of_the_difference() -> None:
    rows = _rows(80, optional=True)
    rows["spy_return"] = 0.0
    rows["ticker_return"] = np.where(rows["pred_up"], 0.01, -0.01)
    result = score(rows, TEN)
    assert result.market_hit is not None
    assert (result.market_hit.estimate, result.market_hit.degenerate) == (1.0, 0)
    rows["ticker_return"] = -rows["ticker_return"]
    flipped = score(rows, TEN).market_hit
    assert flipped is not None and flipped.estimate == 0.0


def test_optional_columns_come_in_pairs_and_null_values_are_refused() -> None:
    rows = _rows(80, optional=True)
    with pytest.raises(ValueError, match="together"):
        score(rows.drop(columns=["spy_return"]))
    with pytest.raises(ValueError, match="together"):
        score(rows.drop(columns=["bench_baserate_up"]))
    nulled = rows.astype({"actual_up": object})
    nulled.loc[nulled.index[0], "actual_up"] = None
    with pytest.raises(ValueError, match="null"):
        score(nulled)
    with pytest.raises(ValueError, match="bench_momentum_up must be bool"):
        score(_rows(80, optional=True).astype({"bench_momentum_up": int}))


def test_block_merge_rule() -> None:
    merged, count = merge_small_blocks(np.repeat([0, 1, 2, 3, 4], [10, 10, 10, 2, 10]))
    assert (list(np.unique(merged)), count) == ([0, 1, 2, 4], 1)
    assert list(merged[30:32]) == [2, 2]
    first, count = merge_small_blocks(np.repeat([0, 1, 2], [2, 10, 10]))
    assert (list(np.unique(first)), count) == ([1, 2], 1)
    assert list(first[:2]) == [1, 1]
    edge, count = merge_small_blocks(np.repeat([0, 1, 2], [3, 10, 10]))
    assert (list(np.unique(edge)), count) == ([0, 1, 2], 0)
    only, count = merge_small_blocks(np.zeros(5, dtype=int))
    assert count == 0 and list(only) == [0] * 5
    run, count = merge_small_blocks(np.repeat([0, 1, 2, 3, 4], [1, 1, 10, 10, 10]))
    assert (list(np.unique(run)), count) == ([2, 3, 4], 2)
    assert list(run[:2]) == [2, 2]


def test_score_merges_a_short_last_block() -> None:
    result = score(_rows(82), TEN)
    assert (result.blocks, result.small_blocks, result.n_rows) == (8, 1, 246)
    assert result.pt.k == 8


def test_sensitivity_lengths_are_suppressed_when_the_primary_row_is_not_testable() -> None:
    rows = _rows(50)
    alone = score(rows, TEN, block_length=5)
    assert alone.pt.status == "tested"
    results = score_with_sensitivity(rows, TEN)
    assert sorted(results) == [3, 5, 10]
    for result in results.values():
        for row in (result.pt, result.hit):
            assert (row.status, row.p_value, row.estimate) == (NOT_TESTABLE, None, None)
        assert (result.ci_status, result.ci_lower, result.ci_upper) == (NOT_TESTABLE, None, None)
    tested = score_with_sensitivity(_rows(80), TEN)
    assert [tested[k].pt.status for k in (10, 5, 3)] == ["tested"] * 3


def _noisy_rows(sessions: int) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    rows = _rows(sessions, optional=True)
    n = len(rows)
    rows["pred_up"] = rng.random(n) < 0.5
    rows["actual_up"] = rng.random(n) < 0.5
    rows["ticker_return"] = rng.normal(size=n)
    rows["bench_momentum_up"] = rng.random(n) < 0.5
    rows["bench_baserate_up"] = rng.random(n) < 0.6
    return rows


def test_streams_are_fixed_per_row_so_a_new_column_moves_no_earlier_result() -> None:
    config = replace(ScoringConfig(), n_flip=99, n_boot=99)
    full = _noisy_rows(80)
    no_market = score(full.drop(columns=["ticker_return", "spy_return"]), config, block_length=5)
    no_bench = score(full.drop(columns=["bench_momentum_up", "bench_baserate_up"]), config, block_length=5)
    both = score(full, config, block_length=5)
    assert both.blocks == 16 and both.market_hit is not None and both.momentum is not None
    assert both.pt.p_value not in (None, 0.01) and both.momentum.p_value not in (None, 0.01)
    assert (no_market.pt, no_market.hit, no_market.momentum, no_market.base_rate) == (
        both.pt,
        both.hit,
        both.momentum,
        both.base_rate,
    )
    assert (no_bench.pt, no_bench.hit, no_bench.market_hit) == (both.pt, both.hit, both.market_hit)
    assert (no_market.ci_lower, no_market.ci_upper) == (both.ci_lower, both.ci_upper)


def test_blocks_count_sessions_from_the_anchor() -> None:
    sessions = [add_trading_days(ANCHOR, i) for i in (0, 9, 10, 19, 20)]
    assert list(assign_blocks(sessions, TEN)) == [0, 0, 1, 1, 2]
    assert list(assign_blocks(pd.to_datetime(sessions), TEN)) == [0, 0, 1, 1, 2]


def test_blocks_skip_weekends_and_holidays() -> None:
    one = replace(ScoringConfig(), block_length_sessions=1)
    friday, tuesday = date(2025, 1, 17), date(2025, 1, 21)
    first, second = assign_blocks([friday, tuesday], one)
    assert second - first == 1
    for closed in (date(2025, 1, 20), date(2025, 1, 18)):
        with pytest.raises(ValueError, match="not an NYSE session"):
            assign_blocks([closed], one)


def test_date_before_the_anchor_is_refused() -> None:
    with pytest.raises(ValueError, match="before the block anchor"):
        assign_blocks([add_trading_days(ANCHOR, -1)], ScoringConfig())
    assert list(assign_blocks([ANCHOR], ScoringConfig())) == [0]


def test_five_blocks_are_not_testable() -> None:
    result = score(_rows(50), TEN)
    assert result.blocks == 5
    for row in (result.pt, result.hit):
        assert (row.status, row.p_value, row.p_holm, row.statistic, row.estimate, row.k) == (
            NOT_TESTABLE,
            None,
            None,
            None,
            None,
            5,
        )
    assert (result.ci_status, result.ci_lower, result.ci_upper) == (NOT_TESTABLE, None, None)
    assert result.design_effect is not None


def test_sampled_branch_is_reproducible_and_seed_dependent() -> None:
    rows = _rows(80)
    config = replace(ScoringConfig(), n_flip=99, n_boot=99)
    first, again = score(rows, config, block_length=5), score(rows, config, block_length=5)
    assert first == again
    assert (first.block_length, first.blocks) == (5, 16)
    assert first.pt.p_value is not None and (first.pt.p_value * 100) % 1 == pytest.approx(0, abs=1e-9)
    other = score(rows, replace(config, seed=1), block_length=5)
    assert (other.ci_lower, other.ci_upper) != (first.ci_lower, first.ci_upper)


def test_holm_over_the_two_rows() -> None:
    assert _holm((_row(0.01), _row(0.04)))[0].p_holm == 0.02
    assert _holm((_row(0.01), _row(0.04)))[1].p_holm == 0.04
    assert [r.p_holm for r in _holm((_row(0.04), _row(0.01)))] == [0.04, 0.02]
    assert [r.p_holm for r in _holm((_row(0.6), _row(0.4)))] == [0.8, 0.8]
    adjusted = _holm((_row(0.2), _row(None)))
    assert (adjusted[0].p_holm, adjusted[1].p_holm) == (0.4, None)


def test_inputs_and_config_are_validated() -> None:
    with pytest.raises(ValueError):
        ScoringConfig(min_blocks=5)
    with pytest.raises(ValueError, match="missing columns"):
        score(_rows(80).drop(columns=["ticker"]))
    with pytest.raises(ValueError, match="bool"):
        score(_rows(80).astype({"pred_up": int}))
    with pytest.raises(ValueError, match="no rows"):
        score(_rows(80).iloc[:0])


def test_contract_defaults_are_pinned() -> None:
    config = ScoringConfig()
    assert (config.block_length_sessions, config.sensitivity_block_lengths) == (20, (10, 5))


def test_regime_timing_moves_the_fold_wide_score_and_not_row_one() -> None:
    rows = _rows(80)
    first_half = rows["brief_date"] < add_trading_days(ANCHOR, 40)
    rows["actual_up"] = first_half & (rows.index % 5 != 0) | ~first_half & (rows.index % 5 == 0)
    rows["pred_up"] = first_half & (rows.index % 3 != 0) | ~first_half & (rows.index % 3 == 0)
    result = score(rows, TEN)
    d = result.descriptive
    assert d.fold_wide_pt_mean == pytest.approx(0.1, abs=1e-12)
    assert result.pt.estimate == pytest.approx(d.within_date_pt_mean, abs=1e-12)
    assert abs(d.within_date_pt_mean) < 0.01
    assert d.between_date_pt_mean == pytest.approx(d.fold_wide_pt_mean - d.within_date_pt_mean, abs=1e-15)


def test_missing_returns_and_benchmarks_mask_rows_seven_and_eight_only() -> None:
    full = _rows(80, optional=True)
    masked = full.astype({"bench_momentum_up": "boolean", "bench_baserate_up": "boolean"})
    masked.loc[masked.index[:6], "spy_return"] = np.nan
    masked.loc[masked.index[3:13], "bench_momentum_up"] = pd.NA
    masked.loc[masked.index[:4], "bench_baserate_up"] = pd.NA
    alone = score(full.drop(columns=["ticker_return", "spy_return", "bench_momentum_up", "bench_baserate_up"]), TEN)
    result = score(masked, TEN)
    assert (result.pt, result.hit) == (alone.pt, alone.hit)
    assert (result.ci_lower, result.ci_upper) == (alone.ci_lower, alone.ci_upper)
    assert result.descriptive == alone.descriptive
    assert result.market_hit is not None and result.momentum is not None and result.base_rate is not None
    assert (result.market_hit.missing, result.momentum.missing, result.base_rate.missing) == (6, 10, 4)
    kept = full.drop(index=range(3, 13)).reset_index(drop=True)
    gain = (kept["pred_up"] == kept["actual_up"]).astype(float) - (kept["bench_momentum_up"] == kept["actual_up"])
    block = assign_blocks(kept["brief_date"], TEN)
    expected = np.mean([gain[block == b].mean() for b in np.unique(block)])
    assert result.momentum.estimate == pytest.approx(expected, abs=1e-12)


def _table_rows(agree: int, disagree: int) -> pd.DataFrame:
    """One block of 20 rows over 5 sessions: half up calls, half up outcomes, `agree` rows where they match."""
    n = agree + disagree
    pred = np.arange(n) % 2 == 0
    actual = pred.copy()
    actual[:disagree] = ~actual[:disagree]
    dates = [add_trading_days(ANCHOR, i // (n // 5)) for i in range(n)]
    return pd.DataFrame({"brief_date": dates, "ticker": "A", "pred_up": pred, "actual_up": actual})


def test_bound_template_matches_hand_computed_numbers() -> None:
    bounds = bound_template(_table_rows(16, 4), TEN)
    assert [b.design_effect for b in bounds] == [1.0, 2.0, 5.0, 10.0]
    one = bounds[0]
    # 16 rows score +0.5 and 4 score -0.5: mean 0.3, ddof 1 variance (16 x 0.2^2 + 4 x 0.8^2) / 19 = 3.2 / 19.
    assert one.n == 20 and one.row1_mean == pytest.approx(0.3, abs=1e-12)
    for b in bounds:
        half = 1.96 * np.sqrt(b.design_effect * (3.2 / 19) / 20)
        assert (b.row1_lower, b.row1_upper) == pytest.approx((0.3 - half, 0.3 + half), abs=1e-12)
    assert one.row1_upper == pytest.approx(0.479862, abs=1e-6)
    # Wilson 95 percent for 16 of 20 is (0.5840, 0.9193); power Phi(0.05 / sqrt(0.25 / 20) - 1.645) = 0.1155.
    assert (one.hit_rate, round(one.hit_lower, 4), round(one.hit_upper, 4)) == (0.8, 0.5840, 0.9193)
    assert round(one.power, 4) == 0.1155
    assert bounds[3].hit_upper - bounds[3].hit_lower > one.hit_upper - one.hit_lower
    assert [b.power for b in bounds] == sorted((b.power for b in bounds), reverse=True)


def test_bound_template_power_at_744_rows_is_0861() -> None:
    rows = _table_rows(16, 4)
    big = pd.concat([rows] * 37 + [rows.iloc[:4]], ignore_index=True)
    assert len(big) == 744
    assert round(bound_template(big, TEN)[0].power, 3) == 0.861


S = [add_trading_days(ANCHOR, i) for i in range(60)]


def _close(i: int) -> float:
    return 100.0 + 10.0 * np.sin(1.3 * i)


def _store() -> tuple[pd.DataFrame, pd.DataFrame]:
    """AAA briefs on sessions 5 to 44, created in session order, the M9 fold from session 35; BBB carries the rules."""
    rows = [("AAA", S[i], S[i + 5], "BUY" if i % 3 else "SELL", "RESOLVED", float(i)) for i in range(5, 45)]
    rows += [
        ("BBB", date(2025, 1, 4), S[7], "BUY", "RESOLVED", 6.0),
        ("BBB", S[10], S[14], "BUY", "RESOLVED", 6.0),
        ("BBB", S[11], S[16], "BUY", "RESOLVED", 6.0),
        ("BBB", S[11], S[16], "SELL", "RESOLVED", 6.0),
        ("BBB", S[12], S[17], "BUY", "PENDING", 6.0),
        ("BBB", S[13], S[18], "BUY", "UNRESOLVABLE", 6.0),
        ("BBB", S[30], S[35], "BUY", "RESOLVED", 6.0),
        ("BBB", S[20], S[25], "HOLD", "RESOLVED", 6.0),
        ("BBB", S[21], S[26], "BUY", "RESOLVED", 6.0),
    ]
    store = pd.DataFrame(
        rows, columns=["ticker", "brief_date", "resolution_date", "recommendation", "resolution_status", "created_at"]
    )
    store["brief_date"] = store["brief_date"].map(date.isoformat)
    store["resolution_date"] = store["resolution_date"].map(date.isoformat)
    prices = [("AAA", S[i], _close(i)) for i in range(1, 60)]
    prices += [("BBB", S[i], _close(i + 2)) for i in range(60) if i != 35]
    prices += [("SPY", S[i], 100.0 + i) for i in range(60) if i != 20]
    return store, pd.DataFrame(prices, columns=["ticker", "date", "adj_close"])


def test_frame_builder_applies_every_rule_with_counts_and_ignores_outcome_columns() -> None:
    store, prices = _store()
    frame, counts = build_frame(store, prices, 35.0, "development")
    assert counts == {
        "rows": 39,
        "non_session_brief_date": 1,
        "resolution_not_5_sessions": 2,
        "duplicate_rows": 2,
        "pending": 1,
        "unresolvable": 1,
        "missing_close": 2,
        "eligible": 32,
        "hold_or_other": 1,
        "scored": 31,
        "row7_missing_spy": 2,
        "row8_momentum_missing": 1,
        "row8_base_rate_small_pool": 26,
    }
    aaa = frame[frame["ticker"] == "AAA"].reset_index(drop=True)
    assert [d.toordinal() for d in aaa["brief_date"]] == [S[i].toordinal() for i in range(5, 35)]
    assert list(aaa["actual_up"]) == [_close(i + 5) > _close(i) for i in range(5, 35)]
    assert list(aaa["pred_up"]) == [i % 3 != 0 for i in range(5, 35)]
    assert aaa["ticker_return"].tolist() == pytest.approx([_close(i + 5) / _close(i) - 1 for i in range(5, 35)])
    assert aaa["spy_return"].isna().tolist() == [i in (15, 20) for i in range(5, 35)]
    assert aaa.loc[0, "spy_return"] == pytest.approx(5 / 105)
    assert pd.isna(aaa.loc[0, "bench_momentum_up"]) and aaa.loc[1, "bench_momentum_up"] == (_close(6) > _close(1))
    with_outcomes = store.assign(actual_direction="UP", actual_5d_return=1.0, synth_correct=1)
    again, again_counts = build_frame(with_outcomes, prices, 35.0, "development")
    pd.testing.assert_frame_equal(again, frame)
    assert again_counts == counts


def test_base_rate_pool_is_past_only_over_both_folds_and_needs_twenty_rows() -> None:
    store, prices = _store()
    frames = [build_frame(store, prices, 35.0, fold)[0] for fold in ("development", "m9")]
    aaa = pd.concat(frames, ignore_index=True).query("ticker == 'AAA'").reset_index(drop=True)
    up = {i: _close(i + 5) > _close(i) for i in range(5, 45)}
    for j, i in enumerate(range(5, 45)):
        pool = [up[k] for k in range(5, 45) if k + 5 < i]
        expected = pd.NA if len(pool) < 20 else sum(pool) > len(pool) / 2
        assert aaa.loc[j, "bench_baserate_up"] is expected or aaa.loc[j, "bench_baserate_up"] == expected, i
    assert pd.isna(aaa.loc[24, "bench_baserate_up"]) and not pd.isna(aaa.loc[25, "bench_baserate_up"])
    assert len(frames[1]) == 10


def test_frame_builder_output_scores_and_validates_its_inputs() -> None:
    store, prices = _store()
    frame, _ = build_frame(store, prices, 35.0, "development")
    result = score(frame, TEN)
    assert result.n_rows == 31 and result.market_hit is not None and result.market_hit.missing == 2
    with pytest.raises(ValueError, match="fold"):
        build_frame(store, prices, 35.0, "M8")
    with pytest.raises(ValueError, match="missing columns"):
        build_frame(store.drop(columns=["created_at"]), prices, 35.0, "m9")


def _power_csv(tmp_path: Path, rates: dict[tuple[int, int], float]) -> Path:
    rows = [("overlap5", d, c, 0.55, 20, r) for (c, d), r in rates.items()]
    rows += [
        ("overlap5", 100, 5, 0.50, 20, 0.99),
        ("overlap5", 100, 5, 0.55, 10, 0.99),
        ("iid", 100, 5, 0.55, 20, 0.99),
    ]
    path = tmp_path / "power.csv"
    columns = ["process", "dates", "calls_per_date", "p_true", "block_length", "pt_date_signflip_reject_rate"]
    frame = pd.DataFrame(rows, columns=columns)
    frame["pt_within_signflip_reject_rate"] = frame["pt_date_signflip_reject_rate"] + 0.35
    frame.to_csv(path, index=False)
    return path


def test_block_count_is_the_smallest_dates_over_20_reaching_080(tmp_path: Path) -> None:
    path = _power_csv(tmp_path, {(5, 200): 0.5, (5, 400): 0.8, (5, 600): 0.9, (10, 200): 0.9})
    assert later_study_block_count(path, 5) == 20.0


def test_block_count_picks_the_nearest_cell_and_a_tie_goes_to_the_smaller(tmp_path: Path) -> None:
    path = _power_csv(tmp_path, {(4, 200): 0.9, (4, 400): 0.95, (8, 200): 0.1, (8, 400): 0.85, (8, 600): 0.9})
    assert later_study_block_count(path, 5) == 10.0
    assert later_study_block_count(path, 6) == 10.0
    assert later_study_block_count(path, 7) == 20.0


def test_block_count_is_twice_the_largest_when_none_reaches_080(tmp_path: Path) -> None:
    path = _power_csv(tmp_path, {(5, 200): 0.2, (5, 400): 0.79, (5, 600): 0.5})
    assert later_study_block_count(path, 5) == 60.0


def test_later_study_ready_needs_blocks_rows_and_block_count() -> None:
    assert later_study_ready(783 * 2, 20, 2.0, 20)
    assert not later_study_ready(783 * 2 - 1, 20, 2.0, 20)
    assert not later_study_ready(10_000, 19, 2.0, 10)
    assert not later_study_ready(10_000, 24, 2.0, 25)
    assert later_study_ready(10_000, 25, 2.0, 25)
    assert not later_study_ready(783 * 3.6 - 1, 30, 3.6, 20)


def test_block_count_reads_the_named_column_and_defaults_to_the_date_centred_one(tmp_path: Path) -> None:
    path = _power_csv(tmp_path, {(5, 200): 0.5, (5, 400): 0.8, (5, 600): 0.9})
    assert later_study_block_count(path, 5) == 20.0
    assert later_study_block_count(path, 5, "pt_within_signflip_reject_rate") == 10.0


def test_regime_fixture_gives_row_one_near_zero_while_the_fold_wide_score_is_positive() -> None:
    rng = np.random.default_rng(12)
    sessions, names = 200, 30
    up_call, up_out = np.where(np.arange(sessions) < 100, 0.7, 0.3), np.where(np.arange(sessions) < 100, 0.6, 0.4)
    rows = pd.DataFrame(
        {
            "brief_date": np.repeat([add_trading_days(ANCHOR, i) for i in range(sessions)], names),
            "ticker": np.tile([f"T{j}" for j in range(names)], sessions),
            "pred_up": rng.random(sessions * names) < np.repeat(up_call, names),
            "actual_up": rng.random(sessions * names) < np.repeat(up_out, names),
        }
    )
    result = score(rows, ScoringConfig(block_length_sessions=20))
    d = result.descriptive
    means = np.array(_pt_by_block(rows, ScoringConfig(block_length_sessions=20)))
    se = means.std(ddof=1) / np.sqrt(means.size)
    assert abs(result.pt.estimate) < 2 * se
    assert d.fold_wide_pt_mean > 0.02
    assert d.fold_wide_pt_mean == pytest.approx(d.within_date_pt_mean + d.between_date_pt_mean, abs=1e-12)


def test_row_one_centres_on_the_date_and_not_on_the_block() -> None:
    rows = pd.DataFrame(
        {
            "brief_date": [ANCHOR, ANCHOR, ANCHOR, ANCHOR, add_trading_days(ANCHOR, 1), add_trading_days(ANCHOR, 1)],
            "ticker": list("ABCDAB"),
            "pred_up": [True, True, False, False, True, False],
            "actual_up": [True, True, False, False, False, False],
        }
    )
    d = score(rows, ScoringConfig(block_length_sessions=20)).descriptive
    assert d.within_date_pt_mean == pytest.approx((4 * 0.5 + 0.0 + 0.0) / 6, abs=1e-12)
    assert d.zero_score_date_count == 1
    assert d.between_date_pt_mean == pytest.approx(d.fold_wide_pt_mean - d.within_date_pt_mean, abs=1e-12)


def test_later_study_rule_is_2349_rows_at_design_effect_3() -> None:
    from aer.evaluation.scoring import LATER_STUDY_DESIGN_EFFECT, later_study_min_rows, later_study_ready

    assert later_study_min_rows() == 2349
    assert later_study_ready(2349, 20, LATER_STUDY_DESIGN_EFFECT, 12)
    assert not later_study_ready(2348, 20, LATER_STUDY_DESIGN_EFFECT, 12)


def test_a_time_of_day_in_brief_date_is_refused() -> None:
    rows = _rows(80)
    midnight = rows.assign(brief_date=pd.to_datetime(rows["brief_date"]))
    assert score(midnight, TEN).pt.estimate == score(rows, TEN).pt.estimate
    stamped = rows.assign(brief_date=pd.to_datetime(rows["brief_date"]) + pd.Timedelta(hours=9))
    with pytest.raises(ValueError, match="brief_date"):
        score(stamped, TEN)
    with pytest.raises(ValueError, match="brief_date"):
        bound_template(stamped)


def test_zero_score_rows_and_attenuation_factor_by_hand() -> None:
    days = [add_trading_days(ANCHOR, i) for i in range(3)]
    rows = pd.DataFrame(
        {
            "brief_date": [days[0]] + [days[1]] * 2 + [days[2]] * 4,
            "ticker": list("ABCDEFG"),
            "pred_up": [True, True, True, True, False, True, False],
            "actual_up": [True, True, False, True, True, False, False],
        }
    )
    d = score(rows, TEN).descriptive
    assert d.attenuation_factor == (0 + 1 + 3) / 7
    assert d.zero_score_date_count == 2
    assert d.zero_score_row_count == 3
