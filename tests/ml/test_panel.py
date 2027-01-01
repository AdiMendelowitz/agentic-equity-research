"""panel-v1: its features, what it refuses to learn, and its overfitting check."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

from aer.demo.generate import synthetic_series
from aer.ml import panel
from aer.ml.features import build_feature_matrix

SEED = 6700


def _market(prices: dict[str, pd.DataFrame]) -> pd.Series:
    return pd.concat([np.log(p["Close"]).diff() for p in prices.values()], axis=1).mean(axis=1)


def _prices(signals: list[float], n_sessions: int = 760) -> dict[str, pd.DataFrame]:
    return {f"SYN{i}": synthetic_series(f"SYN{i}", n_sessions, SEED + i, s).prices for i, s in enumerate(signals)}


def _frames(signals: list[float], n_sessions: int = 760) -> dict[str, pd.DataFrame]:
    prices = _prices(signals, n_sessions)
    market = _market(prices)
    return {t: panel.panel_features(t, p, market) for t, p in prices.items()}


def _last(frames: dict[str, pd.DataFrame]) -> pd.Timestamp:
    return next(iter(frames.values())).index[-6]


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    with threadpool_limits(limits=1):
        yield


@pytest.fixture(scope="module")
def noise() -> dict[str, pd.DataFrame]:
    return _frames([0.0] * 6)


@pytest.fixture(scope="module")
def noise_fit(noise: dict[str, pd.DataFrame]) -> panel.FittedPanel:
    return panel.fit_panel(noise, _last(noise))


@pytest.fixture(scope="module")
def signal() -> dict[str, pd.DataFrame]:
    return _frames([0.6] * 3 + [0.0] * 3)


@pytest.fixture(scope="module")
def signal_fit(signal: dict[str, pd.DataFrame]) -> panel.FittedPanel:
    return panel.fit_panel(signal, _last(signal))


def test_there_are_26_scale_free_and_12_extra_columns() -> None:
    assert len(set(panel.SCALE_FREE)) == 26 and len(set(panel.EXTRA)) == 12
    assert not set(panel.SCALE_FREE) & set(panel.EXTRA)


def test_scale_free_columns_do_not_move_with_the_price_level() -> None:
    prices = _prices([0.3])["SYN0"]
    dearer = prices.copy()
    dearer[["Open", "High", "Low", "Close"]] *= 40.0
    dearer["Volume"] *= 3.0
    a, b = (panel.scale_free_features(build_feature_matrix("X", prices=p), p) for p in (prices, dearer))
    pd.testing.assert_frame_equal(a, b, rtol=1e-6, atol=1e-7)


def test_the_channel_index_is_the_textbook_one_and_the_released_column_is_not() -> None:
    prices = _prices([0.0])["SYN0"]
    raw = build_feature_matrix("X", prices=prices)
    typical = ((prices["High"] + prices["Low"] + prices["Close"]) / 3).to_numpy()
    at = prices.index.get_loc(raw.index[50])
    window = typical[at - 19 : at + 1]
    expected = (window[-1] - window.mean()) / (0.015 * np.abs(window - window.mean()).mean())
    assert panel.scale_free_features(raw, prices)["cci_20"].iloc[50] == pytest.approx(expected)
    # if a later pandas-ta fixes its column, this line fails and the note in panel._cci goes
    assert raw["CCI_20_0.015"].iloc[50] == pytest.approx(
        window[-1] - window.mean() / (0.015 * np.abs(window - window.mean()).mean())
    )


@pytest.mark.parametrize("cut", [420, 555, 700])
def test_no_feature_reads_a_later_row(cut: int) -> None:
    prices = _prices([0.3, 0.0])
    whole = panel.panel_features("SYN0", prices["SYN0"], _market(prices))
    short = {t: p.iloc[: cut + 200] if cut + 200 < 760 else p.iloc[:cut] for t, p in prices.items()}
    part = panel.panel_features("SYN0", short["SYN0"], _market(short)).drop(columns="label")
    pd.testing.assert_frame_equal(part, whole.loc[part.index, part.columns], rtol=1e-9)


def test_extra_columns_by_hand() -> None:
    prices = _prices([0.0])["SYN0"]
    market = pd.Series(0.001, index=prices.index)
    row = panel.extra_features(prices, market).iloc[400]
    ret = np.log(prices["Close"]).diff().to_numpy()
    assert row["ret_5"] == pytest.approx(ret[396:401].sum())
    assert row["mom_12_1"] == pytest.approx(ret[149:380].sum())
    assert row["rel_10"] == pytest.approx(ret[391:401].sum() - 0.01)
    assert row["max_21"] == pytest.approx(ret[380:401].max())
    assert row["vol_ratio_5_60"] == pytest.approx(ret[396:401].std(ddof=1) / ret[341:401].std(ddof=1))


def test_rows_after_the_last_session_change_nothing(signal: dict, signal_fit: panel.FittedPanel) -> None:
    last = _last(signal)
    changed = {t: f.copy() for t, f in signal.items()}
    for frame in changed.values():
        later = frame.index > last
        frame.loc[later, "label"] = 1.0
        frame.loc[later, list(panel.SCALE_FREE)] = 99.0
    again = panel.fit_panel(changed, last)
    rows = signal["SYN0"].iloc[-30:-6]
    assert np.array_equal(again.predict_proba_up("SYN0", rows), signal_fit.predict_proba_up("SYN0", rows))


def test_every_fit_records_its_losses_and_none_overfits(
    noise_fit: panel.FittedPanel, signal_fit: panel.FittedPanel
) -> None:
    for fit in (noise_fit, signal_fit):
        assert np.isfinite([fit.train_loss, fit.valid_loss]).all()
        assert fit.loss_gap <= panel.MAX_LOSS_GAP and not fit.overfitted


def test_the_check_reports_a_model_that_overfits(
    noise: dict, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import lightgbm as lgb

    monkeypatch.setattr(panel, "TREE_GRID", (300,))
    monkeypatch.setattr(
        panel, "_trees", lambda n, _: lgb.LGBMClassifier(n_estimators=n, min_child_samples=5, n_jobs=1, verbose=-1)
    )
    fit = panel.fit_panel(noise, _last(noise))
    assert fit.overfitted and "exceeds training loss" in caplog.text


def test_without_a_signal_the_forecast_stays_near_the_up_rate(noise: dict, noise_fit: panel.FittedPanel) -> None:
    prob = np.concatenate([noise_fit.predict_proba_up(t, f.iloc[-100:]) for t, f in noise.items()])
    assert np.abs(prob - noise_fit.up_rate).mean() < 0.05


def test_a_planted_signal_is_learned_and_mostly_by_the_tickers_that_carry_it(signal_fit: panel.FittedPanel) -> None:
    oof = signal_fit.out_of_fold
    label = oof["label"].to_numpy()
    assert panel.log_loss(oof["prob"].to_numpy(), label) < panel.log_loss(oof["base"].to_numpy(), label) - 0.02
    own = [signal_fit.strength[f"SYN{i}"] for i in range(6)]
    assert min(own[:3]) > max(own[3:])


def test_the_common_strength_arm_gives_every_ticker_one(signal: dict) -> None:
    fit = panel.fit_panel(signal, _last(signal), panel.PanelConfig(own_strength=False))
    assert set(fit.strength.values()) == {1.0}


def test_strengths_shrink_towards_the_common_one() -> None:
    rng = np.random.default_rng(3)
    score = rng.normal(size=4000)
    code = np.repeat(np.arange(4), 1000)
    slope = np.array([0.0, 0.5, 1.0, 1.5])
    label = (rng.random(4000) < panel.sigmoid(slope[code] * score)).astype(int)
    alone = np.array([panel._own_slope(score[code == i], label[code == i])[0] for i in range(4)])
    pulled = panel._strengths(score, label, code, 4, own=True)
    assert np.allclose(alone, slope, atol=0.25)
    assert np.ptp(pulled) < np.ptp(alone) and list(np.argsort(pulled)) == list(np.argsort(alone))


def test_validation_rows_follow_their_training_rows_after_the_purge(noise: dict, noise_fit: panel.FittedPanel) -> None:
    oof = noise_fit.out_of_fold
    assert oof["fold"].nunique() == 5 and oof["session"].max() == _last(noise)
    assert (oof.groupby("fold")["session"].nunique() == 55).all()


def test_a_ticker_without_labels_is_refused(noise: dict) -> None:
    broken = {**noise, "NEW": noise["SYN0"].assign(label=np.nan)}
    with pytest.raises(ValueError, match="NEW"):
        panel.fit_panel(broken, _last(noise))
