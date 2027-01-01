"""The seven synthetic cells, and that no arm sees the future."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from aer.bench import protocol, universe
from aer.panel_bench import arms, cells, harness

SEED = 6701


@pytest.mark.parametrize(("name", "first"), [("none", "s00"), ("everywhere", "s03-hom"), ("half", "s03-split")])
def test_three_cells_are_those_of_the_first_bench(name: str, first: str) -> None:
    ours, theirs = cells.build_prices(name, SEED, 3), universe.build_prices(first, SEED, 3)
    for ticker, prices in ours.items():
        pd.testing.assert_frame_equal(prices, theirs[ticker], rtol=1e-12)


def _returns(name: str, n: int = 12) -> dict[str, np.ndarray]:
    return {t: np.log(p["Close"]).diff().to_numpy()[1:] for t, p in cells.build_prices(name, SEED, n).items()}


def test_the_rising_cell_has_about_57_percent_up_labels() -> None:
    rate = np.mean([f["label"].mean() for f in cells.build_universe("rising", SEED, 25).values()])
    assert 0.53 < rate < 0.61


def test_the_reversal_cell_mirrors_the_signal() -> None:
    base, up, down = (_returns(n) for n in ("none", "everywhere", "reversal"))
    for ticker in base:
        assert np.allclose(up[ticker] - base[ticker], base[ticker] - down[ticker], atol=1e-12)


def test_the_volatility_cell_drifts_down_after_volatile_sessions_only() -> None:
    base, shifted = _returns("none"), _returns("volatility")
    added = np.concatenate([shifted[t] - base[t] for t in base])
    assert np.allclose(np.unique(added.round(9)), [-0.0045, 0.0045])


def test_the_switch_off_cell_keeps_its_signal_until_session_970() -> None:
    base, on, off = (_returns(n) for n in ("none", "everywhere", "switch-off"))
    cut = cells.SWITCH_SESSION - 1  # returns start at session 1
    for ticker in base:
        assert np.allclose(off[ticker][:cut], on[ticker][:cut], atol=1e-12)
        assert np.allclose(off[ticker][cut:], base[ticker][cut:], atol=1e-12)


@pytest.fixture(scope="module")
def unchanged() -> dict[str, np.ndarray]:
    return harness.compute("everywhere", SEED, protocol.TEST)


def test_every_arm_scores_every_ticker_and_session(unchanged: dict[str, np.ndarray]) -> None:
    assert len(unchanged["arm"]) == harness.expected_rows(protocol.TEST)
    assert set(unchanged["arm"]) == set(arms.ARMS)
    assert ((unchanged["prob"] > 0) & (unchanged["prob"] < 1)).all()
    assert np.isfinite(unchanged["train_loss"]).all()
    gated = unchanged["loss_gate"] >= 0
    assert set(unchanged["arm"][gated]) == set(arms.PANEL_ARMS)


def test_the_two_borrowed_arms_equal_the_first_bench(unchanged: dict[str, np.ndarray]) -> None:
    from aer.bench import arms as first
    from aer.bench import harness as first_harness

    with first_harness.trees(protocol.TEST):
        ctx = first.Context(("s03-hom", SEED), cells.build_universe("everywhere", SEED, 5), protocol.TEST)
        specs = {
            "blend-v1": first.ArmSpec("blend-v1@60", "ensemble", geometry="holdout"),
            "pooled-lgbm": first.ArmSpec("B5", "pooled", "lgbm_cal"),
        }
        for name, spec in specs.items():
            expected = np.concatenate([r.prob for r in first.run_arm(ctx, spec)])
            assert np.allclose(unchanged["prob"][unchanged["arm"] == name], expected, atol=1e-12), name


@pytest.mark.parametrize("session", [850, 853])
def test_prices_after_a_session_change_no_prediction_up_to_it(
    session: int, unchanged: dict[str, np.ndarray], monkeypatch: pytest.MonkeyPatch
) -> None:
    build = cells.build_prices

    def changed(*args) -> dict[str, pd.DataFrame]:
        panel = build(*args)
        rng = np.random.default_rng(1)
        for prices in panel.values():
            later = prices.index[session + 1 :]
            prices.loc[later, ["Open", "High", "Low", "Close"]] *= rng.uniform(0.9, 1.1, len(later))[:, None]
        return panel

    monkeypatch.setattr(cells, "build_prices", changed)
    after = harness.compute("everywhere", SEED, protocol.TEST)
    at = unchanged["session"] <= session
    assert np.array_equal(unchanged["prob"][at], after["prob"][at])
    assert not np.array_equal(unchanged["prob"], after["prob"])
