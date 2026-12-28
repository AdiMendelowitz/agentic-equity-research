"""Changing the future leaves the past unchanged: the label's definition and every arm's predictions."""

from __future__ import annotations

import numpy as np
import pytest

from aer.bench import harness, protocol, universe

CELL = "s03-hom"  # the cell with every arm
ORIGIN = protocol.WINDOW_START


@pytest.fixture(scope="module")
def unchanged() -> dict[str, np.ndarray]:
    return harness.compute(CELL, universe.PILOT_SEED, protocol.TEST)


def test_the_label_looks_exactly_five_sessions_ahead() -> None:
    prices = universe.build_prices(CELL, universe.PILOT_SEED, 3)
    frames = universe.build_universe(CELL, universe.PILOT_SEED, 3)
    for ticker, frame in frames.items():
        close = prices[ticker]["Close"].to_numpy()
        labelled = frame[frame.index <= 1094]
        rows = labelled.index.to_numpy()
        assert len(rows) and rows[-1] == 1094 and len(rows) == 1094 - rows[0] + 1
        assert labelled["label"].tolist() == (close[rows + 5] / close[rows] - 1 > 0.001).astype(float).tolist()
        assert frame.loc[1095:, "label"].isna().all() and frame.index[-1] == 1099


# A session's features read its own prices, so the future of session s starts at s + 1.
@pytest.mark.parametrize("session", range(ORIGIN, ORIGIN + 5))
def test_prices_after_a_session_change_no_prediction_up_to_it(
    session: int, unchanged: dict[str, np.ndarray], monkeypatch: pytest.MonkeyPatch
) -> None:
    build = universe.build_prices

    def changed(cell: str, universe_seed: int, n_tickers: int) -> dict:
        panel = build(cell, universe_seed, n_tickers)
        rng = np.random.default_rng(1)
        for prices in panel.values():
            later = prices.index[session + 1 :]
            factor = rng.uniform(0.9, 1.1, len(later))  # wider would trip the price-jump guard
            prices.loc[later, ["Open", "High", "Low", "Close"]] *= factor[:, None]
        return panel

    monkeypatch.setattr(universe, "build_prices", changed)
    before, after = unchanged, harness.compute(CELL, universe.PILOT_SEED, protocol.TEST)

    for name in ("arm", "ticker", "session"):
        assert np.array_equal(before[name], after[name])
    at = (before["session"] >= ORIGIN) & (before["session"] <= session)
    flags = at & (before["arm"] == "B4")
    assert flags.any() and np.array_equal(before["gate"][flags], after["gate"][flags])
    differs = np.flatnonzero(at & (before["prob"] != after["prob"]))
    found = [
        f"{before['arm'][i]} {before['ticker'][i]} session {before['session'][i]}: "
        f"{before['prob'][i]:.6f} -> {after['prob'][i]:.6f}"
        for i in differs
    ]
    assert not found, f"{len(found)} differ, first: {found[:6]}"
    later = before["session"] > session
    assert not np.array_equal(before["prob"][later], after["prob"][later])  # the change did bite
