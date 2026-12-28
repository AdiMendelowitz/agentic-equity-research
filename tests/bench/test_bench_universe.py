"""The data-generating process of design section 2."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from aer.bench import universe
from aer.ml.constants import FEATURE_COLS


def test_every_bar_keeps_its_ohlc_bounds_after_the_market_shock() -> None:
    for cell in universe.CELLS:
        for prices in universe.build_prices(cell, universe.PILOT_SEED, 25).values():
            assert len(prices) == 1100
            assert (prices["Low"] <= prices[["Open", "Close"]].min(axis=1)).all()
            assert (prices["High"] >= prices[["Open", "Close"]].max(axis=1)).all()


def test_features_use_no_later_row() -> None:
    prices = universe.build_prices("s03-hom", universe.PILOT_SEED, 1)["SYN1"]
    full = universe.feature_frame("SYN1", prices)
    assert [c for c in full.columns if c != "label"] == FEATURE_COLS
    for last in (700, 900, 1099):
        cut = universe.feature_frame("SYN1", prices.iloc[: last + 1])
        assert cut.index[-1] == last
        pd.testing.assert_frame_equal(cut[FEATURE_COLS], full.loc[:last, FEATURE_COLS], check_exact=True)


def test_there_are_five_cells_and_split_puts_twice_the_signal_on_odd_tickers() -> None:
    assert list(universe.CELLS) == ["s00", "s03-hom", "s03-split", "s06-hom", "s06-split"]
    assert [universe.ticker_signal("s03-split", i) for i in range(4)] == [0.0, 0.6, 0.0, 0.6]
    assert [universe.ticker_signal("s06-hom", i) for i in range(2)] == [0.6, 0.6]
    assert universe.UNIVERSE_SEEDS == tuple(range(5000, 5020))


def test_without_signal_the_two_heterogeneity_levels_are_the_same_data(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(universe.CELLS, "s00-split", (0.0, "split"))
    a = universe.build_prices("s00", 5000, 4)
    b = universe.build_prices("s00-split", 5000, 4)
    for ticker in a:
        pd.testing.assert_frame_equal(a[ticker], b[ticker], check_exact=True)
    assert not np.allclose(a["SYN2"]["Close"], universe.build_prices("s03-split", 5000, 4)["SYN2"]["Close"])
