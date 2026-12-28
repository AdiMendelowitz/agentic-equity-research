"""The data-generating process of design section 2."""

import numpy as np
import pandas as pd

from aer.bench.protocol import N_SESSIONS
from aer.demo.generate import synthetic_series
from aer.ml.features import build_feature_matrix

# name -> (signal s, heterogeneity h). At s 0 the two heterogeneity levels are the same data, so there is one cell.
CELLS: dict[str, tuple[float, str]] = {
    "s00": (0.0, "hom"),
    "s03-hom": (0.3, "hom"),
    "s03-split": (0.3, "split"),
    "s06-hom": (0.6, "hom"),
    "s06-split": (0.6, "split"),
}
UNIVERSE_SEEDS = tuple(range(5000, 5020))
PILOT_SEED = 4999
MARKET_SIGMA = 0.008
_PRICE_COLUMNS = ["Open", "High", "Low", "Close"]


def ticker_signal(cell: str, index: int) -> float:
    signal, heterogeneity = CELLS[cell]
    if heterogeneity == "hom":
        return signal
    return 2 * signal if index % 2 else 0.0


def build_prices(cell: str, universe_seed: int, n_tickers: int) -> dict[str, pd.DataFrame]:
    market = np.random.default_rng(universe_seed * 1000 + 999).normal(0, MARKET_SIGMA, N_SESSIONS)
    shock = np.exp(np.cumsum(market))
    panel = {}
    for i in range(n_tickers):
        ticker = f"SYN{i + 1}"
        prices = synthetic_series(ticker, N_SESSIONS, universe_seed * 1000 + i, ticker_signal(cell, i)).prices
        prices[_PRICE_COLUMNS] = prices[_PRICE_COLUMNS].mul(shock, axis=0)
        panel[ticker] = prices
    return panel


def feature_frame(ticker: str, prices: pd.DataFrame) -> pd.DataFrame:
    """Features and label of one series, indexed by session number."""
    matrix = build_feature_matrix(ticker, prices=prices)
    matrix.index = prices.index.get_indexer(matrix.index)
    return matrix


def build_universe(cell: str, universe_seed: int, n_tickers: int) -> dict[str, pd.DataFrame]:
    """Features are computed once on the full series; a test checks that they use no later row."""
    return {t: feature_frame(t, p) for t, p in build_prices(cell, universe_seed, n_tickers).items()}
