"""The seven synthetic cells of the design, section 2."""

from typing import NamedTuple

import numpy as np
import pandas as pd

from aer.bench.protocol import N_SESSIONS
from aer.bench.universe import MARKET_SIGMA
from aer.demo.generate import SIGMA_HIGH, SIGMA_LOW, synthetic_series
from aer.ml.panel import panel_features

UNIVERSE_SEEDS = tuple(range(7000, 7020))
PILOT_SEED = 6999
SWITCH_SESSION = 970
RISING_DRIFT = 0.002  # per session; gives about 57% up labels
_PRICE_COLUMNS = ["Open", "High", "Low", "Close"]


class Cell(NamedTuple):
    signal: float  # strength of the momentum signal of the first bench; negative turns it into a reversal
    split: bool = False  # tickers with an odd index carry twice the signal, the others none
    drift: float = 0.0
    volatility: float = 0.0  # strength of a drift set by yesterday's volatility state, negative after a volatile day
    switches_off: bool = False


CELLS: dict[str, Cell] = {
    "none": Cell(0.0),
    "everywhere": Cell(0.3),
    "half": Cell(0.3, split=True),
    "rising": Cell(0.3, drift=RISING_DRIFT),
    "reversal": Cell(-0.3),
    "volatility": Cell(0.0, volatility=0.3),
    "switch-off": Cell(0.3, switches_off=True),
}


def ticker_signal(cell: Cell, index: int) -> float:
    if not cell.split:
        return cell.signal
    return 2 * cell.signal if index % 2 else 0.0


def added_drift(cell: Cell, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """What the cell adds to each session's log return, on top of the series and the common market shock."""
    out = np.full(len(mu), cell.drift)
    if cell.volatility:
        middle = (SIGMA_LOW + SIGMA_HIGH) / 2
        state = np.where(sigma > middle, 1.0, -1.0)
        out[1:] -= cell.volatility * middle * state[:-1]
    if cell.switches_off:
        out[SWITCH_SESSION:] -= mu[SWITCH_SESSION:]
    return out


def build_prices(name: str, universe_seed: int, n_tickers: int) -> dict[str, pd.DataFrame]:
    cell = CELLS[name]
    market = np.random.default_rng(universe_seed * 1000 + 999).normal(0, MARKET_SIGMA, N_SESSIONS)
    panel = {}
    for i in range(n_tickers):
        ticker = f"SYN{i + 1}"
        series = synthetic_series(ticker, N_SESSIONS, universe_seed * 1000 + i, ticker_signal(cell, i))
        shift = market + added_drift(cell, series.mu.to_numpy(), series.sigma.to_numpy())
        prices = series.prices
        prices[_PRICE_COLUMNS] = prices[_PRICE_COLUMNS].mul(np.exp(np.cumsum(shift)), axis=0)
        panel[ticker] = prices
    return panel


def market_return(prices: dict[str, pd.DataFrame]) -> pd.Series:
    """The equal-weighted mean daily log return."""
    return pd.concat([np.log(p["Close"]).diff() for p in prices.values()], axis=1).mean(axis=1)


def build_universe(name: str, universe_seed: int, n_tickers: int) -> dict[str, pd.DataFrame]:
    """Every feature column and the label, indexed by session number."""
    prices = build_prices(name, universe_seed, n_tickers)
    market = market_return(prices)
    out = {}
    for ticker, table in prices.items():
        frame = panel_features(ticker, table, market)
        frame.index = table.index.get_indexer(frame.index)
        out[ticker] = frame
    return out
