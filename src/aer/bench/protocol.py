"""Rolling-origin protocol of design section 3. Sessions are numbered from 0."""

from dataclasses import dataclass

from aer.ml.constants import PREDICTION_HORIZON_DAYS

N_SESSIONS = 1100
WINDOW_START = 850
CADENCES = (20, 60, 250)
REFERENCE_CADENCE = 60


@dataclass(frozen=True)
class Size:
    """What a run covers. Only BENCH is the registered size; TEST exists so that the harness can be tested."""

    n_tickers: int
    burn_in: tuple[int, ...]
    window_end: int  # exclusive: the scored sessions are WINDOW_START to window_end - 1
    matching: int  # scored sessions that form the matching period
    n_estimators: int | None = None  # None keeps the released LightGBM tree count
    worker_counts: tuple[int, ...] = (1, 2, 4, 6, 8)


# The last five sessions of the series never receive a label, hence window_end 1,095.
BENCH = Size(25, (610, 670, 730, 790), N_SESSIONS - PREDICTION_HORIZON_DAYS, 100)
TEST = Size(5, (790,), 856, 3, n_estimators=5, worker_counts=(1, 2))


def window_origins(cadence: int, size: Size) -> tuple[int, ...]:
    return tuple(range(WINDOW_START, size.window_end, cadence))


def last_training_session(origin: int) -> int:
    """A training row is a session t whose label has resolved at the origin, t + horizon <= origin."""
    return origin - PREDICTION_HORIZON_DAYS


def segments(origins: tuple[int, ...], end: int) -> list[tuple[int, int]]:
    """(origin, stop) pairs: the fit made at origin predicts sessions origin to stop - 1."""
    return list(zip(origins, (*origins[1:], end), strict=True))


def matching_sessions(size: Size) -> range:
    return range(WINDOW_START, min(WINDOW_START + size.matching, size.window_end))


def scored_sessions(size: Size) -> range:
    return range(matching_sessions(size).stop, size.window_end)
