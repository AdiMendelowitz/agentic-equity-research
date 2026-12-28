"""Shared fits of design section 7: each identical fit is computed once for one universe and cell."""

from collections.abc import Callable
from typing import Any, NamedTuple

POOLED = "pooled"


class FitKey(NamedTuple):
    universe: tuple[str, int]  # cell and universe seed
    ticker: str  # or POOLED
    origin: int
    geometry: str  # "holdout" or "allrows"
    features: str
    family: str


class FitCache:
    """Keeps fitted outputs (probabilities, calibrators, flags), not models, to hold memory down."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self.keys: set[FitKey] = set()
        self.fallbacks: set[FitKey] = set()  # fits whose Platt calibrator returned None
        self._store: dict[FitKey, Any] = {}

    def get(self, key: FitKey, fit: Callable[[], Any]) -> Any:
        self.keys.add(key)
        if key in self._store:
            return self._store[key]
        value = fit()
        if self.enabled:
            self._store[key] = value
        return value
