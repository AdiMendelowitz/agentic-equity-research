"""Shared fits: the same bytes with the cache on and off, and from an empty cache twice (reduced panel)."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from aer.bench import arms, checkpoint, harness, protocol, universe
from aer.bench.fits import FitCache
from aer.ml import models, predictor

CELL, SEED, SIZE = "s03-hom", universe.PILOT_SEED, protocol.TEST


def _bytes(path: Path, columns: dict[str, np.ndarray]) -> bytes:
    checkpoint.write(path, columns, "test", CELL, SEED)
    return path.read_bytes()


@pytest.fixture(scope="module")
def cached() -> tuple[dict[str, np.ndarray], FitCache]:
    cache = FitCache()
    return harness.compute(CELL, SEED, SIZE, cache), cache


def test_the_run_fits_exactly_the_planned_keys(cached: tuple) -> None:
    columns, cache = cached
    assert SIZE.n_tickers == 5
    assert cache.keys == arms.plan_keys(CELL, SEED, SIZE)
    assert (len(set(columns["arm"])), len(columns["arm"])) == harness.expected_counts(CELL, SIZE)
    assert np.isfinite(columns["prob"]).all() and ((columns["prob"] >= 0) & (columns["prob"] <= 1)).all()
    b4 = columns["arm"] == "B4"
    assert columns["session"][b4].min() == SIZE.burn_in[0] and columns["session"][~b4].min() == 850
    assert set(columns["gate"][b4]) <= {0, 1} and set(columns["gate"][~b4]) == {-1}
    assert columns["fit_age"].min() >= 5


def test_the_cache_does_not_change_the_bytes(cached: tuple, tmp_path: Path) -> None:
    columns, _ = cached
    uncached = harness.compute(CELL, SEED, SIZE, FitCache(enabled=False))
    assert _bytes(tmp_path / "on", columns) == _bytes(tmp_path / "off", uncached)


def test_two_runs_from_an_empty_cache_give_the_same_bytes(cached: tuple, tmp_path: Path) -> None:
    columns, _ = cached
    assert _bytes(tmp_path / "first", columns) == _bytes(tmp_path / "second", harness.compute(CELL, SEED, SIZE))


def test_cadences_20_and_60_share_their_fits_over_several_origins(monkeypatch: pytest.MonkeyPatch) -> None:
    size = dataclasses.replace(SIZE, n_tickers=2, window_end=931)
    assert protocol.window_origins(20, size) == (850, 870, 890, 910, 930)
    assert protocol.window_origins(60, size) == (850, 910)
    fitted: list[int] = []
    real = models.fit_ensemble
    monkeypatch.setattr(models, "fit_ensemble", lambda *a, **k: fitted.append(1) or real(*a, **k))
    cache = FitCache()
    harness.compute(CELL, SEED, size, cache)
    # Per ticker: ensemble fits are 6 all-rows origins (790 and the five of cadence 20), 5 with a holdout and 5
    # families at 2 origins; 3 out-of-fold keys; 2 momentum keys. Then 2 pooled models at 2 origins.
    assert len(fitted) == 2 * (6 + 5 + 10)
    assert len(cache.keys) == 2 * (6 + 5 + 10 + 3 + 2) + 4
    assert cache.keys == arms.plan_keys(CELL, SEED, size)


def test_holdout_fit_age_counts_from_the_last_cross_validation_row() -> None:
    frames = universe.build_universe(CELL, SEED, 1)
    (spec,) = [s for s in arms.arm_specs(CELL) if s.name == "blend-v1@60"]
    with harness.trees(SIZE):
        (rows,) = arms.run_arm(arms.Context((CELL, SEED), frames, SIZE), spec)
    for origin, stop in protocol.segments(arms.origins_of(spec, SIZE), SIZE.window_end):
        X_cv, _ = predictor.cv_block(arms.training_rows(frames["SYN1"], origin))
        assert X_cv.index[-1] < protocol.last_training_session(origin)  # the holdout lies between
        inside = (rows.sessions >= origin) & (rows.sessions < stop)
        assert inside.any()
        np.testing.assert_array_equal(rows.fit_age[inside], rows.sessions[inside] - X_cv.index[-1])
