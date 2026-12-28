"""Inference of design section 5 and the size check of section 7."""

import itertools
import math
from collections.abc import Iterator

import numpy as np
from scipy import stats as sps

from aer.evaluation.inference import sign_flip_test_on_estimates

SEED = 20261221
ALPHA = 0.05
N_FLIP = 100_000
N_RESAMPLES = 10_000
NULL_TOLERANCE = 0.0005
SESOI = {"P1": 0.002, "P2": 0.005, "P3": 0.005, "P4": 0.01, "P5": 0.005, "P6": 0.01}
SIZE_N = {p: (10, 15, 20) if p == "P6" else (20,) for p in SESOI}
SD_MULTIPLIERS = (0.5, 1.0, 2.0, 4.0)
DISTRIBUTIONS = ("normal", "t3")
SIZE_VECTORS = 10_000
SIZE_FLIPS = 10_000
_CHUNK = 500
_EXACT_MAX = 12  # sign_flip_test_on_estimates enumerates every pattern up to this many estimates


def holm(p: list[float]) -> list[float]:
    p_arr = np.asarray(p, dtype=float)
    order = np.argsort(p_arr, kind="stable")
    adjusted = np.maximum.accumulate((len(p_arr) - np.arange(len(p_arr))) * p_arr[order])
    out = np.empty(len(p_arr))
    out[order] = np.minimum(adjusted, 1.0)
    return out.tolist()


def bca(d: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    if np.ptp(d) == 0:  # BCa is undefined without spread; every resample is the same number
        return float(d[0]), float(d[0])
    result = sps.bootstrap((d,), np.mean, n_resamples=N_RESAMPLES, confidence_level=0.95, method="BCa", rng=rng)
    return float(result.confidence_interval.low), float(result.confidence_interval.high)


def contrast(d: np.ndarray) -> tuple[float, float, float, float]:
    """(estimate, low, high, two-sided p). One generator per contrast: the flips are drawn first."""
    rng = np.random.default_rng(SEED)
    _, p = sign_flip_test_on_estimates(d, 0.0, N_FLIP, rng)
    low, high = bca(d, rng)
    return float(np.mean(d)), low, high, p


def one_sided_above(d: np.ndarray, null: float) -> float:
    """p of mean(d) > null, from the two-sided test: the sign-flip distribution is symmetric about zero."""
    t, p = sign_flip_test_on_estimates(d, null, N_FLIP, np.random.default_rng(SEED))
    return p / 2 if t > 0 else 1.0 - p / 2


def verdict(p_holm: float, low: float, high: float, sesoi: float) -> str:
    if p_holm < ALPHA:
        return "significant"
    return "no effect of interest" if -sesoi < low and high < sesoi else "inconclusive"


def power_from_observed_sd(n: int, sd: float, effect: float) -> float:
    """Noncentral t diagnostic only; the registered power is the size check's."""
    if not sd > 0:
        return math.nan
    crit, nc = sps.t.ppf(1 - ALPHA / 2, n - 1), effect / sd * math.sqrt(n)
    return float(sps.nct.sf(crit, n - 1, nc) + sps.nct.cdf(-crit, n - 1, nc))


def _noise(distribution: str, n: int, n_vectors: int, rng: np.random.Generator) -> np.ndarray:
    """Unit-variance columns, one simulated vector each."""
    if distribution == "normal":
        return rng.standard_normal((n, n_vectors))
    return rng.standard_t(3, (n, n_vectors)) / math.sqrt(3.0)


def _flips(n: int, n_flip: int, n_vectors: int, rng: np.random.Generator) -> Iterator[tuple[slice, np.ndarray]]:
    exact = np.array(list(itertools.product((1.0, -1.0), repeat=n))) if n <= _EXACT_MAX else None
    for start in range(0, n_vectors, _CHUNK):
        yield slice(start, start + _CHUNK), rng.choice((-1.0, 1.0), size=(n_flip, n)) if exact is None else exact


def rejection_rate(vectors: np.ndarray, n_flip: int, rng: np.random.Generator) -> float:
    """Share of columns that the registered test rejects at ALPHA.

    Sign flips keep the sum of squares, so the studentised statistic is increasing in |sum| and only sums are compared.
    """
    n, n_vectors = vectors.shape
    rejected = 0
    for part, signs in _flips(n, n_flip, n_vectors, rng):
        chunk = vectors[:, part]
        count = np.sum(np.abs(signs @ chunk) >= np.abs(chunk.sum(axis=0)) * (1 - 1e-12), axis=0)
        p = count / len(signs) if n <= _EXACT_MAX else (1 + count) / (1 + len(signs))
        rejected += int(np.sum(p < ALPHA))
    return rejected / n_vectors


def _ratio_at_power(noise: np.ndarray, n_flip: int, target: float = 0.8) -> float:
    """Effect over standard deviation at which the power reaches target, by bisection on common random numbers."""
    low, high = 0.05, 5.0
    for _ in range(12):
        mid = math.sqrt(low * high)
        power = rejection_rate(noise + mid, n_flip, np.random.default_rng(SEED))
        low, high = (mid, high) if power < target else (low, mid)
    return math.sqrt(low * high)


def size_check(proxy: dict[str, float], n_vectors: int = SIZE_VECTORS, n_flip: int = SIZE_FLIPS) -> list[dict]:
    """False-positive rate, power at the smallest effect of interest and the spread at which power is 0.8."""
    rows = []
    ratios: dict[tuple[str, int], float] = {}
    for primary, sesoi in SESOI.items():
        base = proxy.get(primary)
        if base is None:
            continue
        for distribution in DISTRIBUTIONS:
            for n in SIZE_N[primary]:
                noise = _noise(distribution, n, n_vectors, np.random.default_rng([SEED, n]))
                if (distribution, n) not in ratios:
                    ratios[distribution, n] = _ratio_at_power(noise[:, :2000], n_flip)
                for multiplier in SD_MULTIPLIERS:
                    sd = multiplier * base
                    for effect in (0.0, sesoi):
                        rate = rejection_rate(effect + sd * noise, n_flip, np.random.default_rng(SEED))
                        rows.append(
                            {
                                "primary": primary,
                                "distribution": distribution,
                                "n": n,
                                "sd_multiplier": multiplier,
                                "sd": sd,
                                "effect": effect,
                                "rate": rate,
                                "sd_at_power_80": sesoi / ratios[distribution, n],
                            }
                        )
    return rows
