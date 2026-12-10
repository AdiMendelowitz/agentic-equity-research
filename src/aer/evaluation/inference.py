"""Date-block sign-flip and permutation tests, design effect and wild cluster bootstrap for the evaluation contract."""

import itertools
import math
from collections.abc import Callable, Iterable
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

Stat = Callable[[Any, Any], float]

WEBB_THRESHOLD = 12
_WEBB_VALUES = np.sqrt(np.array([0.5, 1.0, 1.5]))
_WEBB_WEIGHTS = np.concatenate([-_WEBB_VALUES, _WEBB_VALUES])


def _as_bool(x: ArrayLike) -> NDArray[np.bool_]:
    return np.asarray(x) > 0


def mcc(pred: ArrayLike, actual: ArrayLike) -> float:
    p, a = _as_bool(pred), _as_bool(actual)
    tp, tn = float(np.sum(p & a)), float(np.sum(~p & ~a))
    fp, fn = float(np.sum(p & ~a)), float(np.sum(~p & a))
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return 0.0 if denominator == 0.0 else (tp * tn - fp * fn) / denominator


def pesaran_timmermann(pred: ArrayLike, actual: ArrayLike) -> float:
    """Pesaran and Timmermann (1992), J. Business and Economic Statistics 10(4), equation 4."""
    p, a = _as_bool(pred), _as_bool(actual)
    n = p.size
    if n == 0:
        return 0.0
    hit = float(np.mean(p == a))
    px, py = float(np.mean(p)), float(np.mean(a))
    expected = py * px + (1 - py) * (1 - px)
    var_hit = expected * (1 - expected) / n
    var_expected = ((2 * py - 1) ** 2 * px * (1 - px) + (2 * px - 1) ** 2 * py * (1 - py)) / n
    var_expected += 4 * py * px * (1 - py) * (1 - px) / n**2
    variance = var_hit - var_expected
    return 0.0 if variance <= 0.0 else (hit - expected) / math.sqrt(variance)


def _codes(x: ArrayLike) -> NDArray[np.intp]:
    return np.unique(np.asarray(x), return_inverse=True)[1].ravel()


class _Blocks:
    def __init__(self, block_id: ArrayLike, ticker: ArrayLike, offset: ArrayLike) -> None:
        self.block = _codes(block_id)
        ticker_code, offset_code = _codes(ticker), _codes(offset)
        self.slot = ticker_code * (int(offset_code.max()) + 1) + offset_code
        self.k = int(self.block.max()) + 1
        n_slots = int(self.slot.max()) + 1
        if np.unique(self.block * n_slots + self.slot).size != self.block.size:
            raise ValueError("(block, ticker, offset) must identify each row once")
        self.table = np.full((self.k, n_slots), -1, dtype=np.intp)
        self.table[self.block, self.slot] = np.arange(self.block.size)

    def partners(self, perm: NDArray[np.intp]) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
        partner = self.table[perm[self.block], self.slot]
        keep = partner >= 0
        return np.flatnonzero(keep), partner[keep]


def block_permutation_test(
    stat: Stat,
    pred: ArrayLike,
    actual: ArrayLike,
    block_id: ArrayLike,
    ticker: ArrayLike,
    offset: ArrayLike,
    n_perm: int,
    rng: np.random.Generator,
    exact_max_blocks: int = 7,
) -> tuple[float, float]:
    p, a = np.asarray(pred), np.asarray(actual)
    blocks = _Blocks(block_id, ticker, offset)
    observed = float(stat(p, a))
    perms: Iterable[NDArray[np.intp]]
    if blocks.k <= exact_max_blocks:
        everything = itertools.permutations(range(blocks.k))
        perms = (np.array(q, dtype=np.intp) for q in itertools.islice(everything, 1, None))
        total = math.factorial(blocks.k) - 1
    else:
        if n_perm < 1:
            raise ValueError("n_perm must be at least 1")
        perms = (rng.permutation(blocks.k) for _ in range(n_perm))
        total = n_perm
    count = 0
    for perm in perms:
        rows, partner = blocks.partners(perm)
        if abs(float(stat(p[rows], a[partner]))) >= abs(observed):
            count += 1
    return observed, (1 + count) / (1 + total)


def _studentised_mean(estimates: NDArray[np.float64]) -> NDArray[np.float64]:
    k = estimates.shape[-1]
    mean, sd = estimates.mean(axis=-1), estimates.std(axis=-1, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.sqrt(k) * mean / sd
    return np.where(sd > 0, t, np.where(mean == 0.0, 0.0, np.inf))


def block_sign_flip_test(
    score: ArrayLike,
    block_id: ArrayLike,
    null: float,
    n_flip: int,
    rng: np.random.Generator,
    exact_max_blocks: int = 12,
) -> tuple[float, float]:
    """Studentised sign-flip randomisation test over block means; Canay, Romano and Shaikh (2017), Econometrica 85(3)."""
    x = np.asarray(score, dtype=float) - null
    codes = _codes(block_id)
    k = int(codes.max()) + 1
    if k < 2:
        raise ValueError("at least 2 blocks are required")
    estimates = np.bincount(codes, weights=x, minlength=k) / np.bincount(codes, minlength=k)
    if np.ptp(estimates) == 0.0:
        raise ValueError("block estimates have zero spread")
    observed = float(_studentised_mean(estimates))
    if k <= exact_max_blocks:
        signs = np.array(list(itertools.product((1.0, -1.0), repeat=k)))
        extreme = np.abs(_studentised_mean(signs * estimates)) >= abs(observed) * (1 - 1e-12)
        return observed, float(extreme.mean())
    if n_flip < 1:
        raise ValueError("n_flip must be at least 1")
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_flip, k))
    count = int(np.sum(np.abs(_studentised_mean(signs * estimates)) >= abs(observed) * (1 - 1e-12)))
    return observed, (1 + count) / (1 + n_flip)


def design_effect(correct: ArrayLike, date_id: ArrayLike) -> float:
    c = np.asarray(correct, dtype=float)
    n = c.size
    if n == 0:
        raise ValueError("no rows")
    p = float(c.mean())
    if p <= 0.0 or p >= 1.0:
        raise ValueError(f"hit rate {p} leaves the variance undefined")
    date_sums = np.bincount(_codes(date_id), weights=c - p)
    clustered = float(np.sum(date_sums**2)) / n**2
    return clustered / (p * (1 - p) / n)


class BootstrapCI(NamedTuple):
    estimate: float
    lower: float
    upper: float
    weights: str


def _cr1_se(cluster_sums: NDArray[np.float64], n: int) -> NDArray[np.float64]:
    g = cluster_sums.shape[-1]
    return np.sqrt(g / (g - 1) * np.sum(cluster_sums**2, axis=-1)) / n


def wild_cluster_bootstrap_ci(
    d: ArrayLike, cluster: ArrayLike, n_boot: int, rng: np.random.Generator, level: float = 0.95
) -> BootstrapCI:
    """Bootstrap-t interval for mean(d); Cameron, Gelbach and Miller (2008), Webb (2023) for few clusters."""
    x = np.asarray(d, dtype=float)
    codes = _codes(cluster)
    g = int(codes.max()) + 1
    if g < 2:
        raise ValueError("at least 2 clusters are required")
    n = x.size
    estimate = float(x.mean())
    sizes = np.bincount(codes, minlength=g).astype(float)
    sums = np.bincount(codes, weights=x - estimate, minlength=g)
    se = float(_cr1_se(sums, n))
    if g < WEBB_THRESHOLD:
        scheme, w = "webb", rng.choice(_WEBB_WEIGHTS, size=(n_boot, g))
    else:
        scheme, w = "rademacher", rng.choice(np.array([-1.0, 1.0]), size=(n_boot, g))
    shift = (w * sums).sum(axis=1) / n
    se_boot = _cr1_se(w * sums - np.outer(shift, sizes), n)
    t = np.divide(shift, se_boot, out=np.zeros_like(shift), where=se_boot > 0)
    alpha = 1.0 - level
    lower = estimate - float(np.quantile(t, 1 - alpha / 2)) * se
    upper = estimate - float(np.quantile(t, alpha / 2)) * se
    return BootstrapCI(estimate, lower, upper, scheme)
