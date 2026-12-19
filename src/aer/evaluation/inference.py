"""Date-block sign-flip and permutation tests, design effects and wild cluster bootstrap for evaluation contract v17."""

import itertools
import math
from collections.abc import Callable, Iterable
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

Stat = Callable[[Any, Any], float]

WEBB_THRESHOLD = 12
MIN_BLOCKS = 6
_WEBB_VALUES = np.sqrt(np.array([0.5, 1.0, 1.5]))
_WEBB_WEIGHTS = np.concatenate([-_WEBB_VALUES, _WEBB_VALUES])


def _as_bool(x: ArrayLike) -> NDArray[np.bool_]:
    return np.asarray(x) > 0


def _require_finite(x: ArrayLike, name: str) -> None:
    if not np.all(np.isfinite(np.asarray(x, dtype=float))):
        raise ValueError(f"{name} contains a non-finite value")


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


def pt_scores(pred: ArrayLike, actual: ArrayLike) -> NDArray[np.float64]:
    """Per-row Pesaran-Timmermann score 2 * (u - p) * (y - a).

    u and y are the up call and the up outcome as 0 or 1, p and a their shares over all rows passed in. Pesaran and
    Timmermann (1992), Journal of Business and Economic Statistics 10(4); the pooled mean is twice the covariance of
    call and outcome.
    """
    u, y = _as_bool(pred).astype(float), _as_bool(actual).astype(float)
    if u.size != y.size:
        raise ValueError("pred and actual must have the same length")
    if u.size == 0:
        raise ValueError("no rows")
    return 2.0 * (u - u.mean()) * (y - y.mean())


def _pt_scores_grouped(pred: ArrayLike, actual: ArrayLike, group_id: ArrayLike, name: str) -> NDArray[np.float64]:
    pt_scores(pred, actual)
    u, y, codes = _as_bool(pred).astype(float), _as_bool(actual).astype(float), _codes(group_id)
    if codes.size != u.size:
        raise ValueError(f"pred and {name} must have the same length")
    sizes = np.bincount(codes)
    p_g, a_g = np.bincount(codes, weights=u) / sizes, np.bincount(codes, weights=y) / sizes
    return 2.0 * (u - p_g[codes]) * (y - a_g[codes])


def pt_scores_within(pred: ArrayLike, actual: ArrayLike, block_id: ArrayLike) -> NDArray[np.float64]:
    """Contract v13 within-block score, kept for power-sim v4: 2 * (u - p_b) * (y - a_b), p_b, a_b block up shares.

    A block where u or y is constant scores 0 on every row, since one factor is then 0.
    """
    return _pt_scores_grouped(pred, actual, block_id, "block_id")


def pt_scores_by_date(pred: ArrayLike, actual: ArrayLike, date_id: ArrayLike) -> NDArray[np.float64]:
    """Row 1 of contract v17: 2 * (u - p_d) * (y - a_d), p_d and a_d the up shares on the row's brief date.

    A date where u or y is constant, or with a single row, scores 0 on every row. Market timing common to all names
    on a date is centred out; row 1d reports it.
    """
    return _pt_scores_grouped(pred, actual, date_id, "date_id")


def block_means(values: ArrayLike, block_id: ArrayLike) -> NDArray[np.float64]:
    """Mean of values in each block, blocks in sorted id order."""
    x, codes = np.asarray(values, dtype=float), _codes(block_id)
    if x.size != codes.size:
        raise ValueError("values and block_id must have the same length")
    _require_finite(x, "values")
    return np.bincount(codes, weights=x) / np.bincount(codes)


def block_mcc(pred: ArrayLike, actual: ArrayLike, block_id: ArrayLike) -> tuple[NDArray[np.float64], int]:
    """MCC of each block, blocks in sorted id order, and the number of degenerate blocks.

    A block where pred or actual takes one value scores 0.0 and is counted. Descriptive only; biased under
    overlapping labels (power-sim-v2).
    """
    p, a, codes = _as_bool(pred), _as_bool(actual), _codes(block_id)
    if not p.size == a.size == codes.size:
        raise ValueError("pred, actual and block_id must have the same length")
    scores = np.zeros(int(codes.max()) + 1)
    degenerate = 0
    for b in range(scores.size):
        rows = codes == b
        if np.unique(p[rows]).size < 2 or np.unique(a[rows]).size < 2:
            degenerate += 1
        else:
            scores[b] = mcc(p[rows], a[rows])
    return scores, degenerate


def block_balanced_accuracy(pred: ArrayLike, actual: ArrayLike, block_id: ArrayLike) -> tuple[NDArray[np.float64], int]:
    """Balanced accuracy of each block, and the number of blocks dropped.

    A block where actual takes one value has no balanced accuracy; it is dropped and counted. Descriptive only;
    biased under overlapping labels (power-sim-v2).
    """
    p, a, codes = _as_bool(pred), _as_bool(actual), _codes(block_id)
    if not p.size == a.size == codes.size:
        raise ValueError("pred, actual and block_id must have the same length")
    scores: list[float] = []
    dropped = 0
    for b in range(int(codes.max()) + 1):
        rows = codes == b
        pb, ab = p[rows], a[rows]
        if ab.all() or not ab.any():
            dropped += 1
        else:
            scores.append(0.5 * (float(np.mean(pb[ab])) + float(np.mean(~pb[~ab]))))
    return np.array(scores), dropped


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


def sign_flip_test_on_estimates(
    estimates: ArrayLike,
    null: float,
    n_flip: int,
    rng: np.random.Generator,
    exact_max_blocks: int = 12,
) -> tuple[float, float]:
    """Studentised sign-flip randomisation test of mean(estimates) = null; Canay, Romano and Shaikh (2017), Econometrica 85(3).

    Fewer than MIN_BLOCKS estimates raise ValueError. Zero spread is allowed: all-zero estimates give (0.0, 1.0)
    and k equal non-zero estimates give an infinite statistic and p = 2 / 2**k.
    """
    e = np.asarray(estimates, dtype=float)
    _require_finite(e, "estimates")
    _require_finite(null, "null")
    k = e.size
    if k < MIN_BLOCKS:
        raise ValueError(f"not testable: fewer than {MIN_BLOCKS} blocks")
    e = e - null
    observed = float(_studentised_mean(e))
    if k <= exact_max_blocks:
        signs = np.array(list(itertools.product((1.0, -1.0), repeat=k)))
        extreme = np.abs(_studentised_mean(signs * e)) >= abs(observed) * (1 - 1e-12)
        return observed, float(extreme.mean())
    if n_flip < 1:
        raise ValueError("n_flip must be at least 1")
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_flip, k))
    count = int(np.sum(np.abs(_studentised_mean(signs * e)) >= abs(observed) * (1 - 1e-12)))
    return observed, (1 + count) / (1 + n_flip)


def block_sign_flip_test(
    score: ArrayLike,
    block_id: ArrayLike,
    null: float,
    n_flip: int,
    rng: np.random.Generator,
    exact_max_blocks: int = 12,
) -> tuple[float, float]:
    """Sign-flip test over block means of a row score; see sign_flip_test_on_estimates."""
    x = np.asarray(score, dtype=float) - null
    codes = _codes(block_id)
    k = int(codes.max()) + 1
    estimates = np.bincount(codes, weights=x, minlength=k) / np.bincount(codes, minlength=k)
    return sign_flip_test_on_estimates(estimates, 0.0, n_flip, rng, exact_max_blocks)


def cluster_design_effect(values: ArrayLike, cluster: ArrayLike) -> float:
    """Variance of the mean with clusters over its variance if every row were independent; formula only."""
    c = np.asarray(values, dtype=float)
    _require_finite(c, "values")
    n = c.size
    if n == 0:
        raise ValueError("no rows")
    m = float(c.mean())
    variance = float(np.mean((c - m) ** 2))
    if variance <= 0.0:
        raise ValueError("zero variance leaves the design effect undefined")
    cluster_sums = np.bincount(_codes(cluster), weights=c - m)
    return float(np.sum(cluster_sums**2)) / n**2 / (variance / n)


BLINDED_MIN_BLOCKS = 20
BLINDED_FLOOR = 2.0


def blinded_design_effect(actual: ArrayLike, block_id: ArrayLike) -> float:
    """The larger of 2 and the CR0 design effect of y - a clustered by block; no call used.

    Contract v17 does not use it for the stopping rule (R8 F1: it measures the common movement that the date-centred
    score removes). It is kept as a descriptive.

    a is the share of up outcomes over all rows passed in, so a block-level trend in the outcome survives the centring
    and lifts the result above the floor. Centring within each block would zero every cluster sum and return 2 always.
    """
    y, codes = _as_bool(actual).astype(float), _codes(block_id)
    if codes.size != y.size:
        raise ValueError("actual and block_id must have the same length")
    if np.unique(codes).size < BLINDED_MIN_BLOCKS:
        raise ValueError(f"fewer than {BLINDED_MIN_BLOCKS} blocks")
    return max(BLINDED_FLOOR, cluster_design_effect(y - y.mean(), codes))


def design_effect(correct: ArrayLike, date_id: ArrayLike) -> float:
    c = np.asarray(correct, dtype=float)
    _require_finite(c, "correct")
    if c.size == 0:
        raise ValueError("no rows")
    p = float(c.mean())
    if p <= 0.0 or p >= 1.0:
        raise ValueError(f"hit rate {p} leaves the variance undefined")
    return cluster_design_effect(c, date_id)


class BootstrapCI(NamedTuple):
    estimate: float
    lower: float
    upper: float
    weights: str
    degenerate: int = 0


def _cr1_se(cluster_sums: NDArray[np.float64], n: int) -> NDArray[np.float64]:
    g = cluster_sums.shape[-1]
    return np.sqrt(g / (g - 1) * np.sum(cluster_sums**2, axis=-1)) / n


def _ci_given_weights(
    x: NDArray[np.float64], cluster: ArrayLike, w: NDArray[np.float64], scheme: str, level: float = 0.95
) -> BootstrapCI:
    codes = _codes(cluster)
    g = int(codes.max()) + 1
    n = x.size
    estimate = float(x.mean())
    sizes = np.bincount(codes, minlength=g).astype(float)
    sums = np.bincount(codes, weights=x - estimate, minlength=g)
    se = float(_cr1_se(sums, n))
    shift = (w * sums).sum(axis=1) / n
    se_boot = _cr1_se(w * sums - np.outer(shift, sizes), n)
    t = np.divide(shift, se_boot, out=np.zeros_like(shift), where=se_boot > 0)
    alpha = 1.0 - level
    lower = estimate - float(np.quantile(t, 1 - alpha / 2)) * se
    upper = estimate - float(np.quantile(t, alpha / 2)) * se
    return BootstrapCI(estimate, lower, upper, scheme, int(np.sum(~(se_boot > 0))))


def wild_cluster_bootstrap_ci(
    d: ArrayLike, cluster: ArrayLike, n_boot: int, rng: np.random.Generator, level: float = 0.95
) -> BootstrapCI:
    """Bootstrap-t interval for mean(d); Cameron, Gelbach and Miller (2008), Webb (2023) for few clusters.

    Fewer than MIN_BLOCKS clusters or n_boot < 1 raise ValueError. `degenerate` counts draws whose bootstrap
    standard error is zero; those draws keep t = 0.
    """
    x = np.asarray(d, dtype=float)
    _require_finite(x, "d")
    g = int(_codes(cluster).max()) + 1
    if g < MIN_BLOCKS:
        raise ValueError(f"at least {MIN_BLOCKS} clusters are required")
    if n_boot < 1:
        raise ValueError("n_boot must be at least 1")
    if g < WEBB_THRESHOLD:
        scheme, w = "webb", rng.choice(_WEBB_WEIGHTS, size=(n_boot, g))
    else:
        scheme, w = "rademacher", rng.choice(np.array([-1.0, 1.0]), size=(n_boot, g))
    return _ci_given_weights(x, cluster, w, scheme, level)
