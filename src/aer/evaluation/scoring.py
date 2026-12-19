"""Scoring entry point for evaluation contract v17: the date-centred Pesaran-Timmermann score row and the hit-rate rows.

Rows (contract v17 numbering; score_with_sensitivity is the primary entry point, build_frame builds its input and
bound_template gives the section 5 bound template):
  1 primary: block means of the date-centred Pesaran-Timmermann score pt_scores_by_date, 2 (u - p_d)(y - a_d) with
    p_d and a_d the up shares of calls and outcomes on the row's brief date, sign-flipped against 0, with a wild
    cluster bootstrap interval of the mean and the design effect of the score, both clustered by block. Market timing
    common to all names on a date is not counted in row 1; row 1d reports it.
  1d descriptive: the fold-wide score's mean, the row-weighted mean of the row 1 score (within dates), their
    difference (between dates: timing and regime) and the number of dates on which every score is 0.
  2 exploratory: block hit rate against 0.5, reported with HIT_RATE_CAVEAT.
  7 exploratory, only with the columns ticker_return and spy_return: the call is correct when its direction matches
    the sign of ticker_return minus spy_return; an exact zero difference is excluded and counted, a missing return
    drops the row from row 7 only.
  8 secondary, only with the columns bench_momentum_up and bench_baserate_up (bool, or pandas boolean with NA for a
    missing benchmark, which drops the row from that benchmark only): per row, the call is correct minus the
    benchmark is correct; block means sign-flipped against 0, Holm across the two benchmarks.
Descriptive figures carry no p-values.

Blocks are NYSE-session blocks of config.block_length_sessions; a block with fewer rows than a quarter of the median
block merges into the previous block, and a run of such blocks at the start merges into the first block that is not
small.

One random stream per row comes from SeedSequence(config.seed).spawn(6), in this fixed order: row 1 test, row 1
bootstrap, row 2, row 7, row 8 momentum, row 8 base rate. A new row appends a stream and moves no earlier result.
A stage draws only when it samples (more than exact_max_blocks blocks for the sign-flip rows, always for the
bootstrap), and a row that is not testable draws nothing.
"""

import bisect
import math
from dataclasses import dataclass, replace
from datetime import date, datetime
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

from aer.evaluation.inference import (
    BLINDED_MIN_BLOCKS,
    MIN_BLOCKS,
    block_means,
    cluster_design_effect,
    mcc,
    pt_scores,
    pt_scores_by_date,
    sign_flip_test_on_estimates,
    wild_cluster_bootstrap_ci,
)
from aer.utils.trading_calendar import add_trading_days, is_trading_day, trading_days_between

NOT_TESTABLE = "not testable"
TESTED = "tested"
REQUIRED_COLUMNS = ("brief_date", "ticker", "pred_up", "actual_up")
MARKET_COLUMNS = ("ticker_return", "spy_return")
BENCHMARK_COLUMNS = ("bench_momentum_up", "bench_baserate_up")
MERGE_FRACTION = 0.25
N_STREAMS = 6
HIT_RATE_CAVEAT = (
    "Exploratory. A caller who predicts up more often in a rising market can pass this test without skill."
)


@dataclass(frozen=True)
class ScoringConfig:
    block_length_sessions: int = 20
    sensitivity_block_lengths: tuple[int, ...] = (10, 5)
    block_anchor: date = date(2025, 1, 2)
    min_blocks: int = MIN_BLOCKS
    n_flip: int = 9999
    n_boot: int = 9999
    exact_max_blocks: int = 12
    seed: int = 20261218
    alpha: float = 0.05

    def __post_init__(self) -> None:
        if self.min_blocks < MIN_BLOCKS:
            raise ValueError(f"min_blocks cannot be below {MIN_BLOCKS}")
        if self.block_length_sessions < 1:
            raise ValueError("block_length_sessions must be at least 1")


@dataclass(frozen=True)
class RowResult:
    """degenerate counts row 7 zero differences; missing counts rows without a return or benchmark (rows 7, 8)."""

    status: str
    estimate: float | None
    statistic: float | None
    p_value: float | None
    p_holm: float | None
    k: int
    degenerate: int
    missing: int = 0


@dataclass(frozen=True)
class Descriptives:
    pooled_mcc: float
    pooled_balanced_accuracy: float | None
    hit_rate: float
    always_up_hit_rate: float
    always_down_hit_rate: float
    chance_hit_rate: float
    pred_up_share: float
    actual_up_share: float
    n_pred_up: int
    n_actual_up: int
    leave_one_block_out: tuple[float, ...]
    fold_wide_pt_mean: float
    within_date_pt_mean: float
    between_date_pt_mean: float
    zero_score_date_count: int
    zero_score_row_count: int
    attenuation_factor: float


@dataclass(frozen=True)
class ScoreResult:
    block_length: int
    n_rows: int
    blocks: int
    small_blocks: int
    pt: RowResult
    hit: RowResult
    hit_caveat: str
    market_hit: RowResult | None
    momentum: RowResult | None
    base_rate: RowResult | None
    ci_status: str
    ci_lower: float | None
    ci_upper: float | None
    ci_weights: str | None
    ci_degenerate: int
    design_effect: float | None
    descriptive: Descriptives


def _as_date(d: object) -> date:
    return d.date() if isinstance(d, datetime) else d  # type: ignore[return-value]


def assign_blocks(brief_dates: object, config: ScoringConfig) -> np.ndarray:
    """Block of each date: NYSE sessions since block_anchor, integer-divided by the block length."""
    dates = [_as_date(d) for d in brief_dates]  # type: ignore[attr-defined]
    cache: dict[date, int] = {}
    for d in set(dates):
        if not is_trading_day(d):
            raise ValueError(f"{d} is not an NYSE session")
        if d < config.block_anchor:
            raise ValueError(f"{d} is before the block anchor {config.block_anchor}")
        cache[d] = trading_days_between(config.block_anchor, d) // config.block_length_sessions
    return np.array([cache[d] for d in dates], dtype=np.intp)


def merge_small_blocks(block: np.ndarray) -> tuple[np.ndarray, int]:
    """Merge each block under a quarter of the median block's rows into the previous block.

    A run of small blocks at the start merges into the first block that is not small. Sizes are read before any
    merge. Returns the new block ids and the number of small blocks, each of which is merged away.
    """
    ids, sizes = np.unique(block, return_counts=True)
    small = sizes < MERGE_FRACTION * float(np.median(sizes))
    if ids.size < 2 or not small.any():
        return block, 0
    first = int(np.argmin(small))
    label = ids.copy()
    label[:first] = ids[first]
    for i in range(first + 1, ids.size):
        if small[i]:
            label[i] = label[i - 1]
    return label[np.searchsorted(ids, block)], int(small.sum())


def _row(
    estimates: np.ndarray,
    excluded: int,
    null: float,
    config: ScoringConfig,
    rng: np.random.Generator,
    missing: int = 0,
) -> RowResult:
    k = int(estimates.size)
    if k < config.min_blocks:
        return RowResult(NOT_TESTABLE, None, None, None, None, k, excluded, missing)
    statistic, p = sign_flip_test_on_estimates(estimates, null, config.n_flip, rng, config.exact_max_blocks)
    return RowResult(TESTED, float(estimates.mean()), statistic, p, None, k, excluded, missing)


def _holm(rows: tuple[RowResult, RowResult]) -> tuple[RowResult, RowResult]:
    """Holm over two rows; a row that is not testable counts as p = 1 and gets no adjusted value."""
    p = [1.0 if r.p_value is None else r.p_value for r in rows]
    first = int(np.argmin(p))
    adjusted = {first: min(1.0, 2 * p[first])}
    adjusted[1 - first] = min(1.0, max(adjusted[first], p[1 - first]))
    return tuple(  # type: ignore[return-value]
        r if r.p_value is None else replace(r, p_holm=adjusted[i]) for i, r in enumerate(rows)
    )


def _balanced_accuracy(pred: np.ndarray, actual: np.ndarray) -> float | None:
    if actual.all() or not actual.any():
        return None
    return 0.5 * (float(pred[actual].mean()) + float((~pred[~actual]).mean()))


def _descriptives(
    pred: np.ndarray, actual: np.ndarray, pt: np.ndarray, block: np.ndarray, date: np.ndarray
) -> Descriptives:
    means = block_means(pt, block)
    k = means.size
    loo = tuple(float((means.sum() - m) / (k - 1)) for m in means) if k > 1 else ()
    p, a = float(pred.mean()), float(actual.mean())
    fold_wide, within = float(pt_scores(pred, actual).mean()), float(pt.mean())
    codes = pd.factorize(date)[0]
    per_date = np.bincount(codes)
    zero = np.bincount(codes, weights=(pt != 0.0).astype(float)) == 0
    return Descriptives(
        pooled_mcc=mcc(pred, actual),
        pooled_balanced_accuracy=_balanced_accuracy(pred, actual),
        hit_rate=float((pred == actual).mean()),
        always_up_hit_rate=a,
        always_down_hit_rate=1.0 - a,
        chance_hit_rate=p * a + (1 - p) * (1 - a),
        pred_up_share=p,
        actual_up_share=a,
        n_pred_up=int(pred.sum()),
        n_actual_up=int(actual.sum()),
        leave_one_block_out=loo,
        fold_wide_pt_mean=fold_wide,
        within_date_pt_mean=within,
        between_date_pt_mean=fold_wide - within,
        zero_score_date_count=int(zero.sum()),
        zero_score_row_count=int(per_date[zero].sum()),
        attenuation_factor=float((per_date - 1).sum() / pt.size),
    )


def _optional(rows: pd.DataFrame, names: tuple[str, ...]) -> bool:
    present = [c for c in names if c in rows.columns]
    if present and len(present) != len(names):
        raise ValueError(f"{list(names)} must be given together")
    return bool(present)


def _validated(rows: pd.DataFrame) -> tuple[bool, bool]:
    missing = [c for c in REQUIRED_COLUMNS if c not in rows.columns]
    if missing:
        raise ValueError(f"missing columns {missing}")
    if rows.empty:
        raise ValueError("no rows")
    stamps = pd.to_datetime(rows["brief_date"])
    if (stamps != stamps.dt.normalize()).any():
        raise ValueError("brief_date must be a date or a midnight timestamp, found a time of day")
    has_market, has_bench = _optional(rows, MARKET_COLUMNS), _optional(rows, BENCHMARK_COLUMNS)
    if rows[list(REQUIRED_COLUMNS)].isna().any().any():
        raise ValueError("null values in the scoring columns")
    for name in ("pred_up", "actual_up"):
        if rows[name].dtype != bool:
            raise ValueError(f"{name} must be bool")
    for name in BENCHMARK_COLUMNS if has_bench else ():
        if rows[name].dtype != bool and not isinstance(rows[name].dtype, pd.BooleanDtype):
            raise ValueError(f"{name} must be bool or pandas boolean")
    return has_market, has_bench


def _masked_row(
    values: np.ndarray,
    present: np.ndarray,
    block: np.ndarray,
    null: float,
    config: ScoringConfig,
    rng: np.random.Generator,
) -> RowResult:
    means = block_means(values[present], block[present]) if present.any() else np.empty(0)
    return _row(means, 0, null, config, rng, int((~present).sum()))


def score(rows: pd.DataFrame, config: ScoringConfig = ScoringConfig(), block_length: int | None = None) -> ScoreResult:
    """Rows 1, 2, 7 and 8 with the descriptive figures; see the module docstring.

    block_length overrides config.block_length_sessions for the sensitivity runs. The optional columns come in
    pairs: ticker_return with spy_return (row 7), bench_momentum_up with bench_baserate_up (row 8). Their missing
    values set the row 7 and row 8 masks and never change rows 1 and 2.
    """
    has_market, has_bench = _validated(rows)
    if block_length is not None:
        config = replace(config, block_length_sessions=block_length)
    block, small = merge_small_blocks(assign_blocks(rows["brief_date"], config))
    pred, actual = rows["pred_up"].to_numpy(), rows["actual_up"].to_numpy()
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence(config.seed).spawn(N_STREAMS)]
    test1, boot1, rng2, rng7, rng8m, rng8b = streams

    pt = pt_scores_by_date(pred, actual, rows["brief_date"])
    correct = pred == actual
    pt_row = _row(block_means(pt, block), 0, 0.0, config, test1)
    hit_row = _row(block_means(correct.astype(float), block), 0, 0.5, config, rng2)

    market_row = None
    if has_market:
        diff = rows["ticker_return"].to_numpy(dtype=float) - rows["spy_return"].to_numpy(dtype=float)
        present = np.isfinite(diff)
        keep = present & (diff != 0.0)
        hit7 = (pred == (diff > 0.0))[keep].astype(float)
        market_row = _row(
            block_means(hit7, block[keep]) if keep.any() else np.empty(0),
            int((present & (diff == 0.0)).sum()),
            0.5,
            config,
            rng7,
            int((~present).sum()),
        )

    momentum_row = base_rate_row = None
    if has_bench:
        gain, present = {}, {}
        for name in BENCHMARK_COLUMNS:
            column = rows[name].astype("boolean")
            present[name] = column.notna().to_numpy()
            bench = column.fillna(False).to_numpy(dtype=bool)
            gain[name] = correct.astype(float) - (bench == actual).astype(float)
        momentum_row = _masked_row(gain["bench_momentum_up"], present["bench_momentum_up"], block, 0.0, config, rng8m)
        base_rate_row = _masked_row(gain["bench_baserate_up"], present["bench_baserate_up"], block, 0.0, config, rng8b)
        momentum_row, base_rate_row = _holm((momentum_row, base_rate_row))

    n_blocks = int(np.unique(block).size)
    ci_lower = ci_upper = ci_weights = None
    ci_degenerate = 0
    ci_status = NOT_TESTABLE
    if n_blocks >= config.min_blocks:
        ci = wild_cluster_bootstrap_ci(pt, block, config.n_boot, boot1, 1 - config.alpha)
        ci_status, ci_lower, ci_upper, ci_weights, ci_degenerate = TESTED, ci.lower, ci.upper, ci.weights, ci.degenerate
    try:
        de: float | None = cluster_design_effect(pt, block)
    except ValueError:
        de = None
    return ScoreResult(
        config.block_length_sessions,
        int(len(rows)),
        n_blocks,
        small,
        pt_row,
        hit_row,
        HIT_RATE_CAVEAT,
        market_row,
        momentum_row,
        base_rate_row,
        ci_status,
        ci_lower,
        ci_upper,
        ci_weights,
        ci_degenerate,
        de,
        _descriptives(pred, actual, pt, block, rows["brief_date"].to_numpy()),
    )


def _not_testable(row: RowResult | None) -> RowResult | None:
    return None if row is None else RowResult(NOT_TESTABLE, None, None, None, None, row.k, row.degenerate, row.missing)


def score_with_sensitivity(rows: pd.DataFrame, config: ScoringConfig = ScoringConfig()) -> dict[int, ScoreResult]:
    """The primary block length and each sensitivity block length; all inference is withheld when row 1 is not testable."""
    primary = score(rows, config)
    out = {config.block_length_sessions: primary}
    for length in config.sensitivity_block_lengths:
        result = score(rows, config, block_length=length)
        if primary.pt.status != TESTED:
            result = replace(
                result,
                pt=_not_testable(result.pt),  # type: ignore[arg-type]
                hit=_not_testable(result.hit),  # type: ignore[arg-type]
                market_hit=_not_testable(result.market_hit),
                momentum=_not_testable(result.momentum),
                base_rate=_not_testable(result.base_rate),
                ci_status=NOT_TESTABLE,
                ci_lower=None,
                ci_upper=None,
                ci_weights=None,
            )
        out[length] = result
    return out


BOUND_DESIGN_EFFECTS = (1.0, 2.0, 5.0, 10.0)
Z_TWO_SIDED = 1.96
Z_ONE_SIDED = 1.645
BOUND_EDGE = 0.05


@dataclass(frozen=True)
class Bound:
    """One line of the section 5 bound template; row 1 means above row1_upper are ruled out at 95 percent at D."""

    design_effect: float
    n: int
    row1_mean: float
    row1_lower: float
    row1_upper: float
    hit_rate: float
    hit_lower: float
    hit_upper: float
    power: float


def _wilson(rate: float, n: float) -> tuple[float, float]:
    z2 = Z_TWO_SIDED**2
    centre = (rate + z2 / (2 * n)) / (1 + z2 / n)
    half = Z_TWO_SIDED * math.sqrt(rate * (1 - rate) / n + z2 / (4 * n**2)) / (1 + z2 / n)
    return centre - half, centre + half


def bound_template(rows: pd.DataFrame, config: ScoringConfig = ScoringConfig()) -> tuple[Bound, ...]:
    """Contract v17 section 5, for D in BOUND_DESIGN_EFFECTS and n the rows passed in (the fold's eligible calls).

    Row 1: m +/- 1.96 sqrt(D s^2 / n), s^2 the ddof 1 variance of the date-centred row 1 score.
    Row 2: the hit rate with a Wilson 95 percent interval at n / D. Power: one-sided at 0.05 for a 5-point hit-rate
    excess at n / D, Phi(0.05 / sqrt(0.25 / (n / D)) - 1.645).
    """
    _validated(rows)
    if len(rows) < 2:
        raise ValueError("the bound template needs at least two rows")
    pred, actual = rows["pred_up"].to_numpy(), rows["actual_up"].to_numpy()
    pt = pt_scores_by_date(pred, actual, rows["brief_date"])
    n, mean, variance = int(pt.size), float(pt.mean()), float(pt.var(ddof=1))
    hit = float((pred == actual).mean())
    out = []
    for d in BOUND_DESIGN_EFFECTS:
        half = Z_TWO_SIDED * math.sqrt(d * variance / n)
        lower, upper = _wilson(hit, n / d)
        power = NormalDist().cdf(BOUND_EDGE / math.sqrt(0.25 / (n / d)) - Z_ONE_SIDED)
        out.append(Bound(d, n, mean, mean - half, mean + half, hit, lower, upper, power))
    return tuple(out)


FOLDS = ("development", "m9")
STORE_COLUMNS = ("ticker", "brief_date", "resolution_date", "recommendation", "resolution_status", "created_at")
PRICE_COLUMNS = ("ticker", "date", "adj_close")
CALL_UP = {"BUY": True, "SELL": False, "AVOID": False}
HORIZON_SESSIONS = 5
MOMENTUM_SESSIONS = 5
BASE_RATE_MIN_POOL = 20
BENCHMARK_TICKER = "SPY"


def _day(value: str | date) -> date:
    return value if isinstance(value, date) and not isinstance(value, datetime) else pd.Timestamp(value).date()


def build_frame(
    store_rows: pd.DataFrame, prices: pd.DataFrame, boundary: float, fold: str
) -> tuple[pd.DataFrame, dict[str, int]]:
    """The scoring frame of one fold under contract v17 section 1 and rows 7 and 8, with a count per rule.

    store_rows holds agent_eval rows from both folds; only STORE_COLUMNS are read, never an outcome column. The
    development fold is created_at below boundary, the M9 fold the rest. A row is eligible when its brief_date is
    an NYSE session, its resolution_date is exactly 5 sessions later, its ticker-session is not duplicated anywhere
    in store_rows, its status is RESOLVED and both closes are finite in prices. The rule counts are independent (a
    row failing two rules is counted under both). actual_up is a return above zero on the prices file's closes.
    Rows 7 and 8 carry NA where their input is missing: spy_return without both SPY closes, bench_momentum_up
    without the close 5 sessions before the brief, bench_baserate_up with fewer than 20 rows in the ticker's pool
    (its eligible rows over both folds with resolution_date strictly before the brief date; up when more than half
    are up).
    """
    if fold not in FOLDS:
        raise ValueError(f"fold must be one of {FOLDS}")
    for frame, names in ((store_rows, STORE_COLUMNS), (prices, PRICE_COLUMNS)):
        absent = [c for c in names if c not in frame.columns]
        if absent:
            raise ValueError(f"missing columns {absent}")
    rows = store_rows.loc[:, list(STORE_COLUMNS)].reset_index(drop=True)
    tickers = rows["ticker"].astype(str).tolist()
    brief = [_day(d) for d in rows["brief_date"]]
    resolution = [_day(d) for d in rows["resolution_date"]]
    close = {
        (str(t), _day(d)): float(c)
        for t, d, c in prices.loc[:, list(PRICE_COLUMNS)].itertuples(index=False)
        if c is not None and math.isfinite(float(c))
    }

    def ratio(ticker: str, start: date, end: date) -> float:
        first, last = close.get((ticker, start)), close.get((ticker, end))
        return math.nan if first is None or last is None else last / first - 1

    session = np.array([is_trading_day(d) for d in brief])
    five = np.array([s and r == add_trading_days(b, HORIZON_SESSIONS) for s, b, r in zip(session, brief, resolution)])
    duplicate = pd.DataFrame({"t": tickers, "b": brief}).duplicated(keep=False).to_numpy()
    status = rows["resolution_status"].astype(str).to_numpy()
    returns = np.array([ratio(t, b, r) for t, b, r in zip(tickers, brief, resolution)])
    has_close = np.isfinite(returns)
    eligible = session & five & ~duplicate & (status == "RESOLVED") & has_close
    actual_up = returns > 0.0

    pools: dict[str, tuple[list[date], np.ndarray]] = {}
    for ticker in set(tickers):
        members = [i for i in np.flatnonzero(eligible) if tickers[i] == ticker]
        members.sort(key=lambda i: resolution[i])
        ups = np.concatenate([[0], np.cumsum([actual_up[i] for i in members])])
        pools[ticker] = ([resolution[i] for i in members], ups)

    created = rows["created_at"].to_numpy(dtype=float)
    in_fold = created < boundary if fold == "development" else created >= boundary
    called = np.array([r in CALL_UP for r in rows["recommendation"]])
    keep = np.flatnonzero(in_fold & eligible & called)
    records = []
    for i in keep:
        t, b = tickers[i], brief[i]
        past = close.get((t, add_trading_days(b, -MOMENTUM_SESSIONS)))
        dates, ups = pools[t]
        pool = bisect.bisect_left(dates, b)
        records.append(
            {
                "brief_date": b,
                "ticker": t,
                "pred_up": CALL_UP[rows["recommendation"][i]],
                "actual_up": bool(actual_up[i]),
                "ticker_return": float(returns[i]),
                "spy_return": ratio(BENCHMARK_TICKER, b, resolution[i]),
                "bench_momentum_up": pd.NA if past is None else close[(t, b)] > past,
                "bench_baserate_up": pd.NA if pool < BASE_RATE_MIN_POOL else bool(ups[pool] > pool / 2),
            }
        )
    columns = ["brief_date", "ticker", "pred_up", "actual_up", "ticker_return", "spy_return", *BENCHMARK_COLUMNS]
    frame = pd.DataFrame.from_records(records, columns=columns).astype(
        {"pred_up": bool, "actual_up": bool, "bench_momentum_up": "boolean", "bench_baserate_up": "boolean"}
    )
    counts = {
        "rows": int(in_fold.sum()),
        "non_session_brief_date": int((in_fold & ~session).sum()),
        "resolution_not_5_sessions": int((in_fold & ~five).sum()),
        "duplicate_rows": int((in_fold & duplicate).sum()),
        "pending": int((in_fold & (status == "PENDING")).sum()),
        "unresolvable": int((in_fold & (status == "UNRESOLVABLE")).sum()),
        "missing_close": int((in_fold & ~has_close).sum()),
        "eligible": int((in_fold & eligible).sum()),
        "hold_or_other": int((in_fold & eligible & ~called).sum()),
        "scored": int(keep.size),
        "row7_missing_spy": int(frame["spy_return"].isna().sum()),
        "row8_momentum_missing": int(frame["bench_momentum_up"].isna().sum()),
        "row8_base_rate_small_pool": int(frame["bench_baserate_up"].isna().sum()),
    }
    return frame, counts


LATER_STUDY_BLOCK_LENGTH = 20
LATER_STUDY_TARGET_POWER = 0.80
LATER_STUDY_MIN_ROWS = 783
LATER_STUDY_DESIGN_EFFECT = 3.0


def later_study_min_rows() -> int:
    return math.ceil(LATER_STUDY_MIN_ROWS * LATER_STUDY_DESIGN_EFFECT)


def later_study_block_count(
    power_csv: str | Path, calls_per_date: float, column: str = "pt_date_signflip_reject_rate"
) -> float:
    """Contract v17 section 1: K, the smallest dates / 20 whose simulated rejection rate in column reaches 0.80.

    Uses process overlap5, p_true 0.55 and block_length 20, at the calls_per_date cell nearest the argument (a tie goes
    to the smaller cell). When no date count reaches 0.80, K is twice the largest dates / 20.
    """
    cells = pd.read_csv(power_csv, encoding="utf-8")
    cells = cells[(cells["process"] == "overlap5") & (cells["p_true"] == 0.55) & (cells["block_length"] == 20)]
    if cells.empty:
        raise ValueError("no overlap5 cell at p_true 0.55 and block_length 20")
    available = np.sort(cells["calls_per_date"].unique())
    nearest = min(available, key=lambda c: (abs(c - calls_per_date), c))
    cells = cells[cells["calls_per_date"] == nearest].sort_values("dates")
    reached = cells[cells[column] >= LATER_STUDY_TARGET_POWER]
    if reached.empty:
        return 2.0 * float(cells["dates"].max()) / LATER_STUDY_BLOCK_LENGTH
    return float(reached["dates"].iloc[0]) / LATER_STUDY_BLOCK_LENGTH


def later_study_ready(n_rows: int, n_blocks: int, design_effect: float, k_blocks: float) -> bool:
    """Contract v17 section 1: read only at the later of the row rule and the block-count rule.

    Contract v17 binds design_effect to LATER_STUDY_DESIGN_EFFECT (3, n at least 2,349);
    the argument stays so a test can vary it.
    """
    return n_blocks >= BLINDED_MIN_BLOCKS and n_rows >= LATER_STUDY_MIN_ROWS * design_effect and n_blocks >= k_blocks
