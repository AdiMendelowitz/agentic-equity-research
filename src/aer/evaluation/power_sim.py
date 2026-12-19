"""Seeded power simulation for the date-block tests of evaluation contract v13; python -m aer.evaluation.power_sim."""

import argparse
import csv
import hashlib
import itertools
import math
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
import scipy

from aer.evaluation.inference import (
    block_balanced_accuracy,
    block_mcc,
    block_means,
    block_permutation_test,
    block_sign_flip_test,
    design_effect,
    mcc,
    pesaran_timmermann,
    pt_scores,
    pt_scores_by_date,
    pt_scores_within,
    sign_flip_test_on_estimates,
    wild_cluster_bootstrap_ci,
)

MARKET_ICC = 0.2
ALPHA = 0.05
SKIP_REASON = "de above calls per date"
COLUMNS = [
    "cell_index",
    "status",
    "reason",
    "dates",
    "calls_per_date",
    "n",
    "target_design_effect",
    "p_true",
    "block_length",
    "market_icc",
    "reps",
    "perms",
    "boot",
    "seed",
    "mcc_reject_rate",
    "pt_reject_rate",
    "signflip_reject_rate",
    "de_estimate_mean",
    "de_estimate_sd",
    "boot_coverage_block",
    "boot_weights_block",
    "boot_coverage_ticker",
    "boot_weights_ticker",
]
GRIDS: dict[str, dict[str, tuple[float, ...]]] = {
    "full": {
        "dates": (60, 240),
        "calls": (8, 32),
        "de": (1, 2, 5, 10, 20, 30),
        "p": (0.50, 0.55),
        "block": (5, 3, 10),
    },
    "smoke": {"dates": (30,), "calls": (6,), "de": (1, 2), "p": (0.50,), "block": (5,)},
}


@dataclass(frozen=True)
class Cell:
    index: int
    dates: int
    calls: int
    de: float
    p: float
    block_length: int


def build_grid(name: str) -> list[Cell]:
    g = GRIDS[name]
    combos = itertools.product(g["dates"], g["calls"], g["de"], g["p"], g["block"])
    return [Cell(i, int(d), int(m), float(de), float(p), int(b)) for i, (d, m, de, p, b) in enumerate(combos)]


def _beta_draw(rng: np.random.Generator, mean: float, icc: float, size: int) -> np.ndarray:
    if icc <= 0.0:
        return np.full(size, mean)
    if icc >= 1.0:
        return (rng.random(size) < mean).astype(float)
    total = (1.0 - icc) / icc
    return rng.beta(mean * total, (1.0 - mean) * total, size)


def generate(rng: np.random.Generator, cell: Cell) -> dict[str, np.ndarray]:
    rho = (cell.de - 1.0) / (cell.calls - 1.0) if cell.calls > 1 else 0.0
    up_rate = _beta_draw(rng, 0.5, MARKET_ICC, cell.dates)
    actual = rng.random((cell.dates, cell.calls)) < up_rate[:, None]
    hit_rate = _beta_draw(rng, cell.p, rho, cell.dates)
    correct = rng.random((cell.dates, cell.calls)) < hit_rate[:, None]
    date = np.repeat(np.arange(cell.dates), cell.calls)
    return {
        "actual": actual.ravel(),
        "correct": correct.ravel(),
        "pred": (actual == correct).ravel(),
        "date": date,
        "ticker": np.tile(np.arange(cell.calls), cell.dates),
        "block": date // cell.block_length,
        "offset": date % cell.block_length,
    }


def run_cell(cell: Cell, seed: int, reps: int, perms: int, boot: int) -> dict[str, Any]:
    row: dict[str, Any] = {
        "cell_index": cell.index,
        "status": "skipped",
        "reason": SKIP_REASON,
        "dates": cell.dates,
        "calls_per_date": cell.calls,
        "n": cell.dates * cell.calls,
        "target_design_effect": cell.de,
        "p_true": cell.p,
        "block_length": cell.block_length,
        "market_icc": MARKET_ICC,
        "reps": reps,
        "perms": perms,
        "boot": boot,
        "seed": seed,
    }
    if cell.de > cell.calls:
        return row
    rng = np.random.default_rng(np.random.SeedSequence([seed, cell.index]))
    mcc_p, pt_p, flip_p, de_hat = [], [], [], []
    covered: dict[str, list[bool]] = {"block": [], "ticker": []}
    scheme = {"block": "", "ticker": ""}
    for _ in range(reps):
        data = generate(rng, cell)
        args = (data["pred"], data["actual"], data["block"], data["ticker"], data["offset"], perms, rng)
        mcc_p.append(block_permutation_test(mcc, *args)[1])
        pt_p.append(block_permutation_test(pesaran_timmermann, *args)[1])
        try:
            flip_p.append(block_sign_flip_test(data["correct"], data["block"], 0.5, perms, rng)[1])
        except ValueError:
            flip_p.append(1.0)
        try:
            de_hat.append(design_effect(data["correct"], data["date"]))
        except ValueError:
            de_hat.append(float("nan"))
        for name in ("block", "ticker"):
            try:
                ci = wild_cluster_bootstrap_ci(data["correct"] - 0.5, data[name], boot, rng)
            except ValueError:
                continue
            scheme[name] = ci.weights
            covered[name].append(ci.lower <= cell.p - 0.5 <= ci.upper)
    valid = np.array(de_hat)[~np.isnan(de_hat)]
    row.update(
        status="computed",
        reason="",
        mcc_reject_rate=float(np.mean(np.array(mcc_p) <= ALPHA)),
        pt_reject_rate=float(np.mean(np.array(pt_p) <= ALPHA)),
        signflip_reject_rate=float(np.mean(np.array(flip_p) <= ALPHA)),
        de_estimate_mean=float(valid.mean()) if valid.size else float("nan"),
        de_estimate_sd=float(valid.std(ddof=1)) if valid.size > 1 else float("nan"),
        boot_coverage_block=float(np.mean(covered["block"])) if covered["block"] else float("nan"),
        boot_weights_block=scheme["block"],
        boot_coverage_ticker=float(np.mean(covered["ticker"])) if covered["ticker"] else float("nan"),
        boot_weights_ticker=scheme["ticker"],
    )
    return row


PROCESSES = ("date", "overlap5", "overlap5_ticker", "upleaning")
V2_GRIDS: dict[str, dict[str, tuple[Any, ...]]] = {
    "v2": {"dates": (120, 240), "calls": (8, 32), "p": (0.50, 0.55), "block": (3, 5, 10), "process": PROCESSES},
    "v2smoke": {"dates": (240,), "calls": (32,), "p": (0.55,), "block": (3,), "process": PROCESSES},
}
V2_COLUMNS = [
    "cell_index",
    "status",
    "process",
    "dates",
    "calls_per_date",
    "n",
    "p_true",
    "true_hit_rate",
    "block_length",
    "reps",
    "perms",
    "boot",
    "seed",
    "hit_signflip_reject_rate",
    "block_mcc_reject_rate",
    "block_balacc_reject_rate",
    "block_mcc_degenerate_mean",
    "block_balacc_dropped_mean",
    "boot_coverage_block",
    "de_date_mean",
    "de_block_mean",
    "de_realised",
]
V3_PROCESSES = ("date", "overlap5", "upleaning", "market_follow", "lean_skill", "overlap5_ticker")
V3_GRIDS: dict[str, dict[str, tuple[Any, ...]]] = {
    "v3": {"dates": (60, 120, 240), "calls": (8, 32), "p": (0.50, 0.55), "block": (5, 10, 20), "process": V3_PROCESSES},
    "v3time": {"dates": (240,), "calls": (32,), "p": (0.50,), "block": (10,), "process": ("overlap5",)},
}
V3_COLUMNS = [*V2_COLUMNS, "pt_signflip_reject_rate", "pt_boot_coverage"]
V4_PROCESSES = (*V3_PROCESSES, "regime")
V4_GRIDS: dict[str, dict[str, tuple[Any, ...]]] = {
    "v4": {"dates": (120, 240, 400, 800), "calls": (8, 32), "p": (0.50, 0.55), "block": (20,), "process": V4_PROCESSES},
    "v4time": {"dates": (800,), "calls": (32,), "p": (0.50,), "block": (20,), "process": ("overlap5",)},
}
V4_COLUMNS = [*V3_COLUMNS, "pt_within_signflip_reject_rate"]
V5_GRIDS: dict[str, dict[str, tuple[Any, ...]]] = {
    "v5": V4_GRIDS["v4"],
    "v5time": V4_GRIDS["v4time"],
}
V5_COLUMNS = [*V4_COLUMNS, "pt_date_signflip_reject_rate"]
V2_DE = 2.0
SHOCK_SD = 1.0
HORIZON = 5
TICKER_EFFECT_SD = 0.2
UP_LEAN = 0.7
UP_DRIFT = 0.33
DRIFT_PROCESSES = ("upleaning", "market_follow", "lean_skill")
FOLLOW_UP = 0.8
FOLLOW_DOWN = 0.4
NO_TRUE_SCORE = ("overlap5_ticker", "lean_skill", "regime")
REGIME_CALL_UP = (0.7, 0.3)
REGIME_MARKET_UP = (0.6, 0.4)


@dataclass(frozen=True)
class V2Cell:
    index: int
    dates: int
    calls: int
    p: float
    block_length: int
    process: str


def build_grid_v2(name: str) -> list[V2Cell]:
    g = {**V2_GRIDS, **V3_GRIDS, **V4_GRIDS, **V5_GRIDS}[name]
    combos = itertools.product(g["dates"], g["calls"], g["p"], g["block"], g["process"])
    return [V2Cell(i, int(d), int(m), float(p), int(b), str(pr)) for i, (d, m, p, b, pr) in enumerate(combos)]


def _window_sums(shocks: np.ndarray) -> np.ndarray:
    csum = np.cumsum(np.concatenate([np.zeros((1, shocks.shape[1])), shocks]), axis=0)
    return csum[HORIZON:] - csum[:-HORIZON]


def _normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _regime_drift() -> float:
    """Per-session drift that gives a 5-session label an up-probability of REGIME_MARKET_UP[0]."""
    return NormalDist().inv_cdf(REGIME_MARKET_UP[0]) * math.sqrt(HORIZON * 2 * SHOCK_SD**2) / HORIZON


def true_hit_rate(cell: V2Cell) -> float:
    up = _normal_cdf(HORIZON * UP_DRIFT / math.sqrt(HORIZON * 2 * SHOCK_SD**2))
    if cell.process == "regime":
        return REGIME_CALL_UP[0] * REGIME_MARKET_UP[0] + REGIME_CALL_UP[1] * REGIME_MARKET_UP[1]
    if cell.process == "upleaning":
        return UP_LEAN * up + (1.0 - UP_LEAN) * (1.0 - up)
    if cell.process == "market_follow":
        past_up = _normal_cdf(HORIZON * UP_DRIFT / math.sqrt(HORIZON * SHOCK_SD**2))
        call_up = FOLLOW_UP * past_up + FOLLOW_DOWN * (1.0 - past_up)
        return call_up * up + (1.0 - call_up) * (1.0 - up)
    if cell.process == "lean_skill":
        reads = 2.0 * (cell.p - 0.5)
        return reads + (1.0 - reads) * (UP_LEAN * up + (1.0 - UP_LEAN) * (1.0 - up))
    return cell.p


def generate_v2(rng: np.random.Generator, cell: V2Cell) -> dict[str, np.ndarray]:
    """Rows for one replication of a v2 process.

    The date process is the v1 generator at design effect V2_DE. The overlap processes label each ticker-date with the
    sign of the next 5 sessions' return (market shock plus ticker shock per session), so neighbouring dates share 4
    of 5 sessions. The caller reads the label with probability 2 (p - 0.5) and otherwise follows the sign of the
    previous 5 sessions' return, which is independent of the label and right half the time. overlap5_ticker gives
    each ticker a persistent skill shift of mean zero; a negative skill reads the opposite label. upleaning adds a
    positive drift to the labels and a caller with no skill who predicts up with probability UP_LEAN (p is ignored).
    market_follow has the same drift and a caller with no skill who predicts up with probability FOLLOW_UP when the
    past 5 sessions' market return is positive, else FOLLOW_DOWN (p is ignored). lean_skill has the same drift and a
    caller who reads the label with probability 2 (p - 0.5) and otherwise predicts up with probability UP_LEAN.
    regime has no skill (p is ignored): the caller predicts up with probability REGIME_CALL_UP[0] on the first half
    of the dates and REGIME_CALL_UP[1] on the second, and the market drift turns from positive to negative at the
    midpoint so that a label is up with probability REGIME_MARKET_UP[0], then REGIME_MARKET_UP[1] (dates whose
    window straddles the turn fall between the two).
    """
    if cell.process == "date":
        return generate(rng, Cell(cell.index, cell.dates, cell.calls, V2_DE, cell.p, cell.block_length))
    total = cell.dates + 2 * HORIZON - 1
    half = cell.dates // 2
    if cell.process == "regime":
        drift: Any = np.where(np.arange(total) - HORIZON < half, _regime_drift(), -_regime_drift())[:, None]
    else:
        drift = UP_DRIFT if cell.process in DRIFT_PROCESSES else 0.0
    market = rng.normal(drift, SHOCK_SD, (total, 1))
    sums = _window_sums(market + rng.normal(0.0, SHOCK_SD, (total, cell.calls)))
    view = sums[: cell.dates] > 0
    actual = sums[HORIZON : HORIZON + cell.dates] > 0
    if cell.process == "upleaning":
        pred = rng.random((cell.dates, cell.calls)) < UP_LEAN
    elif cell.process == "market_follow":
        past_up = _window_sums(market)[: cell.dates] > 0
        pred = rng.random((cell.dates, cell.calls)) < np.where(past_up, FOLLOW_UP, FOLLOW_DOWN)
    elif cell.process == "regime":
        share = np.where(np.arange(cell.dates) < half, REGIME_CALL_UP[0], REGIME_CALL_UP[1])[:, None]
        pred = rng.random((cell.dates, cell.calls)) < share
    elif cell.process == "lean_skill":
        reads = rng.random((cell.dates, cell.calls)) < 2.0 * (cell.p - 0.5)
        pred = np.where(reads, actual, rng.random((cell.dates, cell.calls)) < UP_LEAN)
    else:
        skill = np.full(cell.calls, 2.0 * (cell.p - 0.5))
        if cell.process == "overlap5_ticker":
            skill = np.clip(skill + TICKER_EFFECT_SD * rng.normal(size=cell.calls), -1.0, 1.0)
        reads = rng.random((cell.dates, cell.calls)) < np.abs(skill)
        pred = np.where(reads, actual == (skill > 0), view)
    date = np.repeat(np.arange(cell.dates), cell.calls)
    return {
        "actual": actual.ravel(),
        "correct": (pred == actual).ravel(),
        "pred": pred.ravel(),
        "date": date,
        "ticker": np.tile(np.arange(cell.calls), cell.dates),
        "block": date // cell.block_length,
        "offset": date % cell.block_length,
    }


def _p_or_one(test: Callable[[], tuple[float, float]]) -> float:
    try:
        return test()[1]
    except ValueError:
        return 1.0


def run_cell_v2(
    cell: V2Cell, seed: int, reps: int, perms: int, boot: int, v3: bool = False, v4: bool = False, v5: bool = False
) -> dict[str, Any]:
    """One cell; v3 adds the Pesaran-Timmermann score columns, v4 also the within-block row 1 of contract v13, v5 also the date-centred row 1 of contract v15.

    Each version draws from its own seed sequence, so a later version moves no earlier result.
    """
    v4 = v4 or v5
    v3 = v3 or v4
    tag = 5 if v5 else 4 if v4 else 3 if v3 else 2
    rng = np.random.default_rng(np.random.SeedSequence([seed, tag, cell.index]))
    covers_zero = v3 and cell.p == 0.5 and cell.process not in NO_TRUE_SCORE
    pt_p: list[float] = []
    pt_covered: list[bool] = []
    within_p: list[float] = []
    date_p: list[float] = []
    truth = true_hit_rate(cell)
    hit_p, mcc_p, bal_p = [], [], []
    mcc_degenerate, bal_dropped, hit_rates = [], [], []
    de_date: list[float] = []
    de_block: list[float] = []
    covered: list[bool] = []
    for _ in range(reps):
        data = generate_v2(rng, cell)
        correct, block = data["correct"], data["block"]
        hit_p.append(_p_or_one(lambda: block_sign_flip_test(correct, block, 0.5, perms, rng)))
        mcc_scores, n_degenerate = block_mcc(data["pred"], data["actual"], block)
        mcc_p.append(_p_or_one(lambda: sign_flip_test_on_estimates(mcc_scores, 0.0, perms, rng)))
        bal_scores, n_dropped = block_balanced_accuracy(data["pred"], data["actual"], block)
        bal_p.append(_p_or_one(lambda: sign_flip_test_on_estimates(bal_scores, 0.5, perms, rng)))
        mcc_degenerate.append(n_degenerate)
        bal_dropped.append(n_dropped)
        hit_rates.append(float(correct.mean()))
        for ids, sink in ((data["date"], de_date), (block, de_block)):
            try:
                sink.append(design_effect(correct, ids))
            except ValueError:
                pass
        try:
            ci = wild_cluster_bootstrap_ci(correct - 0.5, block, boot, rng)
            covered.append(ci.lower <= truth - 0.5 <= ci.upper)
        except ValueError:
            pass
        if v3:
            pt = pt_scores(data["pred"], data["actual"])
            pt_p.append(_p_or_one(lambda: sign_flip_test_on_estimates(block_means(pt, block), 0.0, perms, rng)))
            if covers_zero:
                try:
                    pt_ci = wild_cluster_bootstrap_ci(pt, block, boot, rng)
                    pt_covered.append(pt_ci.lower <= 0.0 <= pt_ci.upper)
                except ValueError:
                    pass
        if v4:
            within = pt_scores_within(data["pred"], data["actual"], block)
            within_p.append(_p_or_one(lambda: sign_flip_test_on_estimates(block_means(within, block), 0.0, perms, rng)))
        if v5:
            by_date = pt_scores_by_date(data["pred"], data["actual"], data["date"])
            date_p.append(_p_or_one(lambda: sign_flip_test_on_estimates(block_means(by_date, block), 0.0, perms, rng)))
    n = cell.dates * cell.calls
    row = {
        "cell_index": cell.index,
        "status": "computed",
        "process": cell.process,
        "dates": cell.dates,
        "calls_per_date": cell.calls,
        "n": n,
        "p_true": cell.p,
        "true_hit_rate": truth,
        "block_length": cell.block_length,
        "reps": reps,
        "perms": perms,
        "boot": boot,
        "seed": seed,
        "hit_signflip_reject_rate": float(np.mean(np.array(hit_p) <= ALPHA)),
        "block_mcc_reject_rate": float(np.mean(np.array(mcc_p) <= ALPHA)),
        "block_balacc_reject_rate": float(np.mean(np.array(bal_p) <= ALPHA)),
        "block_mcc_degenerate_mean": float(np.mean(mcc_degenerate)),
        "block_balacc_dropped_mean": float(np.mean(bal_dropped)),
        "boot_coverage_block": float(np.mean(covered)) if covered else float("nan"),
        "de_date_mean": float(np.mean(de_date)) if de_date else float("nan"),
        "de_block_mean": float(np.mean(de_block)) if de_block else float("nan"),
        "de_realised": float(np.var(hit_rates, ddof=1) / (truth * (1 - truth) / n)) if reps > 1 else float("nan"),
    }
    if v3:
        row["pt_signflip_reject_rate"] = float(np.mean(np.array(pt_p) <= ALPHA))
        row["pt_boot_coverage"] = (float(np.mean(pt_covered)) if pt_covered else float("nan")) if covers_zero else None
    if v4:
        row["pt_within_signflip_reject_rate"] = float(np.mean(np.array(within_p) <= ALPHA))
    if v5:
        row["pt_date_signflip_reject_rate"] = float(np.mean(np.array(date_p) <= ALPHA))
    return row


def _fmt(value: Any) -> str:
    if value is None:
        return ""
    return repr(float(value)) if isinstance(value, (float, np.floating)) else str(value)


def write_csv(rows: list[dict[str, Any]], path: Path, columns: list[str] = COLUMNS) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(columns)
        for row in rows:
            writer.writerow([_fmt(row.get(c)) for c in columns])
    return hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--reps", type=int, default=500)
    parser.add_argument("--perms", type=int, default=199)
    parser.add_argument("--boot", type=int, default=199)
    parser.add_argument("--grid", choices=sorted([*GRIDS, *V2_GRIDS, *V3_GRIDS, *V4_GRIDS, *V5_GRIDS]), default="full")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--log-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    args.log_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.log_dir / f"power-sim-{datetime.now():%Y%m%d-%H%M%S}.log"
    v5 = args.grid in V5_GRIDS
    v4 = v5 or args.grid in V4_GRIDS
    v3 = v4 or args.grid in V3_GRIDS
    v2 = v3 or args.grid in V2_GRIDS
    cells: list[Any] = build_grid_v2(args.grid) if v2 else build_grid(args.grid)
    computed_cells = len(cells) if v2 else sum(c.de <= c.calls for c in cells)
    runner = partial(run_cell_v2, v3=v3, v4=v4, v5=v5) if v2 else run_cell
    rows: list[dict[str, Any]] = []
    with log_path.open("w", encoding="utf-8", newline="\n") as log:
        log.write(f"arguments {vars(args)}\nnumpy {np.__version__} scipy {scipy.__version__}\n")
        first_done = False
        for cell in cells:
            start = time.perf_counter()
            row = runner(cell, args.seed, args.reps, args.perms, args.boot)
            seconds = time.perf_counter() - start
            rows.append(row)
            log.write(f"cell {cell.index} {row['status']} {row.get('reason', '')} {seconds:.3f}s\n")
            if row["status"] == "computed" and not first_done:
                first_done = True
                projected = seconds * computed_cells
                print(f"first computed cell {seconds:.2f} s, projected total {projected:.1f} s")
        digest = write_csv(
            rows,
            args.out,
            V5_COLUMNS if v5 else V4_COLUMNS if v4 else V3_COLUMNS if v3 else V2_COLUMNS if v2 else COLUMNS,
        )
        last = f"POWER SIM DONE {len(rows)} cells, csv {digest}, log {log_path}"
        log.write(last + "\n")
    print(last)
    return 0


if __name__ == "__main__":
    sys.exit(main())
