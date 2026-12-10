"""Seeded power simulation for the date-block permutation tests; run as python -m aer.evaluation.power_sim."""

import argparse
import csv
import hashlib
import itertools
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import scipy

from aer.evaluation.inference import (
    block_permutation_test,
    block_sign_flip_test,
    design_effect,
    mcc,
    pesaran_timmermann,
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
    "smoke": {"dates": (20,), "calls": (4,), "de": (1, 2), "p": (0.50,), "block": (5,)},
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
            ci = wild_cluster_bootstrap_ci(data["correct"] - 0.5, data[name], boot, rng)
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
        boot_coverage_block=float(np.mean(covered["block"])),
        boot_weights_block=scheme["block"],
        boot_coverage_ticker=float(np.mean(covered["ticker"])),
        boot_weights_ticker=scheme["ticker"],
    )
    return row


def _fmt(value: Any) -> str:
    if value is None:
        return ""
    return repr(float(value)) if isinstance(value, (float, np.floating)) else str(value)


def write_csv(rows: list[dict[str, Any]], path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(COLUMNS)
        for row in rows:
            writer.writerow([_fmt(row.get(c)) for c in COLUMNS])
    return hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--reps", type=int, default=500)
    parser.add_argument("--perms", type=int, default=199)
    parser.add_argument("--boot", type=int, default=199)
    parser.add_argument("--grid", choices=sorted(GRIDS), default="full")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--log-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    args.log_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.log_dir / f"power-sim-{datetime.now():%Y%m%d-%H%M%S}.log"
    cells = build_grid(args.grid)
    computed_cells = sum(c.de <= c.calls for c in cells)
    rows: list[dict[str, Any]] = []
    with log_path.open("w", encoding="utf-8", newline="\n") as log:
        log.write(f"arguments {vars(args)}\nnumpy {np.__version__} scipy {scipy.__version__}\n")
        first_done = False
        for cell in cells:
            start = time.perf_counter()
            row = run_cell(cell, args.seed, args.reps, args.perms, args.boot)
            seconds = time.perf_counter() - start
            rows.append(row)
            log.write(f"cell {cell.index} {row['status']} {row['reason']} {seconds:.3f}s\n")
            if row["status"] == "computed" and not first_done:
                first_done = True
                projected = seconds * computed_cells
                print(f"first computed cell {seconds:.2f} s, projected total {projected:.1f} s")
        digest = write_csv(rows, args.out)
        last = f"POWER SIM DONE {len(rows)} cells, csv {digest}, log {log_path}"
        log.write(last + "\n")
    print(last)
    return 0


if __name__ == "__main__":
    sys.exit(main())
