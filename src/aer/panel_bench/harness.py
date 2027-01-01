"""Runs the 140 universes over worker processes with checkpoints and resume, and times the pilot.

It prints counts, seconds, memory and, in the pilot, spreads. No mean loss or difference is printed.
"""

import json
import shutil
import time
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pyarrow.parquet as pq

from aer.bench import checkpoint, machine, protocol
from aer.bench import harness as first_bench
from aer.ml.panel import log_loss
from aer.panel_bench import arms, cells

# contrast -> (cell, first arm, second arm); the difference is the second arm's log loss minus the first's
CONTRASTS = {
    "P1": ("everywhere", "panel-v1", "up-rate"),
    "P2": ("everywhere", "panel-v1", "panel-raw"),
    "P3": ("half", "panel-v1", "panel-common"),
    "P4": ("reversal", "panel-v1", "up-rate"),
    "P5": ("volatility", "panel-extended", "panel-v1"),
}
REPEATED = "none"


class Result(NamedTuple):
    cell: str
    seed: int
    seconds: float
    peak_mb: float


def expected_rows(size: protocol.Size) -> int:
    return len(arms.ARMS) * size.n_tickers * (size.window_end - protocol.WINDOW_START)


def compute(cell: str, seed: int, size: protocol.Size) -> dict[str, np.ndarray]:
    with first_bench.trees(size):
        frames = cells.build_universe(cell, seed, size.n_tickers)
        origins = protocol.window_origins(protocol.REFERENCE_CADENCE, size)
        parts = []
        for arm in arms.ARMS:
            for origin, stop in protocol.segments(origins, size.window_end):
                score = {t: f.loc[origin : stop - 1] for t, f in frames.items()}
                if any(len(f) != stop - origin or f["label"].isna().any() for f in score.values()):
                    raise ValueError(f"rows are missing between sessions {origin} and {stop - 1}")
                made = arms.PREDICTORS[arm](frames, score, protocol.last_training_session(origin))
                parts.append(arms.rows_of(arm, origin, score, made))
    return arms.join(parts)


def run_task(cell: str, seed: int, size: protocol.Size, digest: str, root: str) -> Result:
    start = time.perf_counter()
    checkpoint.write(checkpoint.path_for(Path(root), cell, seed), compute(cell, seed, size), digest, cell, seed)
    return Result(cell, seed, time.perf_counter() - start, machine.peak_mb())


def scan(root: Path, size: protocol.Size, digest: str) -> dict[tuple[str, int], str]:
    shape = len(arms.ARMS), expected_rows(size)
    return {
        (cell, seed): checkpoint.state(checkpoint.path_for(root, cell, seed), digest, cell, seed, *shape)
        for cell in cells.CELLS
        for seed in cells.UNIVERSE_SEEDS
    }


def _start() -> float:
    free = machine.free_mb()
    print(f"free memory GB: {free / 1024:.1f}", flush=True)
    if free < first_bench.MIN_FREE_MB:
        raise SystemExit("refused: less than 1.5 GB of memory is free")
    machine.set_one_thread()
    return free


def _workers(measured: dict, free: float) -> int:
    rates = {int(w): rate for w, rate in measured["throughput"].items()}
    return first_bench.choose_workers(rates, measured["worker_peak_mb"], measured["main_peak_mb"], free)


def workers_now(measured: dict) -> int:
    return _workers(measured, _start())


def load_pilot(bench_dir: Path, digest: str) -> dict:
    path = bench_dir / "pilot.json"
    if not path.is_file():
        raise SystemExit(f"refused: {path} is missing, so run pilot first")
    measured = json.loads(path.read_text(encoding="utf-8"))
    if measured["digest"] != digest:
        raise SystemExit("refused: the pilot was made with other files, so run pilot again")
    return measured


def run(bench_dir: Path, size: protocol.Size, digest: str) -> None:
    """Start or resume."""
    measured = load_pilot(bench_dir, digest)
    free = _start()
    root = bench_dir / "ckpt"
    checkpoint.clear_tmp(root)
    states = scan(root, size, digest)
    foreign = [key for key, state in states.items() if state == "foreign"]
    if foreign:
        raise SystemExit(f"refused: {foreign[0]} was made with other files")
    complete = [key for key, state in states.items() if state == "complete"]
    for key in complete[:1]:
        recorded = checkpoint.read_meta(checkpoint.path_for(root, *key))["versions"]
        if recorded != checkpoint.versions():
            raise SystemExit("refused: a package version differs from the one that made the finished universes")
    todo = [key for key, state in states.items() if state != "complete"]
    for key in todo:
        checkpoint.path_for(root, *key).unlink(missing_ok=True)
    print(f"finished: {len(complete)}, to compute: {len(todo)}", flush=True)
    if not todo:
        return
    workers = _workers(measured, free)
    print(f"workers: {workers}", flush=True)
    tasks = [(cell, seed, size, digest, str(root)) for cell, seed in todo]
    with first_bench.pool(workers) as executor:
        for done, result in enumerate(first_bench.run_tasks(tasks, executor, run_task), 1):
            print(f"{done}/{len(todo)} {result.cell} {result.seed}: {result.seconds:.0f} s", flush=True)


def _spreads(root: Path) -> Iterator[tuple[str, float]]:
    """Standard deviation over tickers of the paired difference in log loss, divided by 5."""
    for name, (cell, first, second) in CONTRASTS.items():
        frame = pq.read_table(checkpoint.path_for(root, cell, cells.PILOT_SEED)).to_pandas()
        losses = {
            arm: rows.groupby("ticker").apply(lambda r: log_loss(r["prob"].to_numpy(), r["label"].to_numpy()))
            for arm, rows in frame[frame["arm"].isin([first, second])].groupby("arm")
        }
        yield name, float((losses[second] - losses[first]).std(ddof=1) / 5)


def pilot(bench_dir: Path, size: protocol.Size, digest: str) -> None:
    free = _start()
    root = bench_dir / "pilot"
    shutil.rmtree(root, ignore_errors=True)
    seed = cells.PILOT_SEED
    results: list[Result] = []
    with first_bench.pool(1) as executor:  # one at a time, so that seconds per universe are uncontended
        for cell in cells.CELLS:
            results += first_bench.run_tasks([(cell, seed, size, digest, str(root))], executor, run_task)
            print(f"seconds, {cell}: {results[-1].seconds:.0f}", flush=True)
    with first_bench.pool(1) as executor:  # the repeat runs in a process that has computed nothing
        again = (REPEATED, seed, size, digest, str(root / "repeat"))
        list(first_bench.run_tasks([again], executor, run_task))
    first, second = (checkpoint.path_for(r, REPEATED, seed) for r in (root, root / "repeat"))
    if first.read_bytes() != second.read_bytes():
        raise SystemExit(f"FAIL: the repeated pilot of cell {REPEATED} differs")
    print("repeated universe: identical bytes")
    for name, spread in _spreads(root):
        print(f"spread proxy, {name}: {spread:.4f}")

    worker_mb, main_mb = max(r.peak_mb for r in results), machine.peak_mb()
    counts = sorted({1, *first_bench.eligible(list(size.worker_counts), worker_mb, main_mb, free)})
    rates = {w: first_bench.throughput(w, size) for w in counts}
    measured = {"digest": digest, "throughput": rates, "worker_peak_mb": worker_mb, "main_peak_mb": main_mb}
    workers = _workers(json.loads(json.dumps(measured)), free)
    total = sum(r.seconds for r in results) * len(cells.UNIVERSE_SEEDS)
    hours = total * rates[1] / rates[workers] / 3600
    (bench_dir / "pilot.json").write_text(json.dumps({**measured, "hours": hours}, indent=1), encoding="utf-8")
    shutil.rmtree(root)
    print(f"memory MB per worker: {worker_mb:.0f}, workers: {workers}")
    print(f"projected hours for the full run: {hours:.1f}")
