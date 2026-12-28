"""Runs universes and cells over worker processes: checkpoints, resume, worker count, inventory and pilot.

It prints counts, seconds and memory only. The one exception is the pilot's G1 coverage.
"""

import json
import multiprocessing
import shutil
import time
from collections.abc import Callable, Iterator
from concurrent.futures import FIRST_COMPLETED, Executor, ProcessPoolExecutor, wait
from contextlib import contextmanager
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pyarrow.parquet as pq

from aer.bench import arms, checkpoint, machine, policies, protocol, universe
from aer.bench.fits import FitCache
from aer.ml import models

MIN_FREE_MB = 1536.0
HEADROOM_MB = 2048.0
_THROUGHPUT_FITS_PER_WORKER = 6
_CLIP = 1e-6
# primary -> (cell, first arm, second arm); the difference is the second arm's log loss minus the first's
_LOG_LOSS_PRIMARIES = {
    "P1": ("s03-hom", "B4", "blend-v1@60"),
    "P2": ("s03-hom", "B5", "B3"),
    "P3": ("s03-split", "B5", "B3"),
    "P4": ("s03-hom", "B4", "B0"),
    "P5": ("s03-hom", "B3", "lgbm-raw"),
}


class Result(NamedTuple):
    cell: str
    seed: int
    seconds: float
    peak_mb: float
    g1_coverage: float


@contextmanager
def trees(size: protocol.Size) -> Iterator[None]:
    """Only a test size changes the LightGBM tree count."""
    released = models.LGBM_N_ESTIMATORS
    if size.n_estimators is not None:
        models.LGBM_N_ESTIMATORS = size.n_estimators
    try:
        yield
    finally:
        models.LGBM_N_ESTIMATORS = released


def expected_counts(cell: str, size: protocol.Size) -> tuple[int, int]:
    """(arms, rows) of one checkpoint."""
    n_arms = len(arms.arm_specs(cell))
    scored = size.window_end - protocol.WINDOW_START
    burn_in = protocol.WINDOW_START - size.burn_in[0]
    return n_arms, size.n_tickers * (n_arms * scored + burn_in)


def compute(cell: str, seed: int, size: protocol.Size, cache: FitCache | None = None) -> dict[str, np.ndarray]:
    """The checkpoint columns of one universe and cell: arm, ticker, session, prob, label, fit_age and gate."""
    with trees(size):
        frames = universe.build_universe(cell, seed, size.n_tickers)
        ctx = arms.Context((cell, seed), frames, size, FitCache() if cache is None else cache)
        parts: dict[str, list[np.ndarray]] = {}
        for spec in arms.arm_specs(cell):
            for rows in arms.run_arm(ctx, spec):
                n = len(rows.sessions)
                for name, values in (
                    ("arm", np.full(n, spec.name)),
                    ("ticker", np.full(n, rows.ticker)),
                    ("session", rows.sessions.astype(np.int32)),
                    ("prob", rows.prob.astype(np.float64)),
                    ("label", frames[rows.ticker].loc[rows.sessions, "label"].to_numpy().astype(np.int8)),
                    ("fit_age", rows.fit_age.astype(np.int32)),
                    ("gate", rows.gate.astype(np.int8)),
                ):
                    parts.setdefault(name, []).append(values)
    return {name: np.concatenate(values) for name, values in parts.items()}


def g1_coverage(columns: dict[str, np.ndarray], size: protocol.Size) -> float:
    matching = protocol.matching_sessions(size)
    mask = (columns["arm"] == "B4") & (columns["session"] >= matching.start) & (columns["session"] < matching.stop)
    return float(np.mean(columns["gate"][mask] == 1))


def run_task(cell: str, seed: int, size: protocol.Size, digest: str, root: str) -> Result:
    start = time.perf_counter()
    cache = FitCache()
    columns = compute(cell, seed, size, cache)
    path = checkpoint.path_for(Path(root), cell, seed)
    checkpoint.write(path, columns, digest, cell, seed, len(cache.fallbacks))
    return Result(cell, seed, time.perf_counter() - start, machine.peak_mb(), g1_coverage(columns, size))


def pool(workers: int) -> ProcessPoolExecutor:
    machine.set_one_thread()
    return ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))


def run_tasks(tasks: list[tuple], executor: Executor, fn: Callable = run_task) -> Iterator:
    """One universe and cell per task. A task that raises is retried once; a second failure stops the run."""
    pending = {executor.submit(fn, *task): (task, 1) for task in tasks}
    while pending:
        done, _ = wait(pending, return_when=FIRST_COMPLETED)
        for future in done:
            task, attempt = pending.pop(future)
            error = future.exception()
            if error is None:
                yield future.result()
            elif attempt == 1:
                print(f"retrying {task[0]} {task[1]} after {type(error).__name__}: {error}", flush=True)
                pending[executor.submit(fn, *task)] = (task, 2)
            else:
                executor.shutdown(cancel_futures=True)
                raise RuntimeError(f"{task[0]} {task[1]} failed twice; the run stops") from error


def scan(root: Path, size: protocol.Size, digest: str) -> dict[tuple[str, int], str]:
    states = {}
    for cell in universe.CELLS:
        for seed in universe.UNIVERSE_SEEDS:
            path = checkpoint.path_for(root, cell, seed)
            states[cell, seed] = checkpoint.state(path, digest, cell, seed, *expected_counts(cell, size))
    return states


def inventory(bench_dir: Path, size: protocol.Size, digest: str) -> None:
    per_cell = {cell: len(arms.plan_keys(cell, universe.PILOT_SEED, size)) for cell in universe.CELLS}
    names = {spec.name for cell in universe.CELLS for spec in arms.arm_specs(cell)}
    states = list(scan(bench_dir / "ckpt", size, digest).values())
    print(f"cells: {len(universe.CELLS)}")
    print(f"universes per cell: {len(universe.UNIVERSE_SEEDS)}")
    print(f"arms: {len(names)}")
    for cell, count in per_cell.items():
        print(f"fit keys per universe, {cell}: {count} ({len(arms.arm_specs(cell))} arms)")
    print(f"fit keys in all: {sum(per_cell.values()) * len(universe.UNIVERSE_SEEDS)}")
    print(f"checkpoints present: {len(states) - states.count('missing')}")
    print(f"checkpoints complete: {states.count('complete')}")
    print(f"checkpoints of another manifest: {states.count('foreign')}")
    print(f"checkpoints missing or incomplete: {states.count('missing') + states.count('incomplete')}")


def eligible(counts: list[int], worker_mb: float, main_mb: float, free: float) -> list[int]:
    return [w for w in counts if worker_mb * w + main_mb + HEADROOM_MB < free]


def choose_workers(throughput: dict[int, float], worker_mb: float, main_mb: float, free: float) -> int:
    counts = eligible(sorted(throughput), worker_mb, main_mb, free)
    if not counts:
        raise SystemExit(f"refused: no worker count fits in {free / 1024:.1f} GB free")
    return max(counts, key=lambda w: throughput[w])


def _start(label: str) -> float:
    free = machine.free_mb()
    print(f"free memory GB at {label}: {free / 1024:.1f}", flush=True)
    if free < MIN_FREE_MB:
        raise SystemExit("refused: less than 1.5 GB of memory is free")
    machine.set_one_thread()
    return free


def run(bench_dir: Path, size: protocol.Size, digest: str, uncommitted: list[str]) -> None:
    """Start or resume the bench."""
    if uncommitted:
        raise SystemExit(f"refused: uncommitted changes in hashed files: {', '.join(uncommitted)}")
    pilot_file = bench_dir / "pilot.json"
    if not pilot_file.is_file():
        raise SystemExit(f"refused: {pilot_file} is missing, so run --pilot first")
    measured = json.loads(pilot_file.read_text(encoding="utf-8"))
    free = _start("start")
    root = bench_dir / "ckpt"
    print(f"temporary files deleted: {checkpoint.clear_tmp(root)}")
    states = scan(root, size, digest)
    foreign = [checkpoint.path_for(root, *key) for key, value in states.items() if value == "foreign"]
    if foreign:
        raise SystemExit(f"refused: checkpoint digest differs from the tree: {foreign[0]}")
    complete = [key for key, value in states.items() if value == "complete"]
    if complete:
        first = checkpoint.path_for(root, *complete[0])
        recorded = checkpoint.read_meta(first)["versions"]
        changed = [f"{k} {recorded.get(k)} -> {v}" for k, v in checkpoint.versions().items() if recorded.get(k) != v]
        if changed:
            raise SystemExit(f"refused: versions differ from those of {first}: {', '.join(changed)}")
    print(f"pilot digest {measured['digest']}, current digest {digest}")
    todo = [key for key, value in states.items() if value != "complete"]
    for key in todo:
        checkpoint.path_for(root, *key).unlink(missing_ok=True)
    throughput = {int(w): rate for w, rate in measured["throughput"].items()}
    workers = choose_workers(throughput, measured["worker_peak_mb"], measured["main_peak_mb"], free)
    print(f"checkpoints complete: {len(states) - len(todo)}, to compute: {len(todo)}, workers: {workers}", flush=True)
    tasks = [(cell, seed, size, digest, str(root)) for cell, seed in todo]
    with pool(workers) as executor:
        for done, result in enumerate(run_tasks(tasks, executor), 1):
            print(f"{done}/{len(todo)} {result.cell} {result.seed}: {result.seconds:.0f} s", flush=True)
    print(f"free memory GB at end: {machine.free_mb() / 1024:.1f}")


def _standard_fit(frame) -> None:
    models.fit_ensemble(arms.training_rows(frame, protocol.WINDOW_START), holdout_fraction=0.0, deterministic=True)


_WARM: dict = {}


def _throughput_init(barrier, size: protocol.Size) -> None:
    if size.n_estimators is not None:
        models.LGBM_N_ESTIMATORS = size.n_estimators
    _WARM["frame"] = universe.build_universe("s03-hom", universe.PILOT_SEED, 1)["SYN1"]
    _standard_fit(_WARM["frame"])
    barrier.wait()


def _throughput_fit(_: int) -> None:
    _standard_fit(_WARM["frame"])


def throughput(workers: int, size: protocol.Size) -> float:
    """Fits per minute once every worker has started and made one fit."""
    machine.set_one_thread()
    context = multiprocessing.get_context("spawn")
    barrier = context.Barrier(workers + 1, timeout=600)
    with context.Pool(workers, initializer=_throughput_init, initargs=(barrier, size)) as workers_pool:
        barrier.wait()
        start = time.perf_counter()
        fits = workers * _THROUGHPUT_FITS_PER_WORKER
        workers_pool.map(_throughput_fit, range(fits), chunksize=1)
        return fits * 60.0 / (time.perf_counter() - start)


def p6_cell(coverage: dict[str, float]) -> str:
    """s03-hom, unless G1 covers more than 0.9 there: then the cell with signal whose coverage is nearest 0.6."""
    if coverage["s03-hom"] <= 0.9:
        return "s03-hom"
    with_signal = [c for c in universe.CELLS if universe.CELLS[c][0] > 0]
    return min(with_signal, key=lambda c: (round(abs(coverage[c] - 0.6), 9), universe.CELLS[c]))


def _per_ticker(path: Path, arm: str) -> dict[str, dict[str, np.ndarray]]:
    table = pq.read_table(path, filters=[("arm", "=", arm)])
    columns = {name: table.column(name).to_numpy(zero_copy_only=False) for name in table.column_names}
    return {
        str(t): {name: values[columns["ticker"] == t] for name, values in columns.items()}
        for t in np.unique(columns["ticker"])
    }


def _log_loss(rows: dict[str, np.ndarray]) -> float:
    scored = rows["session"] >= protocol.WINDOW_START
    p = np.clip(rows["prob"][scored], _CLIP, 1 - _CLIP)
    y = rows["label"][scored]
    return float(-np.mean(np.where(y == 1, np.log(p), np.log1p(-p))))


def _selective_risk_gap(path: Path, size: protocol.Size, c_star: float) -> list[float]:
    """G1 minus G3 selective risk on the scored period, per ticker that both policies call."""
    gaps = []
    for rows in _per_ticker(path, "B4").values():
        window = protocol.WINDOW_START - int(rows["session"][0])
        skip = len(protocol.matching_sessions(size))
        label = rows["label"][window:]
        g1 = policies.gate_policy(rows["prob"][window:], rows["gate"][window:])
        g3 = policies.adaptive_conformal(rows["prob"], rows["label"], window, size.matching, c_star)
        risks = [
            float(np.mean(up[skip:][call[skip:]] != label[skip:][call[skip:]]))
            for call, up in (g1, g3)
            if call[skip:].any()
        ]
        if len(risks) == 2:
            gaps.append(risks[0] - risks[1])
    return gaps


def size_proxies(root: Path, size: protocol.Size, coverage: dict[str, float]) -> dict:
    """Spread of the ticker-level paired differences, divided by 5. No mean or difference leaves this function."""

    def proxy(differences: list[float]) -> float | None:
        return float(np.std(differences, ddof=1) / 5) if len(differences) > 1 else None

    out: dict = {}
    for name, (cell, first, second) in _LOG_LOSS_PRIMARIES.items():
        path = checkpoint.path_for(root, cell, universe.PILOT_SEED)
        a, b = _per_ticker(path, first), _per_ticker(path, second)
        out[name] = proxy([_log_loss(b[t]) - _log_loss(a[t]) for t in a])
    cell = p6_cell(coverage)
    path = checkpoint.path_for(root, cell, universe.PILOT_SEED)
    out["P6"] = proxy(_selective_risk_gap(path, size, coverage[cell]))
    out["P6_cell"] = cell
    return out


def pilot(bench_dir: Path, size: protocol.Size, digest: str) -> None:
    free = _start("start")
    root = bench_dir / "pilot"
    shutil.rmtree(root, ignore_errors=True)
    seed, repeated = universe.PILOT_SEED, "s03-hom"
    tasks = [(cell, seed, size, digest, str(root)) for cell in universe.CELLS]
    results: list[Result] = []
    with pool(1) as executor:  # one at a time, so that seconds per universe are uncontended
        for task in tasks:
            results += run_tasks([task], executor)
    with pool(1) as executor:  # the repeat runs in a process that has computed nothing
        results += run_tasks([(repeated, seed, size, digest, str(root / "repeat"))], executor)
    cells = results[: len(universe.CELLS)]
    first, second = (checkpoint.path_for(r, repeated, seed) for r in (root, root / "repeat"))
    if first.read_bytes() != second.read_bytes():
        raise SystemExit(f"FAIL: the repeated {repeated} pilot differs: {first} and {second}")
    coverage = {r.cell: r.g1_coverage for r in cells}
    proxies = size_proxies(root, size, coverage)

    worker_mb = max(r.peak_mb for r in results)
    main_mb = machine.peak_mb()
    counts = sorted({1, *eligible(list(size.worker_counts), worker_mb, main_mb, free)})
    rates = {w: throughput(w, size) for w in counts}
    workers = choose_workers(rates, worker_mb, main_mb, free)
    total = sum(r.seconds for r in cells) * len(universe.UNIVERSE_SEEDS)
    hours = total / (rates[workers] / rates[1]) / 3600

    measured = {"digest": digest, "throughput": rates, "worker_peak_mb": worker_mb, "main_peak_mb": main_mb}
    (bench_dir / "pilot.json").write_text(json.dumps(measured, indent=1), encoding="utf-8")
    # LF, because the size check copies this file byte for byte into the hashed tree
    (bench_dir / "size-proxy.json").write_text(json.dumps(proxies, indent=1), encoding="utf-8", newline="\n")
    for r in cells:
        print(f"seconds per universe, {r.cell}: {r.seconds:.1f}")
    for r in cells:
        print(f"G1 coverage over the matching period, {r.cell}: {r.g1_coverage:.3f}")
    print(f"P6 cell by the coverage rule: {proxies['P6_cell']}")
    print(f"repeated {repeated} pilot: identical bytes")
    print(f"peak working set MB per worker: {worker_mb:.0f}, main process: {main_mb:.0f}")
    for w, rate in rates.items():
        print(f"throughput, {w} workers: {rate:.1f} fits per minute")
    print(f"chosen worker count: {workers}, at {rates[workers]:.1f} fits per minute")
    print(f"projected wall time of the full bench: {hours:.1f} hours")
    shutil.rmtree(root)
    print("pilot checkpoints deleted")
    print(f"free memory GB at end: {machine.free_mb() / 1024:.1f}")
