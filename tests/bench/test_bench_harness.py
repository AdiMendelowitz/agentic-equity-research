"""Workers, inventory and pilot on the reduced panel."""

from __future__ import annotations

import dataclasses
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from aer.bench import checkpoint, harness, machine, protocol, universe
from aer.ml import models

SMALL = dataclasses.replace(protocol.TEST, n_tickers=2)


def test_one_worker_and_two_give_the_same_bytes(tmp_path: Path) -> None:
    written = []
    for workers in (1, 2):
        root = tmp_path / str(workers)
        tasks = [(cell, universe.PILOT_SEED, SMALL, "test", str(root)) for cell in ("s00", "s06-split")]
        with harness.pool(workers) as executor:
            assert len(list(harness.run_tasks(tasks, executor))) == 2
        written.append([checkpoint.path_for(root, task[0], task[1]).read_bytes() for task in tasks])
    assert written[0] == written[1]


def test_inventory_counts_without_fitting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.setattr(models, "fit_ensemble", lambda *a, **k: pytest.fail("inventory fitted a model"))
    harness.inventory(tmp_path, protocol.BENCH, "test")
    out = capsys.readouterr().out
    assert "cells: 5" in out and "universes per cell: 20" in out and "arms: 20" in out
    assert "checkpoints present: 0" in out and "checkpoints missing or incomplete: 100" in out


def test_workers_are_the_fastest_count_that_fits_in_memory() -> None:
    rates = {1: 60.0, 2: 110.0, 4: 100.0, 8: 300.0}
    assert harness.choose_workers(rates, worker_mb=1000, main_mb=500, free=8000) == 2
    assert harness.choose_workers(rates, worker_mb=100, main_mb=500, free=8000) == 8
    with pytest.raises(SystemExit):
        harness.choose_workers(rates, worker_mb=1000, main_mb=500, free=2000)


def test_the_p6_cell_moves_only_when_the_gate_covers_nearly_everything() -> None:
    coverage = {"s00": 0.6, "s03-hom": 0.9, "s03-split": 0.6, "s06-hom": 0.6, "s06-split": 0.5}
    assert harness.p6_cell(coverage) == "s03-hom"
    assert harness.p6_cell({**coverage, "s03-hom": 0.95}) == "s03-split"  # tie: lower s, and s00 has no signal


def test_throughput_is_measured_on_warm_workers() -> None:
    assert harness.throughput(1, SMALL) > 0


def test_pilot_prints_its_lines_and_leaves_no_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.setattr(machine, "free_mb", lambda: 64000.0)
    pools: list[tuple[int, list[str]]] = []  # workers and the root of every task, per pool

    class Recorded(ThreadPoolExecutor):
        def __init__(self, workers: int) -> None:
            super().__init__(workers)
            pools.append((workers, []))
            self.roots = pools[-1][1]

        def submit(self, fn, *args):
            self.roots.append(Path(args[-1]).name)
            return super().submit(fn, *args)

    # processes and timing have their own tests above, and starting them here would double this test's time
    monkeypatch.setattr(harness, "pool", Recorded)
    monkeypatch.setattr(harness, "throughput", lambda workers, size: 60.0 * workers)
    harness.pilot(tmp_path, SMALL, "test")
    assert pools == [(1, ["pilot"] * 5), (1, ["repeat"])]  # the repeat has a single-worker pool of its own
    assert b"\r" not in (tmp_path / "size-proxy.json").read_bytes()
    out = capsys.readouterr().out
    for cell in universe.CELLS:
        assert f"seconds per universe, {cell}:" in out and f"G1 coverage over the matching period, {cell}:" in out
    for line in (
        "peak working set MB per worker",
        "throughput, 2 workers",
        "chosen worker count",
        "projected wall time",
    ):
        assert line in out
    assert "identical bytes" in out and "log loss" not in out.lower() and "brier" not in out.lower()
    assert not (tmp_path / "pilot").exists() and not list(tmp_path.rglob("*.parquet"))
    proxies = json.loads((tmp_path / "size-proxy.json").read_text(encoding="utf-8"))
    assert sorted(proxies) == ["P1", "P2", "P3", "P4", "P5", "P6", "P6_cell"]
    assert set(json.loads((tmp_path / "pilot.json").read_text(encoding="utf-8"))["throughput"]) == {"1", "2"}
