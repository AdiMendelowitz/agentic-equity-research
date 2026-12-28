"""Checkpoints, resume, refusals and the one retry."""

from __future__ import annotations

import dataclasses
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from aer.bench import arms, checkpoint, harness, machine, protocol, universe
from aer.ml import models

COLUMNS = {"arm": np.array(["B0", "B4"]), "prob": np.array([0.5, 0.6])}
EXPECTED = ("digest", "s00", 5000, 2, 2)


def _write(root: Path, digest: str = "digest") -> Path:
    path = checkpoint.path_for(root, "s00", 5000)
    checkpoint.write(path, COLUMNS, digest, "s00", 5000)
    return path


def test_a_complete_checkpoint_is_complete_and_wrong_counts_are_not(tmp_path: Path) -> None:
    path = _write(tmp_path)
    assert path == tmp_path / "s00" / "5000.parquet"
    assert checkpoint.state(path, *EXPECTED) == "complete"
    assert checkpoint.state(path, "digest", "s00", 5000, 2, 3) == "incomplete"
    assert checkpoint.state(path, "digest", "s00", 5001, 2, 2) == "incomplete"


def test_a_killed_write_leaves_a_tmp_that_resume_deletes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def killed(table: object, handle) -> None:
        handle.write(b"PAR1 partial")
        raise KeyboardInterrupt

    monkeypatch.setattr(pq, "write_table", killed)
    with pytest.raises(KeyboardInterrupt):
        _write(tmp_path)
    path = checkpoint.path_for(tmp_path, "s00", 5000)
    tmp = path.with_name(path.name + ".tmp")
    assert tmp.is_file() and checkpoint.state(path, *EXPECTED) == "missing"
    assert checkpoint.clear_tmp(tmp_path) == 1 and not tmp.exists()


def test_a_zero_length_file_is_not_complete(tmp_path: Path) -> None:
    path = tmp_path / "empty.parquet"
    path.touch()
    assert checkpoint.state(path, *EXPECTED) == "incomplete"


def _pilot_file(bench_dir: Path, digest: str) -> None:
    measured = {"digest": digest, "throughput": {"1": 60.0}, "worker_peak_mb": 1.0, "main_peak_mb": 1.0}
    (bench_dir / "pilot.json").write_text(json.dumps(measured), encoding="utf-8")


def test_a_checkpoint_of_another_manifest_is_refused_by_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(machine, "free_mb", lambda: 8192.0)
    path = _write(tmp_path / "ckpt", digest="other")
    _pilot_file(tmp_path, "digest")
    assert checkpoint.state(path, *EXPECTED) == "foreign"
    with pytest.raises(SystemExit, match="5000.parquet"):
        harness.run(tmp_path, protocol.TEST, "digest", [])
    assert path.is_file()


def test_uncommitted_hashed_files_and_low_memory_are_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(SystemExit, match="uv.lock"):
        harness.run(tmp_path, protocol.TEST, "digest", ["uv.lock"])
    with pytest.raises(SystemExit, match="run --pilot first"):
        harness.run(tmp_path, protocol.TEST, "digest", [])
    _pilot_file(tmp_path, "digest")
    monkeypatch.setattr(machine, "free_mb", lambda: 1000.0)
    with pytest.raises(SystemExit, match="1.5 GB"):
        harness.run(tmp_path, protocol.TEST, "digest", [])


def test_one_failure_is_retried_and_a_second_stops_the_run() -> None:
    calls: list[str] = []

    def flaky(cell: str, seed: int) -> str:
        calls.append(cell)
        if len(calls) == 1 or cell == "bad":
            raise ValueError("boom")
        return cell

    with ThreadPoolExecutor(1) as executor:
        assert list(harness.run_tasks([("ok", 1)], executor, flaky)) == ["ok"]
    assert calls == ["ok", "ok"]
    calls.clear()
    with ThreadPoolExecutor(1) as executor, pytest.raises(RuntimeError, match="failed twice"):
        list(harness.run_tasks([("bad", 1)], executor, flaky))
    assert calls == ["bad", "bad"]


def test_a_checkpoint_records_the_versions_and_the_platt_fallbacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(models, "_fit_platt_calibrator", lambda probs, y: None)
    size = dataclasses.replace(protocol.TEST, n_tickers=2)
    harness.run_task("s00", universe.PILOT_SEED, size, "digest", str(tmp_path))
    meta = checkpoint.read_meta(checkpoint.path_for(tmp_path, "s00", universe.PILOT_SEED))
    assert list(meta["versions"]) == sorted(
        ["python", "numpy", "scipy", "scikit-learn", "lightgbm", "pandas", "pandas-ta", "pyarrow"]
    )
    calibrated = [
        k
        for k in arms.plan_keys("s00", universe.PILOT_SEED, size)
        if k.family in ("ensemble", "oof") or (k.ticker == "pooled" and k.family == "lightgbm")
    ]
    assert meta["platt_fallbacks"] == len(calibrated) > 0


def test_a_resume_under_other_versions_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(machine, "free_mb", lambda: 8192.0)
    with monkeypatch.context() as earlier:
        earlier.setattr(checkpoint, "versions", lambda: {**dict.fromkeys(("python", "pandas"), "1"), "numpy": "0.1"})
        path = _write(tmp_path / "ckpt")
    _pilot_file(tmp_path, "digest")
    monkeypatch.setattr(harness, "scan", lambda *a: {("s00", 5000): "complete"})
    with pytest.raises(SystemExit, match=r"versions differ.*numpy 0\.1 -> "):
        harness.run(tmp_path, protocol.TEST, "digest", [])
    assert path.is_file()


def test_a_resumed_run_gives_the_bytes_of_a_clean_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.setattr(machine, "free_mb", lambda: 8192.0)
    # two checkpoints at TEST size are enough to tell a resume from a clean run
    monkeypatch.setattr(universe, "UNIVERSE_SEEDS", universe.UNIVERSE_SEEDS[:1])
    monkeypatch.setattr(universe, "CELLS", {c: universe.CELLS[c] for c in ("s00", "s06-split")})
    monkeypatch.setattr(harness, "pool", ThreadPoolExecutor)
    _pilot_file(tmp_path, "digest")
    root = tmp_path / "ckpt"

    def written() -> dict[str, bytes]:
        return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}

    harness.run(tmp_path, protocol.TEST, "digest", [])
    clean = written()
    assert sorted(clean) == ["s00/5000.parquet", "s06-split/5000.parquet"]
    deleted = checkpoint.path_for(root, "s06-split", 5000)
    deleted.unlink()
    deleted.with_name(deleted.name + ".tmp").write_bytes(b"PAR1 partial")
    capsys.readouterr()
    harness.run(tmp_path, protocol.TEST, "digest", [])
    out = capsys.readouterr().out
    assert "temporary files deleted: 1" in out and "complete: 1, to compute: 1" in out
    assert "pilot digest digest, current digest digest" in out
    assert written() == clean
