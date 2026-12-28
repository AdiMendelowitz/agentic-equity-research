"""The command line of tools/bench_run.py. git is never called here."""

from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("bench_run", ROOT / "tools" / "bench_run.py")
assert spec is not None and spec.loader is not None
bench_run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench_run)


def test_inventory_runs_from_the_command_line(capsys: pytest.CaptureFixture) -> None:
    assert bench_run.main(["--inventory"]) == 0
    out = capsys.readouterr().out
    assert "fit keys per universe, s03-hom: 1735 (20 arms)" in out
    assert "fit keys per universe, s00: 710 (11 arms)" in out
    assert "fit keys in all: 91500" in out


def test_uncommitted_paths_come_from_the_porcelain_lines(monkeypatch: pytest.MonkeyPatch) -> None:
    def status(command: list[str], **kwargs: object) -> subprocess.CompletedProcess:
        assert command[1:4] == ["--no-pager", "status", "--porcelain"]
        return subprocess.CompletedProcess(command, 0, " M uv.lock\n?? src/aer/bench/x.py\n", "")

    monkeypatch.setattr(bench_run.shutil, "which", lambda name: "git")
    monkeypatch.setattr(bench_run.subprocess, "run", status)
    assert bench_run.uncommitted(["uv.lock"]) == ["uv.lock", "src/aer/bench/x.py"]
