import csv
import hashlib
import re
from pathlib import Path

import numpy as np
import pytest

from aer.evaluation.inference import block_sign_flip_test, design_effect
from aer.evaluation.power_sim import COLUMNS, SKIP_REASON, Cell, build_grid, generate, main, run_cell

SMOKE = ["--grid", "smoke", "--reps", "5", "--perms", "19", "--boot", "19"]


def _run(tmp_path: Path, name: str, seed: int = 11) -> tuple[Path, str]:
    out = tmp_path / f"{name}.csv"
    assert main([*SMOKE, "--seed", str(seed), "--out", str(out), "--log-dir", str(tmp_path)]) == 0
    return out, out.read_bytes().decode("utf-8")


def test_header_and_rates(tmp_path: Path) -> None:
    out, text = _run(tmp_path, "a")
    assert text.splitlines()[0] == ",".join(COLUMNS)
    assert "\r" not in text
    rows = list(csv.DictReader(text.splitlines()))
    assert [r["cell_index"] for r in rows] == ["0", "1"]
    for r in rows:
        for column in (
            "mcc_reject_rate",
            "pt_reject_rate",
            "signflip_reject_rate",
            "boot_coverage_block",
            "boot_coverage_ticker",
        ):
            assert 0.0 <= float(r[column]) <= 1.0
        assert r["boot_weights_block"] == r["boot_weights_ticker"] == "webb"


def test_same_seed_is_byte_identical_and_other_seed_differs(tmp_path: Path) -> None:
    _, first = _run(tmp_path, "a")
    _, second = _run(tmp_path, "b")
    _, other = _run(tmp_path, "c", seed=12)
    assert first == second
    assert first != other


def test_final_line_reports_md5(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out, _ = _run(tmp_path, "a")
    last = capsys.readouterr().out.strip().splitlines()[-1]
    assert last.startswith(
        "POWER SIM DONE 2 cells, csv " + hashlib.md5(out.read_bytes(), usedforsecurity=False).hexdigest() + ", log "
    )


def test_skipped_cell_carries_reason() -> None:
    row = run_cell(Cell(0, 20, 4, 10.0, 0.5, 5), 1, 5, 19, 19)
    assert row["status"] == "skipped"
    assert row["reason"] == SKIP_REASON == "de above calls per date"
    assert "mcc_reject_rate" not in row


def test_full_grid_keeps_every_cell() -> None:
    cells = build_grid("full")
    assert len(cells) == 2 * 2 * 6 * 2 * 3
    assert [c.index for c in cells] == list(range(len(cells)))
    assert sum(c.de > c.calls for c in cells) == 3 * 2 * 3 * 2


def test_cell_draws_do_not_depend_on_other_cells() -> None:
    cell = build_grid("smoke")[1]
    alone = run_cell(cell, 5, 5, 19, 19)
    again = run_cell(cell, 5, 5, 19, 19)
    assert alone == again


def test_cell_index_changes_the_draws() -> None:
    a = run_cell(Cell(0, 20, 4, 2.0, 0.5, 5), 5, 5, 19, 19)
    b = run_cell(Cell(1, 20, 4, 2.0, 0.5, 5), 5, 5, 19, 19)
    assert (a["mcc_reject_rate"], a["de_estimate_mean"]) != (b["mcc_reject_rate"], b["de_estimate_mean"])


def test_generator_design_effect_near_target() -> None:
    cell = Cell(0, 400, 16, 5.0, 0.55, 5)
    rng = np.random.default_rng(3)
    estimates = []
    for _ in range(200):
        data = generate(rng, cell)
        estimates.append(design_effect(data["correct"], data["date"]))
    assert abs(float(np.mean(estimates)) / 5.0 - 1.0) < 0.15


def test_bootstrap_columns_cluster_by_block_and_by_ticker() -> None:
    row = run_cell(Cell(0, 60, 4, 2.0, 0.5, 5), 5, 5, 19, 19)
    assert row["boot_weights_block"] == "rademacher"
    assert row["boot_weights_ticker"] == "webb"


def test_projection_multiplies_first_cell_seconds_by_computed_cells(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _run(tmp_path, "a")
    first_line = capsys.readouterr().out.splitlines()[0]
    match = re.fullmatch(r"first computed cell (\d+\.\d\d) s, projected total (\d+\.\d) s", first_line)
    assert match is not None
    assert abs(float(match.group(2)) - 2 * float(match.group(1))) <= 0.11


@pytest.mark.parametrize("de", [5.0, 1.0])
def test_sign_flip_size_is_controlled(de: float) -> None:
    cell = Cell(0, 60, 8, de, 0.50, 5)
    rng = np.random.default_rng(20261211)
    p_values = []
    for _ in range(200):
        data = generate(rng, cell)
        p_values.append(block_sign_flip_test(data["correct"], data["block"], 0.5, 199, rng)[1])
    assert float(np.mean(np.array(p_values) <= 0.05)) <= 0.10
