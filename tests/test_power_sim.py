import csv
import hashlib
import re
from pathlib import Path

import numpy as np
import pytest

from aer.evaluation.inference import block_sign_flip_test, design_effect, pt_scores, pt_scores_within
from aer.evaluation.power_sim import (
    COLUMNS,
    PROCESSES,
    SKIP_REASON,
    V2_COLUMNS,
    V3_COLUMNS,
    V3_PROCESSES,
    V4_COLUMNS,
    V4_PROCESSES,
    V5_COLUMNS,
    Cell,
    V2Cell,
    build_grid,
    build_grid_v2,
    generate,
    generate_v2,
    main,
    run_cell,
    run_cell_v2,
    true_hit_rate,
    write_csv,
)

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
    row = run_cell(Cell(0, 60, 8, 2.0, 0.5, 5), 5, 5, 19, 19)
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


def test_v2_grids_have_every_process_and_the_stated_size() -> None:
    cells = build_grid_v2("v2")
    assert len(cells) == 2 * 2 * 2 * 3 * 4
    assert {c.process for c in cells} == set(PROCESSES)
    assert [c.index for c in cells] == list(range(len(cells)))
    assert [c.process for c in build_grid_v2("v2smoke")] == list(PROCESSES)


def _label_autocorrelation(process: str) -> float:
    rng = np.random.default_rng(31)
    cell = V2Cell(0, 400, 8, 0.5, 5, process)
    values = []
    for _ in range(20):
        up = generate_v2(rng, cell)["actual"].reshape(400, 8).astype(float)
        values.append(float(np.corrcoef(up[:-1].ravel(), up[1:].ravel())[0, 1]))
    return float(np.mean(values))


def test_overlapping_labels_share_sessions_between_neighbouring_dates() -> None:
    assert _label_autocorrelation("overlap5") > 0.4
    assert abs(_label_autocorrelation("date")) < 0.1


@pytest.mark.parametrize(("process", "p"), [("overlap5", 0.5), ("overlap5", 0.55), ("overlap5_ticker", 0.55)])
def test_overlap_callers_hit_at_the_stated_rate(process: str, p: float) -> None:
    rng = np.random.default_rng(32)
    cell = V2Cell(0, 240, 32, p, 5, process)
    hits = [float(generate_v2(rng, cell)["correct"].mean()) for _ in range(60)]
    assert abs(float(np.mean(hits)) - p) < 0.012


def test_ticker_effect_spreads_the_hit_rate_across_tickers() -> None:
    def spread(process: str) -> float:
        rng = np.random.default_rng(33)
        cell = V2Cell(0, 240, 16, 0.5, 5, process)
        return float(
            np.mean([generate_v2(rng, cell)["correct"].reshape(240, 16).mean(axis=0).std() for _ in range(30)])
        )

    assert spread("overlap5_ticker") > 2 * spread("overlap5")


def test_up_leaning_caller_has_hit_rate_above_half_and_balanced_accuracy_at_half() -> None:
    rng = np.random.default_rng(34)
    cell = V2Cell(0, 240, 32, 0.5, 5, "upleaning")
    hit, tpr, tnr, up = [], [], [], []
    for _ in range(40):
        d = generate_v2(rng, cell)
        hit.append(d["correct"].mean())
        tpr.append(d["pred"][d["actual"]].mean())
        tnr.append((~d["pred"][~d["actual"]]).mean())
        up.append(d["pred"].mean())
    assert abs(float(np.mean(up)) - 0.7) < 0.01
    assert abs(float(np.mean(hit)) - true_hit_rate(cell)) < 0.015
    assert true_hit_rate(cell) > 0.57
    assert abs(0.5 * (float(np.mean(tpr)) + float(np.mean(tnr))) - 0.5) < 0.015


def test_v2_run_writes_its_columns_and_is_reproducible(tmp_path: Path) -> None:
    args = ["--grid", "v2smoke", "--reps", "3", "--perms", "19", "--boot", "19", "--log-dir", str(tmp_path)]
    for name in ("a", "b"):
        assert main([*args, "--out", str(tmp_path / f"{name}.csv")]) == 0
    text = (tmp_path / "a.csv").read_text(encoding="utf-8")
    assert text == (tmp_path / "b.csv").read_text(encoding="utf-8")
    rows = list(csv.DictReader(text.splitlines()))
    assert list(rows[0]) == V2_COLUMNS
    assert [r["process"] for r in rows] == list(PROCESSES)
    for r in rows:
        for column in (
            "hit_signflip_reject_rate",
            "block_mcc_reject_rate",
            "block_balacc_reject_rate",
            "boot_coverage_block",
        ):
            assert 0.0 <= float(r[column]) <= 1.0


def test_v2_cell_records_date_and_block_design_effects_beside_the_realised_one() -> None:
    row = run_cell_v2(V2Cell(0, 120, 8, 0.5, 5, "overlap5"), 5, 40, 19, 19)
    assert row["de_block_mean"] > row["de_date_mean"]
    assert row["de_realised"] > row["de_date_mean"]


def test_v3_grids_have_the_stated_size_and_v3time_is_one_cell() -> None:
    cells = build_grid_v2("v3")
    assert len(cells) == 3 * 2 * 2 * 3 * 6
    assert {c.process for c in cells} == set(V3_PROCESSES)
    assert {c.block_length for c in cells} == {5, 10, 20}
    assert [c.index for c in cells] == list(range(len(cells)))
    assert build_grid_v2("v3time") == [V2Cell(0, 240, 32, 0.5, 10, "overlap5")]
    assert len(build_grid_v2("v2")) == 96


def test_market_follow_caller_has_no_skill_but_a_hit_rate_above_half() -> None:
    rng = np.random.default_rng(41)
    cell = V2Cell(0, 240, 32, 0.5, 5, "market_follow")
    hit, score, up = [], [], []
    for _ in range(40):
        d = generate_v2(rng, cell)
        hit.append(d["correct"].mean())
        score.append(pt_scores(d["pred"], d["actual"]).mean())
        up.append(d["pred"].mean())
    assert abs(float(np.mean(hit)) - true_hit_rate(cell)) < 0.015
    assert true_hit_rate(cell) > 0.52
    assert abs(float(np.mean(score))) < 0.01
    assert 0.6 < float(np.mean(up)) < 0.8


def test_market_follow_calls_depend_on_the_past_market_only() -> None:
    cell = V2Cell(0, 240, 32, 0.5, 5, "market_follow")
    d = generate_v2(np.random.default_rng(42), cell)
    by_date = d["pred"].reshape(240, 32).mean(axis=1)
    assert abs(float(np.mean(by_date[by_date > 0.6])) - 0.8) < 0.03
    assert abs(float(np.mean(by_date[by_date <= 0.6])) - 0.4) < 0.05


@pytest.mark.parametrize(("p", "skill"), [(0.5, 0.0), (0.55, 0.1), (0.6, 0.2)])
def test_lean_skill_reads_the_label_with_probability_two_p_minus_half(p: float, skill: float) -> None:
    rng = np.random.default_rng(43)
    cell = V2Cell(0, 240, 32, p, 5, "lean_skill")
    hit, up = [], []
    for _ in range(40):
        d = generate_v2(rng, cell)
        hit.append(d["correct"].mean())
        up.append(d["pred"].mean())
    assert abs(float(np.mean(hit)) - true_hit_rate(cell)) < 0.015
    if skill == 0.0:
        assert abs(float(np.mean(up)) - 0.7) < 0.01


def test_v3_run_writes_its_columns_and_leaves_coverage_empty_without_a_zero_true_score(tmp_path: Path) -> None:
    args = ["--grid", "v3time", "--reps", "3", "--perms", "19", "--boot", "19", "--log-dir", str(tmp_path)]
    for name in ("a", "b"):
        assert main([*args, "--out", str(tmp_path / f"{name}.csv")]) == 0
    text = (tmp_path / "a.csv").read_text(encoding="utf-8")
    assert text == (tmp_path / "b.csv").read_text(encoding="utf-8")
    row = next(csv.DictReader(text.splitlines()))
    assert list(row) == V3_COLUMNS
    assert 0.0 <= float(row["pt_signflip_reject_rate"]) <= 1.0
    assert 0.0 <= float(row["pt_boot_coverage"]) <= 1.0
    for cell in (
        V2Cell(0, 60, 8, 0.55, 5, "overlap5"),
        V2Cell(1, 60, 8, 0.5, 5, "lean_skill"),
        V2Cell(2, 60, 8, 0.5, 5, "overlap5_ticker"),
    ):
        out = run_cell_v2(cell, 5, 3, 19, 19, v3=True)
        assert out["pt_boot_coverage"] is None
        assert 0.0 <= out["pt_signflip_reject_rate"] <= 1.0
    assert "pt_boot_coverage" not in run_cell_v2(V2Cell(0, 60, 8, 0.5, 5, "overlap5"), 5, 3, 19, 19)


def test_v3_uses_its_own_seed_sequence_and_leaves_v2_results_alone() -> None:
    cell = V2Cell(0, 60, 8, 0.5, 5, "overlap5")
    v2 = run_cell_v2(cell, 5, 4, 19, 19)
    again = run_cell_v2(cell, 5, 4, 19, 19)
    v3 = run_cell_v2(cell, 5, 4, 19, 19, v3=True)
    assert v2 == again
    assert v3["de_date_mean"] != v2["de_date_mean"]
    assert "pt_signflip_reject_rate" not in v2
    assert list(V3_COLUMNS[: len(V2_COLUMNS)]) == V2_COLUMNS


def test_the_sign_flip_on_the_pt_score_has_size_near_nominal_without_skill() -> None:
    row = run_cell_v2(V2Cell(0, 120, 8, 0.5, 5, "date"), 20261212, 100, 199, 99, v3=True)
    assert row["pt_signflip_reject_rate"] <= 0.12


def test_v4_grids_have_the_stated_size_and_v4time_is_one_cell() -> None:
    cells = build_grid_v2("v4")
    assert len(cells) == 4 * 2 * 2 * 1 * 7
    assert {c.process for c in cells} == set(V4_PROCESSES) == {*V3_PROCESSES, "regime"}
    assert {c.block_length for c in cells} == {20} and {c.dates for c in cells} == {120, 240, 400, 800}
    assert build_grid_v2("v4time") == [V2Cell(0, 800, 32, 0.5, 20, "overlap5")]
    assert len(build_grid_v2("v3")) == 216 and V4_COLUMNS[: len(V3_COLUMNS)] == V3_COLUMNS


def test_regime_caller_turns_with_the_market_and_has_no_within_block_skill() -> None:
    rng = np.random.default_rng(44)
    cell = V2Cell(0, 400, 32, 0.55, 20, "regime")
    shares, market, fold_wide, within = [], [], [], []
    for _ in range(20):
        d = generate_v2(rng, cell)
        pred, actual = d["pred"].reshape(400, 32), d["actual"].reshape(400, 32)
        shares.append((pred[:200].mean(), pred[200:].mean()))
        market.append((actual[:190].mean(), actual[210:].mean()))
        fold_wide.append(pt_scores(d["pred"], d["actual"]).mean())
        within.append(pt_scores_within(d["pred"], d["actual"], d["block"]).mean())
    assert np.mean(shares, axis=0) == pytest.approx([0.7, 0.3], abs=0.01)
    assert np.mean(market, axis=0) == pytest.approx([0.6, 0.4], abs=0.02)
    assert float(np.mean(fold_wide)) > 0.03
    assert abs(float(np.mean(within))) < 0.005
    assert true_hit_rate(cell) == pytest.approx(0.54, abs=1e-12)


def test_v4_run_writes_the_within_block_column_and_leaves_v3_alone(tmp_path: Path) -> None:
    out = tmp_path / "v4.csv"
    args = ["--grid", "v4time", "--reps", "2", "--perms", "19", "--boot", "19", "--log-dir", str(tmp_path)]
    assert main([*args, "--out", str(out)]) == 0
    row = next(csv.DictReader(out.read_text(encoding="utf-8").splitlines()))
    assert list(row) == V4_COLUMNS
    assert 0.0 <= float(row["pt_within_signflip_reject_rate"]) <= 1.0
    cell = V2Cell(0, 120, 8, 0.5, 20, "regime")
    v4 = run_cell_v2(cell, 5, 3, 19, 19, v4=True)
    v3 = run_cell_v2(cell, 5, 3, 19, 19, v3=True)
    assert "pt_within_signflip_reject_rate" not in v3 and v4["pt_boot_coverage"] is None
    assert v4["de_date_mean"] != v3["de_date_mean"]


def test_v5_grid_equals_v4_and_adds_the_date_centred_column_after_every_v4_column() -> None:
    assert build_grid_v2("v5") == build_grid_v2("v4") and build_grid_v2("v5time") == build_grid_v2("v4time")
    assert V5_COLUMNS == [*V4_COLUMNS, "pt_date_signflip_reject_rate"]


def test_v5_smoke_cell_runs_and_pins_its_seed_tag(tmp_path: Path) -> None:
    out = tmp_path / "v5.csv"
    args = ["--grid", "v5time", "--reps", "2", "--perms", "19", "--boot", "19", "--log-dir", str(tmp_path)]
    assert main([*args, "--out", str(out)]) == 0
    row = next(csv.DictReader(out.read_text(encoding="utf-8").splitlines()))
    assert list(row) == V5_COLUMNS
    assert 0.0 <= float(row["pt_date_signflip_reject_rate"]) <= 1.0
    strong = run_cell_v2(V2Cell(0, 240, 32, 0.55, 20, "overlap5"), 5, 1, 39, 19, v5=True)
    assert strong["pt_date_signflip_reject_rate"] == 1.0
    weak = run_cell_v2(V2Cell(1, 120, 8, 0.55, 20, "overlap5"), 5, 12, 39, 19, v5=True)
    assert weak["pt_date_signflip_reject_rate"] == pytest.approx(1 / 12, abs=1e-12)


def test_v4_cell_output_is_byte_identical_to_the_one_recorded_before_v5(tmp_path: Path) -> None:
    cell = next(c for c in build_grid_v2("v4") if (c.dates, c.calls, c.p, c.process) == (120, 8, 0.55, "overlap5"))
    row = run_cell_v2(cell, 20261210, 20, 49, 49, v4=True)
    digest = write_csv([row], tmp_path / "v4.csv", V4_COLUMNS)
    assert cell.index == 8
    assert digest == "2bca84d137c90b0a5c99f4fe8717a21b"
