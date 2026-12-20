"""Pins the Plotly figure module: plotted values equal their CSV, each view carries P or E with an interval or a stated
reason and a traceability row, builds are byte-identical, and no view reads a forbidden column."""

from __future__ import annotations

import csv
import importlib.util
import json
import re
from collections import Counter
from pathlib import Path

import pytest

pytest.importorskip("plotly")

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "docs" / "data"
FORBIDDEN = re.compile(r"ticker|week|date|symbol", re.IGNORECASE)

_spec = importlib.util.spec_from_file_location("figures_plotly", ROOT / "docs" / "report" / "figures_plotly.py")
assert _spec is not None and _spec.loader is not None
fp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fp)

EVAL_FILES = {
    "eval_contract_rows.csv",
    "eval_baselines.csv",
    "eval_gate_value.csv",
    "eval_risk_coverage.csv",
    "eval_design_effect.csv",
    "eval_edge_bounds.csv",
}
VIEW_KEYS = [(stage, i) for stage in fp.STAGES for i in range(len(fp.stage_views(stage, DATA_DIR, DATA_DIR)))]


def build(stage: str, i: int) -> object:
    view, paths = fp.stage_views(stage, DATA_DIR, DATA_DIR)[i]
    return view(*paths)


def rows(path: Path) -> list[dict[str, str]]:
    return list(csv.DictReader(path.read_text(encoding="utf-8").splitlines()))


def floats(values: object) -> list[float]:
    return [float(v) for v in values]  # type: ignore[attr-defined]


def test_every_stage_has_a_view_and_the_six_eval_files_are_all_drawn() -> None:
    assert fp.STAGES == ("data and labels", "features and EDA", "model and gate", "evaluation", "backtest", "release")
    for stage in fp.STAGES:
        assert fp.stage_views(stage, DATA_DIR, DATA_DIR)
    drawn = {p.name for _, paths in fp.stage_views("evaluation", DATA_DIR, DATA_DIR) for p in paths}
    assert EVAL_FILES <= drawn


def test_evaluation_page_opens_with_the_banner_and_the_row_1_bound_view() -> None:
    assert fp.EVAL_BANNER == (
        "Exploratory evaluation: one out-of-sample block, reported as bounds and descriptives; "
        "no hypothesis test is reported for this fold."
    )
    assert fp.BOUND_CAVEAT == (
        "These limits are sensitivity ranges under an assumed design effect and a normal approximation; "
        "with one block, their coverage has not been established."
    )
    assert fp.BOUND_VIEWS == (fp.fig_edge_bounds, fp.fig_hit_rate_bounds)
    first_view, _ = fp.stage_views("evaluation", DATA_DIR, DATA_DIR)[0]
    assert first_view is fp.fig_edge_bounds
    page = (ROOT / "app" / "_common.py").read_text(encoding="utf-8")
    assert "fp.EVAL_BANNER" in page
    assert page.index("fp.EVAL_BANNER") < page.index("st.plotly_chart")
    assert "fp.BOUND_VIEWS" in page and page.index("st.plotly_chart") < page.index("fp.BOUND_CAVEAT")


def test_every_app_page_renders_its_stage() -> None:
    pages = sorted((ROOT / "app" / "pages").glob("*.py"))
    stages = [re.search(r'render\("([^"]+)"\)', p.read_text(encoding="utf-8")).group(1) for p in pages]  # type: ignore[union-attr]
    assert stages == list(fp.STAGES)


@pytest.mark.parametrize("stage,i", VIEW_KEYS)
def test_every_view_spec_is_complete(stage: str, i: int) -> None:
    key, fig = f"{stage}:{i}", build(stage, i)
    meta = fig.layout.meta  # type: ignore[attr-defined]
    assert meta["label"] in ("P", "E"), key
    for field in ("interval", "alt", "n", "denominator", "trace_row", "producing_function"):
        assert str(meta[field]).strip(), (key, field)
    assert f"n = {meta['n']}" in fig.layout.title.text  # type: ignore[attr-defined]
    assert meta["denominator"] in fig.layout.title.text  # type: ignore[attr-defined]
    assert callable(getattr(fp, meta["producing_function"].split("::")[1]))
    trace_rows = {r["figure"] for r in json.loads((ROOT / "docs/report/traceability.json").read_text(encoding="utf-8"))}
    assert meta["trace_row"] in trace_rows, key
    assert not [c for c in meta["columns"] if FORBIDDEN.search(c)], key
    for trace in fig.data:  # type: ignore[attr-defined]
        colour = getattr(getattr(trace, "marker", None), "color", None)
        assert colour is None or colour in fp.PALETTE.values(), (key, colour)


@pytest.mark.parametrize("stage,i", VIEW_KEYS)
def test_two_builds_are_byte_identical(stage: str, i: int) -> None:
    key = f"{stage}:{i}"
    div_id = "aer-" + re.sub(r"\W+", "-", key)
    first = fp.to_html(build(stage, i), div_id)  # type: ignore[arg-type]
    second = fp.to_html(build(stage, i), div_id)  # type: ignore[arg-type]
    assert first == second
    assert f'id="{div_id}"' in first
    assert "aria-label=" in first
    assert len(first) < 200_000, "plotly.js must not be inlined"


def test_recommendation_counts_equal_csv() -> None:
    fig = fp.fig_label_coverage(DATA_DIR / "eval_recommendation.csv")
    src = rows(DATA_DIR / "eval_recommendation.csv")
    assert list(fig.data[0].x) == [r["recommendation"] for r in src]
    assert list(fig.data[0].y) == [int(r["n_rows"]) for r in src]
    assert list(fig.data[1].y) == [int(r["n_resolved"]) for r in src]


def test_v3_points_equal_csv() -> None:
    fig = fp.fig_synthetic_detection(DATA_DIR / "detection_curve_v3.csv")
    src = rows(DATA_DIR / "detection_curve_v3.csv")
    assert floats(fig.data[0].x) == [float(r["signal"]) for r in src]
    assert floats(fig.data[0].y) == [float(r["model_balanced_accuracy"]) for r in src]


def test_ml_gate_counts_equal_csv() -> None:
    fig = fp.fig_ml_gate(DATA_DIR / "eval_ml_gate.csv")
    src = rows(DATA_DIR / "eval_ml_gate.csv")
    assert list(fig.data[0].x) == [r["cv_f1_bin"] for r in src]
    assert list(fig.data[0].y) == [int(r["n_skipped"]) for r in src]
    assert list(fig.data[1].y) == [int(r["n_rows"]) - int(r["n_skipped"]) for r in src]


def test_calibration_rates_equal_csv() -> None:
    fig = fp.fig_calibration(DATA_DIR / "eval_calibration.csv")
    src = rows(DATA_DIR / "eval_calibration.csv")
    assert list(fig.data[0].x) == [r["conviction_bin"] for r in src]
    assert floats(fig.data[0].y) == [int(r["n_correct"]) / int(r["n_resolved"]) for r in src]


def test_sharpe_counts_equal_csv_in_bin_order() -> None:
    fig = fp.fig_sharpe(DATA_DIR / "eval_backtest_sharpe.csv")
    src = sorted(rows(DATA_DIR / "eval_backtest_sharpe.csv"), key=lambda r: float(r["sharpe_bin"]))
    assert list(fig.data[0].x) == [r["sharpe_bin"] for r in src]
    assert list(fig.data[0].y) == [int(r["n_rows"]) for r in src]


def test_run_outcome_counts_equal_csv() -> None:
    fig = fp.fig_run_outcomes(DATA_DIR / "run_history.csv")
    counts = Counter(r["outcome"] for r in rows(DATA_DIR / "run_history.csv"))
    assert dict(zip(fig.data[0].x, fig.data[0].y, strict=True)) == dict(counts)
    assert "run_date" not in fig.layout.meta["columns"]


@pytest.mark.parametrize(
    "view,name",
    [
        ("fig_baselines", "eval_baselines.csv"),
        ("fig_gate_value", "eval_gate_value.csv"),
        ("fig_risk_coverage", "eval_risk_coverage.csv"),
    ],
)
def test_rate_views_equal_csv(view: str, name: str) -> None:
    fig = getattr(fp, view)(DATA_DIR / name)
    src = rows(DATA_DIR / name)
    assert list(fig.data[0].x) == [next(iter(r.values())) for r in src]
    assert floats(fig.data[0].y) == [float(r["n_correct"]) / int(r["n_rows"]) for r in src]
    assert fig.layout.meta["n"] == max(int(r["n_rows"]) for r in src)


def test_contract_rows_table_equals_csv() -> None:
    fig = fp.fig_contract_rows(DATA_DIR / "eval_contract_rows.csv")
    src = rows(DATA_DIR / "eval_contract_rows.csv")
    assert list(fig.data[0].header.values) == list(fp.CONTRACT_COLUMNS)
    assert [list(column) for column in fig.data[0].cells.values] == [[r[c] for r in src] for c in fp.CONTRACT_COLUMNS]


def test_design_effect_equals_csv() -> None:
    fig = fp.fig_design_effect(DATA_DIR / "eval_design_effect.csv")
    (src,) = rows(DATA_DIR / "eval_design_effect.csv")
    assert floats(fig.data[0].y) == [float(src["design_effect_estimate"])]
    assert fig.layout.meta["n"] == int(src["n_blocks"])
    if src["interval_low"] == "":
        assert fig.data[0].error_y.array is None
        assert "no interval" in fig.layout.meta["interval"]


@pytest.mark.parametrize("view,row", [("fig_edge_bounds", "1"), ("fig_hit_rate_bounds", "2")])
def test_bound_views_equal_csv_and_show_the_row_n(view: str, row: str) -> None:
    fig = getattr(fp, view)(DATA_DIR / "eval_edge_bounds.csv", DATA_DIR / "eval_contract_rows.csv")
    src = [r for r in rows(DATA_DIR / "eval_edge_bounds.csv") if r["comparison"].startswith(f"row {row} ")]
    contract = next(r for r in rows(DATA_DIR / "eval_contract_rows.csv") if r["row"] == row)
    assert src and fig.layout.meta["n"] == int(contract["n"])
    (trace,) = fig.data
    assert list(trace.x) == [f"D = {r['design_effect']}" for r in src]
    assert floats(trace.y) == [float(r["estimate"]) for r in src]
    assert floats(trace.error_y.array) == [float(r["interval_high"]) - float(r["estimate"]) for r in src]
    assert floats(trace.error_y.arrayminus) == [float(r["estimate"]) - float(r["interval_low"]) for r in src]
    assert [c[0] for c in trace.customdata] == [r["largest_edge_excluded"] for r in src]
