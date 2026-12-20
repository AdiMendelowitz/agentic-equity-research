"""Schema, range and cell-content contracts for the six scored evaluation aggregates in docs/data."""

from __future__ import annotations

import csv
import math
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "docs" / "data"

COLUMNS: dict[str, tuple[str, ...]] = {
    "eval_contract_rows.csv": ("row", "metric", "n", "estimate", "interval_low", "interval_high", "method", "label"),
    "eval_baselines.csv": ("baseline", "n_rows", "n_correct"),
    "eval_gate_value.csv": ("gate_state", "n_rows", "n_correct"),
    "eval_risk_coverage.csv": ("coverage_bin", "n_rows", "n_correct"),
    "eval_design_effect.csv": ("design_effect_estimate", "interval_low", "interval_high", "n_blocks"),
    "eval_edge_bounds.csv": (
        "design_effect",
        "comparison",
        "estimate",
        "interval_low",
        "interval_high",
        "largest_edge_excluded",
        "power_at_0_55",
    ),
}
LABELS = {"primary", "secondary", "exploratory", "descriptive"}
FORBIDDEN_COLUMN_WORDS = ("ticker", "symbol", "week", "date")
INTEGER_COLUMNS = {"n", "n_rows", "n_blocks"}
TEXT_COLUMNS = {"row", "metric", "method", "label", "baseline", "gate_state", "comparison"}
# Contract rows whose estimate and interval are a share or a rate.
RATE_METRIC = re.compile(r"(hit rate|balanced accuracy|attenuation factor|Brier score|ROC-AUC)$|^reliability bin")
CELL_RULES: dict[str, re.Pattern[str]] = {
    "hex": re.compile(r"\b(?=[0-9a-f]*[0-9])(?=[0-9a-f]*[a-f])[0-9a-f]{7,64}\b"),
    "notes": re.compile(r"notes", re.IGNORECASE),
    "private": re.compile(r"private_", re.IGNORECASE),
    "run_folder": re.compile(r"eval-2026", re.IGNORECASE),
    "store": re.compile(r"\.db", re.IGNORECASE),
    "path": re.compile(r"\S[/\\]\S"),
}


def cell_hits(cell: str) -> list[str]:
    return [name for name, rule in CELL_RULES.items() if rule.search(cell)]


def _number(value: str) -> float | None:
    return None if value == "" else float(value)


def problems(path: Path) -> list[str]:
    """Every contract breach in one aggregate file; empty when the file meets its contract."""
    out: list[str] = []
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        header = tuple(reader.fieldnames or ())
    if header != COLUMNS[path.name]:
        return [f"header {header}"]
    out += [f"forbidden column {c}" for c in header for w in FORBIDDEN_COLUMN_WORDS if w in c.lower()]
    for i, row in enumerate(rows, start=2):
        out += [f"line {i} {col}: {hit}" for col, cell in row.items() for hit in cell_hits(cell)]
        numbers: dict[str, float | None] = {}
        for col, cell in row.items():
            if col in TEXT_COLUMNS:
                continue
            try:
                numbers[col] = _number(cell)
            except ValueError:
                out.append(f"line {i} {col}: not a number {cell!r}")
                continue
            value = numbers[col]
            if value is not None and not math.isfinite(value):
                out.append(f"line {i} {col}: not finite")
            if col in INTEGER_COLUMNS and (value is None or value != int(value) or value < 0):
                out.append(f"line {i} {col}: not an integer at least 0")
        if "label" in row and row["label"] not in LABELS:
            out.append(f"line {i} label {row['label']!r}")
        low, est, high = numbers.get("interval_low"), numbers.get("estimate"), numbers.get("interval_high")
        if low is not None and est is not None and high is not None and not low <= est <= high:
            out.append(f"line {i}: interval does not hold the estimate")
        shares = [c for c in ("power_at_0_55", "coverage_bin") if c in numbers]
        if path.name == "eval_contract_rows.csv" and (
            RATE_METRIC.search(row["metric"]) or row["method"] == "count and share"
        ):
            shares += ["estimate", "interval_low", "interval_high"]
        if path.name == "eval_edge_bounds.csv" and row["comparison"].startswith("row 2"):
            shares += ["estimate", "interval_low", "interval_high"]
        for col in shares:
            value = numbers.get(col)
            if value is not None and not 0 <= value <= 1:
                out.append(f"line {i} {col}: {value} outside [0, 1]")
        correct, total = numbers.get("n_correct"), numbers.get("n_rows")
        if correct is not None and total is not None and not 0 <= correct <= total:
            out.append(f"line {i}: n_correct outside [0, n_rows]")
    return out


@pytest.mark.parametrize("name", sorted(COLUMNS))
def test_published_aggregate_meets_its_contract(name: str) -> None:
    assert problems(DATA_DIR / name) == []


@pytest.mark.parametrize(
    "cell,rule",
    [
        ("a3f9c01", "hex"),
        ("see notes", "notes"),
        ("private_dev", "private"),
        ("eval-20260101", "run_folder"),
        ("store.db", "store"),
        ("docs/data", "path"),
        ("a\\b", "path"),
    ],
)
def test_each_cell_rule_catches_its_planted_cell(cell: str, rule: str) -> None:
    assert rule in cell_hits(cell)


@pytest.mark.parametrize("cell", ["runner code; error rate x (n + 1) / (2 n)", "0.01064302239", "1234567", "deadbee"])
def test_division_with_spaces_and_plain_numbers_pass(cell: str) -> None:
    assert cell_hits(cell) == []


def test_contract_breaches_are_reported(tmp_path: Path) -> None:
    bad = tmp_path / "eval_edge_bounds.csv"
    bad.write_text(
        ",".join(COLUMNS["eval_edge_bounds.csv"]) + "\n1,row 2 against 0.50,0.6,0.7,0.8,0.1,1.2\n", encoding="utf-8"
    )
    found = problems(bad)
    assert any("interval does not hold" in p for p in found)
    assert any("power_at_0_55" in p for p in found)
    renamed = tmp_path / "eval_gate_value.csv"
    renamed.write_text("gate_state,n_rows,trade_date\nx,1,0\n", encoding="utf-8")
    assert problems(renamed) == ["header ('gate_state', 'n_rows', 'trade_date')"]
