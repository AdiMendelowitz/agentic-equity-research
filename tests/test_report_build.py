from __future__ import annotations

import ast
import csv
import hashlib
import importlib.util
import json
import math
import re
import shutil
import statistics
import sys
from dataclasses import replace
from html.parser import HTMLParser
from pathlib import Path
from types import ModuleType

import pytest
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from aer.demo.control_v3 import CellV3, analyse  # noqa: E402

DATA_DIR = ROOT / "docs" / "data"
EVALUATION_TEXT = (ROOT / "docs" / "evaluation.md").read_text(encoding="utf-8")
MODEL_CARD_TEXT = (ROOT / "docs" / "cards" / "model-card.md").read_text(encoding="utf-8")
DATA_CARD_TEXT = (ROOT / "docs" / "cards" / "data-card.md").read_text(encoding="utf-8")
T_975_19 = 2.093024
V3_HEADER = (
    "signal,seed,gate_passed,model_used,cv_f1_mean,cv_f1_std,model_balanced_accuracy,"
    "oracle_balanced_accuracy,holdout_brier_ensemble,majority_accuracy,label_base_rate,n_oos"
)


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("build_report", ROOT / "docs" / "report" / "build_report.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


build_report = _load()


class _Page(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.lang: str | None = None
        self.headings: list[int] = []
        self.images: list[dict[str, str | None]] = []
        self.external: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = dict(attrs)
        if tag == "html":
            self.lang = a.get("lang")
        if re.fullmatch(r"h[1-6]", tag):
            self.headings.append(int(tag[1]))
        if tag == "img":
            self.images.append(a)
        for key in ("src", "href"):
            value = a.get(key) or ""
            if tag in {"img", "script", "link"} and re.match(r"(https?:)?//", value):
                self.external.append(value)


class _Tables(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.tables: dict[str, list[list[str]]] = {}
        self._table: str | None = None
        self._cell: list[str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "table":
            self._table = dict(attrs).get("id") or None
            if self._table is not None:
                self.tables[self._table] = []
        elif self._table is not None and tag == "tr":
            self.tables[self._table].append([])
        elif self._table is not None and tag == "td":
            self._cell = []

    def handle_data(self, data: str) -> None:
        if self._cell is not None:
            self._cell.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "td" and self._table is not None and self._cell is not None:
            self.tables[self._table][-1].append("".join(self._cell))
            self._cell = None
        elif tag == "table":
            self._table = None


def _control_rows() -> list[dict[str, str]]:
    with (DATA_DIR / "detection_curve.csv").open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _signal(row: dict[str, str]) -> str:
    return f"{float(row['signal']):.2f}"


def _tables(site: Path) -> dict[str, list[list[str]]]:
    parser = _Tables()
    parser.feed((site / "index.html").read_text(encoding="utf-8"))
    return {name: [row for row in rows if row] for name, rows in parser.tables.items()}


def _fisher_two_sided(a: int, b: int, c: int, d: int) -> float:
    n1, n2, k = a + b, c + d, a + c

    def prob(x: int) -> float:
        return math.comb(n1, x) * math.comb(n2, k - x) / math.comb(n1 + n2, k)

    observed = prob(a)
    support = range(max(0, k - n2), min(n1, k) + 1)
    return sum(prob(x) for x in support if prob(x) <= observed * (1 + 1e-9))


@pytest.fixture(scope="module")
def site(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("site")
    build_report.build(out)
    return out


@pytest.fixture(scope="module")
def page(site: Path) -> _Page:
    parsed = _Page()
    parsed.feed((site / "index.html").read_text(encoding="utf-8"))
    return parsed


def test_build_is_byte_identical_across_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GITHUB_SHA", raising=False)
    first = build_report.build(tmp_path / "a").read_bytes()
    second = build_report.build(tmp_path / "b").read_bytes()
    assert first == second


def test_cohort_counts_trace_to_the_data_file() -> None:
    with (DATA_DIR / "eval_recommendation.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    actionable = [r for r in rows if r["recommendation"] != "HOLD"]
    expected = [
        sum(int(r["n_rows"]) for r in rows),
        sum(int(r["n_rows"]) for r in rows if r["recommendation"] == "HOLD"),
        sum(int(r["n_rows"]) for r in actionable),
        sum(int(r["n_rows"]) - int(r["n_resolved"]) for r in actionable),
        sum(int(r["n_resolved"]) for r in actionable),
        sum(int(r["n_synth_correct"]) for r in actionable),
    ]
    steps = build_report.cohort()
    assert [s.count for s in steps] == expected
    assert steps[0].count == steps[1].count + steps[2].count
    assert steps[2].count == steps[3].count + steps[4].count


def test_every_cohort_count_is_on_the_page(site: Path) -> None:
    text = (site / "index.html").read_text(encoding="utf-8")
    for step in build_report.cohort():
        assert f'<td class="n">{step.count:,}</td>' in text


def test_page_structure_is_accessible(page: _Page) -> None:
    assert page.lang == "en"
    assert page.headings.count(1) == 1
    assert page.headings[0] == 1
    assert all(b - a <= 1 for a, b in zip(page.headings, page.headings[1:]))


def test_every_image_has_alt_text_and_ships_with_the_page(site: Path, page: _Page) -> None:
    assert len(page.images) == len(build_report.FIGURES) + len(build_report.svg_rows())
    for img in page.images:
        assert (img.get("alt") or "").strip()
        assert (site / str(img["src"])).is_file()


def test_page_loads_nothing_from_another_origin(page: _Page) -> None:
    assert page.external == []


def test_footer_hashes_every_data_file(site: Path) -> None:
    text = (site / "index.html").read_text(encoding="utf-8")
    for path in sorted(p for p in DATA_DIR.iterdir() if p.is_file()):
        assert f"<code>docs/data/{path.name}</code>" in text
        assert build_report.sha256(path)[:16] in text


def test_commit_comes_from_the_ci_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GITHUB_SHA", "0123456789abcdef0123")
    text = build_report.build(tmp_path).read_text(encoding="utf-8")
    assert "<code>0123456789ab</code>" in text


def test_t_critical_value_for_twenty_seeds_is_pinned() -> None:
    assert build_report.t_critical(20) == pytest.approx(T_975_19, abs=5e-7)


def test_t_interval_needs_at_least_two_values() -> None:
    assert build_report.t_interval([0.5]) is None


def test_interval_half_width_is_t_times_sd_over_root_n() -> None:
    rows = _control_rows()
    summaries = build_report.control()
    assert [s.signal for s in summaries] == sorted({_signal(r) for r in rows}, key=float)
    for summary in summaries:
        group = [r for r in rows if _signal(r) == summary.signal]
        model = [float(r["model_balanced_accuracy"]) for r in group]
        oracle = [float(r["oracle_balanced_accuracy"]) for r in group]
        gap = [o - m for o, m in zip(oracle, model, strict=True)]
        for interval, values in ((summary.model, model), (summary.oracle, oracle), (summary.gap, gap)):
            assert interval is not None
            assert interval.n == len(values) == 20
            half = T_975_19 * statistics.stdev(values) / math.sqrt(len(values))
            assert interval.mean == pytest.approx(statistics.fmean(values), rel=1e-12, abs=1e-12)
            assert interval.high - interval.mean == pytest.approx(half, rel=1e-6, abs=1e-12)
            assert interval.mean - interval.low == pytest.approx(half, rel=1e-6, abs=1e-12)


def test_every_per_seed_value_on_the_page_equals_the_csv(site: Path) -> None:
    tables = _tables(site)
    rows = _control_rows()
    signals = sorted({_signal(r) for r in rows}, key=float)
    assert sorted(name for name in tables if name.startswith("seeds-")) == sorted(f"seeds-{s}" for s in signals)
    for signal in signals:
        group = sorted((r for r in rows if _signal(r) == signal), key=lambda r: int(r["seed"]))
        expected = [
            [
                r["seed"],
                "predicted" if r["gate_predicted"] == "True" else "abstained",
                f"{float(r['model_balanced_accuracy']):.3f}",
                f"{float(r['oracle_balanced_accuracy']):.3f}",
                f"{float(r['oracle_balanced_accuracy']) - float(r['model_balanced_accuracy']):.3f}",
                r["n_oos"],
            ]
            for r in group
        ]
        assert tables[f"seeds-{signal}"] == expected


def test_summary_rows_follow_the_csv(site: Path) -> None:
    rows = _control_rows()
    signals = sorted({_signal(r) for r in rows}, key=float)
    summary_rows = _tables(site)["control-summary"]
    assert [row[0] for row in summary_rows] == signals
    for row, signal in zip(summary_rows, signals, strict=True):
        group = [r for r in rows if _signal(r) == signal]
        model = [float(r["model_balanced_accuracy"]) for r in group]
        centre = statistics.fmean(model)
        half = T_975_19 * statistics.stdev(model) / math.sqrt(len(model))
        predicted = sum(1 for r in group if r["gate_predicted"] == "True")
        assert row[1] == str(len(model))
        assert row[2] == f"{centre:.3f} ({centre - half:.3f} to {centre + half:.3f})"
        assert row[3] == ("yes" if centre - half <= 0.5 <= centre + half else "no")
        assert row[6] == f"{predicted} of {len(group)}"


def test_gate_comparison_matches_an_exact_hypergeometric_sum(site: Path) -> None:
    rows = _control_rows()
    signals = sorted({_signal(r) for r in rows}, key=float)
    counts: list[tuple[int, int]] = []
    for signal in (signals[0], signals[-1]):
        group = [r for r in rows if _signal(r) == signal]
        predicted = sum(1 for r in group if r["gate_predicted"] == "True")
        counts.append((predicted, len(group) - predicted))
    expected = _fisher_two_sided(*counts[0], *counts[1])
    comparison = build_report.gate_comparison(build_report.control())
    assert comparison is not None
    assert comparison.p_value == pytest.approx(expected, rel=1e-9)
    assert f"gives p = {expected:.3f}" in (site / "index.html").read_text(encoding="utf-8")


def test_gate_comparison_pairs_seeds_with_an_exact_mcnemar_test(site: Path) -> None:
    rows = _control_rows()
    signals = sorted({_signal(r) for r in rows}, key=float)
    by_seed = [
        {r["seed"]: r["gate_predicted"] == "True" for r in rows if _signal(r) == s} for s in (signals[0], signals[-1])
    ]
    only_first = sum(1 for seed, a in by_seed[0].items() if a and not by_seed[1][seed])
    only_last = sum(1 for seed, a in by_seed[0].items() if by_seed[1][seed] and not a)
    n = only_first + only_last
    tail = sum(math.comb(n, k) for k in range(min(only_first, only_last) + 1)) / 2**n
    expected = min(1.0, 2 * tail)
    comparison = build_report.gate_comparison(build_report.control())
    assert comparison is not None
    assert comparison.discordant == (only_first, only_last)
    assert comparison.paired_p_value == pytest.approx(expected, rel=1e-9)
    assert f"exact McNemar test, two-sided p = {expected:.3f}" in (site / "index.html").read_text(encoding="utf-8")


def test_unexpected_gate_value_is_rejected() -> None:
    with pytest.raises(KeyError):
        build_report._seed_row(
            {
                "seed": "0",
                "gate_predicted": "true",
                "model_balanced_accuracy": "0.5",
                "oracle_balanced_accuracy": "0.5",
                "n_oos": "1",
            }
        )


def _eval_rows() -> list[dict[str, str]]:
    with (DATA_DIR / "eval_recommendation.csv").open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _optional(value: str) -> float | None:
    return float(value) if value.strip() else None


def _cells_v3() -> list[CellV3]:
    with (DATA_DIR / "detection_curve_v3.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return [
        CellV3(
            signal=float(r["signal"]),
            seed=int(r["seed"]),
            gate_passed=r["gate_passed"] == "True",
            model_used=r["model_used"] or None,
            cv_f1_mean=_optional(r["cv_f1_mean"]),
            cv_f1_std=_optional(r["cv_f1_std"]),
            model_balanced_accuracy=_optional(r["model_balanced_accuracy"]),
            oracle_balanced_accuracy=_optional(r["oracle_balanced_accuracy"]),
            holdout_brier_ensemble=_optional(r["holdout_brier_ensemble"]),
            majority_accuracy=float(r["majority_accuracy"]),
            label_base_rate=float(r["label_base_rate"]),
            n_oos=int(r["n_oos"]),
        )
        for r in rows
    ]


def _verdict_text(zero_signal: bool, verdict: bool | None) -> str:
    if verdict is None:
        return "not evaluated"
    claim = "equivalent to 0.50 within 0.03" if zero_signal else "above 0.50"
    return f"{claim}: met" if verdict else "not met"


def _exploratory_csv(directory: Path, low: float, high: float) -> None:
    metrics = {
        "seeds": 40,
        "first_seed": 2000,
        "per_seed_own_mean": 0.5123,
        "per_seed_own_se": 0.0041,
        "per_seed_unrelated_mean": 0.5087,
        "per_seed_unrelated_se": 0.0039,
        "pooled_own": 0.5010,
        "pooled_own_low": low,
        "pooled_own_high": high,
        "pooled_unrelated": 0.5000,
        "pooled_unrelated_low": 0.4950,
        "pooled_unrelated_high": 0.5050,
        "single_class_cells": 3,
        "follow_index": 1,
    }
    lines = ["metric,value"] + [f"{key},{value}" for key, value in metrics.items()]
    (directory / "exploratory_zero_signal_v3.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_wilson_interval_matches_hand_values() -> None:
    mid = build_report.wilson_interval(50, 100)
    assert mid.mean == pytest.approx(0.5)
    assert mid.low == pytest.approx(0.4038, abs=5e-4)
    assert mid.high == pytest.approx(0.5962, abs=5e-4)
    edge = build_report.wilson_interval(0, 10)
    assert edge.low == pytest.approx(0.0, abs=1e-12)
    assert edge.high == pytest.approx(0.2775, abs=5e-4)


def test_outcome_counts_follow_from_the_directional_scoring_rule() -> None:
    by_rec = {r["recommendation"]: (int(r["n_resolved"]), int(r["n_synth_correct"])) for r in _eval_rows()}
    buy_n, buy_ok = by_rec["BUY"]
    sell_n = by_rec["SELL"][0] + by_rec["AVOID"][0]
    sell_ok = by_rec["SELL"][1] + by_rec["AVOID"][1]
    up, down = build_report.outcome_counts(_eval_rows())
    # a correct BUY and a wrong SELL or AVOID are up moves; a correct SELL or AVOID and a wrong BUY are down moves
    assert up == buy_ok + (sell_n - sell_ok)
    assert down == sell_ok + (buy_n - buy_ok)
    assert up + down == buy_n + sell_n


def test_baselines_match_the_committed_counts() -> None:
    assert build_report.outcome_counts(_eval_rows()) == (279, 350)
    rates = build_report.baselines(_eval_rows())
    assert set(rates) == {"always_bearish", "always_bullish", "class_matched_random"}
    assert rates["always_bearish"] == pytest.approx(350 / 629)
    assert rates["always_bullish"] == pytest.approx(279 / 629)
    assert rates["always_bearish"] + rates["always_bullish"] == pytest.approx(1.0)
    assert rates["class_matched_random"] == pytest.approx((244 / 629) * (279 / 629) + (385 / 629) * (350 / 629))


def test_correction_note_matches_the_committed_data(site: Path) -> None:
    steps = build_report.cohort()
    used = build_report.CORRECTION_ROWS[1]
    assert (used[1], used[2]) == (steps[5].count, steps[4].count)
    gate = list(csv.DictReader((DATA_DIR / "eval_ml_gate.csv").read_text(encoding="utf-8").splitlines()))
    assert (used[3], used[4]) == (
        sum(int(r["n_ml_correct"]) for r in gate),
        sum(int(r["n_ml_resolved"]) for r in gate),
    )
    rows = _tables(site)["correction"]
    assert [r[0] for r in rows] == [rule for rule, *_ in build_report.CORRECTION_ROWS]
    assert rows[1][1] == f"{steps[5].count} of {steps[4].count} ({steps[5].count / steps[4].count:.3f})"


def test_the_scoring_rule_the_baselines_assume_is_the_recorded_one() -> None:
    from aer.evaluation.eval_models import compute_synth_correct

    assert compute_synth_correct("BUY", "UP") is True and compute_synth_correct("BUY", "DOWN") is False
    for bearish in ("SELL", "AVOID"):
        assert compute_synth_correct(bearish, "DOWN") is True and compute_synth_correct(bearish, "UP") is False
    assert compute_synth_correct("HOLD", "UP") is None
    scorer = (ROOT / "src" / "aer" / "evaluation" / "weekly_scorer.py").read_text(encoding="utf-8")
    assert 'actual_direction = "UP" if actual_return > 0 else "DOWN"' in scorer


def test_outcome_counts_need_resolved_calls() -> None:
    empty = [{"recommendation": "BUY", "n_rows": "3", "n_resolved": "0", "n_synth_correct": "0"}]
    with pytest.raises(ValueError):
        build_report.outcome_counts(empty)


def test_design_effect_one_reproduces_the_plain_wilson_interval() -> None:
    plain = build_report.wilson_interval(314, 629)
    first = build_report.design_effect_rows(314, 629)[0]
    assert first.effect == 1
    assert first.interval.low == pytest.approx(plain.low, abs=1e-12)
    assert first.interval.high == pytest.approx(plain.high, abs=1e-12)


def test_design_effect_widens_the_interval_and_divides_the_count() -> None:
    rows = build_report.design_effect_rows(314, 629)
    assert [r.effect for r in rows] == [1, 2, 3, 5, 10]
    widths = [r.interval.high - r.interval.low for r in rows]
    assert all(a < b for a, b in zip(widths, widths[1:]))
    for row in rows:
        assert row.effective_n == pytest.approx(629 / row.effect)
        assert row.contains_chance == (row.interval.low <= 0.5 <= row.interval.high)


def test_baselines_table_shows_exact_counts_and_rates(site: Path) -> None:
    rows = _tables(site)["baselines"]
    assert rows[0] == ["Recorded calls", "314", f"{314 / 629:.3f}"]
    assert rows[1] == ["Always bearish", "350", f"{350 / 629:.3f}"]
    assert rows[2] == ["Always bullish", "279", f"{279 / 629:.3f}"]
    rates = build_report.baselines(_eval_rows())
    assert rows[3] == ["Class-matched random", "n/a", f"{rates['class_matched_random']:.3f}"]
    text = (site / "index.html").read_text(encoding="utf-8")
    assert "always saying down scores higher" in text
    assert "cost band, so a wrong call fixes" in text


def test_control_v3_section_refuses_data_missing_a_preregistered_signal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lines = (DATA_DIR / "detection_curve_v3.csv").read_text(encoding="utf-8").splitlines()
    kept = [lines[0]] + [line for line in lines[1:] if float(line.split(",")[0]) != 0.6]
    assert len(kept) < len(lines)
    (tmp_path / "detection_curve_v3.csv").write_text("\n".join(kept) + "\n", encoding="utf-8")
    monkeypatch.setattr(build_report, "DATA_DIR", tmp_path)
    with pytest.raises(ValueError, match="no rows"):
        build_report.control_v3_section()


def test_design_effect_table_has_one_row_per_effect(site: Path) -> None:
    rows = _tables(site)["design-effect"]
    assert len(rows) == len(build_report.DESIGN_EFFECTS)
    for row, effect in zip(rows, build_report.DESIGN_EFFECTS, strict=True):
        assert row[0] == f"{effect:g}"
        assert row[1] == f"{629 / effect:.1f}"
        assert row[3] in {"yes", "no"}


def test_by_recommendation_table_follows_the_csv(site: Path) -> None:
    rows = _tables(site)["by-recommendation"]
    by_rec = {r["recommendation"]: r for r in _eval_rows()}
    assert [row[0] for row in rows] == ["BUY", "SELL", "AVOID"]
    buy, sell, avoid = (by_rec[k] for k in ("BUY", "SELL", "AVOID"))
    up = int(buy["n_synth_correct"]) + sum(int(r["n_resolved"]) - int(r["n_synth_correct"]) for r in (sell, avoid))
    down = int(buy["n_resolved"]) - int(buy["n_synth_correct"]) + sum(int(r["n_synth_correct"]) for r in (sell, avoid))
    assert (up, down) == (279, 350)
    for row in rows:
        source = by_rec[row[0]]
        resolved, correct = int(source["n_resolved"]), int(source["n_synth_correct"])
        assert row[1] == f"{resolved:,}"
        assert row[2] == f"{correct:,}"
        assert row[3] == f"{correct / resolved:.3f}"
        matching = up if row[0] == "BUY" else down
        assert row[5] == f"{matching / 629:.3f}"
    assert [row[5] for row in rows] == ["0.444", "0.556", "0.556"]
    assert "not adjusted for multiplicity" in (site / "index.html").read_text(encoding="utf-8")


def test_control_v3_primary_rows_follow_the_csv_and_the_preregistered_code(site: Path) -> None:
    cells = _cells_v3()
    result = analyse(cells)
    signals = sorted({c.signal for c in cells})
    rows = _tables(site)["control-v3-primary"]
    assert [row[0] for row in rows] == [f"{s:.2f}" for s in signals]
    for row, signal in zip(rows, signals, strict=True):
        group = [c.model_balanced_accuracy for c in cells if c.signal == signal]
        values = [v for v in group if v is not None]
        endpoint = result["equivalence_zero_signal"] if signal == 0.0 else result["superiority"][signal]
        verdict = endpoint["verdict"]
        assert row[1] == str(len(values))
        assert row[2] == f"{statistics.fmean(values):.3f}"
        assert row[5] == _verdict_text(signal == 0.0, verdict)


def test_control_v3_states_the_seed_count_per_signal(site: Path) -> None:
    cells = _cells_v3()
    counts = {sum(1 for c in cells if c.signal == s) for s in {c.signal for c in cells}}
    assert len(counts) == 1
    text = (site / "index.html").read_text(encoding="utf-8")
    assert f"{counts.pop()} seeds per signal" in text
    assert "Pre-registered primary endpoints" in text
    assert len(_tables(site)["control-v3-secondary"]) == len({c.signal for c in cells})


def test_control_v3_rejects_an_unexpected_gate_value(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    row = "0.000000,1000,true,logistic,0.4,0.1,0.5,0.5,0.3,0.55,0.45,255"
    (tmp_path / "detection_curve_v3.csv").write_text(f"{V3_HEADER}\n{row}\n", encoding="utf-8")
    monkeypatch.setattr(build_report, "DATA_DIR", tmp_path)
    with pytest.raises(KeyError):
        build_report.control_v3_section()


def test_exploratory_section_reports_an_interval_that_contains_chance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _exploratory_csv(tmp_path, low=0.4950, high=0.5070)
    monkeypatch.setattr(build_report, "DATA_DIR", tmp_path)
    text = build_report.exploratory_section()
    assert "contains 0.50" in text
    assert "excludes 0.50" not in text
    assert "0.007 above 0.50" in text
    assert "does not identify the cause" in text
    assert "not pre-registered" in text


def test_exploratory_section_reports_an_interval_that_excludes_chance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _exploratory_csv(tmp_path, low=0.5020, high=0.5200)
    monkeypatch.setattr(build_report, "DATA_DIR", tmp_path)
    text = build_report.exploratory_section()
    assert "excludes 0.50" in text
    assert "contains 0.50" not in text
    assert "3 of 40 cells" in text


def test_exploratory_section_is_empty_when_the_file_is_absent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(build_report, "DATA_DIR", tmp_path)
    assert build_report.exploratory_section() == ""


def test_new_sections_keep_heading_levels_and_order(site: Path, page: _Page) -> None:
    text = (site / "index.html").read_text(encoding="utf-8")
    order = ["lifecycle", "cohort", "evaluation-baselines", "control", "control-v3"]
    if 'id="exploratory-zero-signal"' in text:
        order.append("exploratory-zero-signal")
    order += ["control-seeds", "figures"]
    positions = [text.index(f'<section id="{name}"') for name in order]
    assert positions == sorted(positions)
    assert page.headings[0] == 1
    assert all(b - a <= 1 for a, b in zip(page.headings, page.headings[1:]))


def test_correction_paragraph_quotes_the_corrected_row(site: Path) -> None:
    """The literal cv_f1_mean in the 22 November 2026 correction paragraph equals the corrected data row."""
    with (DATA_DIR / "detection_curve_v3.csv").open(encoding="utf-8", newline="") as handle:
        row = next(r for r in csv.DictReader(handle) if float(r["signal"]) == 0.6 and r["seed"] == "1008")
    text = (site / "index.html").read_text(encoding="utf-8")
    assert f"from 0.665139 to {row['cv_f1_mean']}" in text


TRACE_FILE = ROOT / "docs" / "report" / "traceability.json"
TRACE_SHA256 = "ee0c61ffd48fa6f227b0149efdde9c0e36836bb5eabbe296054ccdd8833dda7e"
TRACE_KEYS = {"figure", "data_files", "producing_function", "regeneration_command", "pinning_test", "report_section"}
TRACE_FORBIDDEN = (re.compile(r":\d+"), re.compile(r"notes/"), re.compile(r"eval\.db"), re.compile(r"[A-Za-z]:\\"))
WILSON_CASES = ((0, 10), (10, 10), (314, 629), (1, 2))
NUMBER = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")
STAGE_IDS = ("data", "features", "model-and-gate", "evaluation", "backtest", "release")


def _trace_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = json.loads(TRACE_FILE.read_text(encoding="utf-8"))
    return rows


def _load_file(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _test_functions(path: Path) -> set[str]:
    return {n.name for n in ast.walk(ast.parse(path.read_text(encoding="utf-8"))) if isinstance(n, ast.FunctionDef)}


def test_traceability_file_is_the_pinned_one() -> None:
    assert hashlib.sha256(TRACE_FILE.read_bytes()).hexdigest() == TRACE_SHA256


def test_traceability_rows_hold_exactly_the_six_keys() -> None:
    rows = _trace_rows()
    assert rows
    for row in rows:
        assert set(row) == TRACE_KEYS, row.get("figure")


def test_traceability_names_resolve() -> None:
    for row in _trace_rows():
        figure_file, _, view = str(row["figure"]).partition("::")
        assert (ROOT / figure_file).is_file(), row["figure"]
        if view:
            assert callable(getattr(_load_file("trace_view", ROOT / figure_file), view)), row["figure"]
        data_files = row["data_files"]
        assert isinstance(data_files, list)
        for data in data_files:
            assert (ROOT / str(data)).is_file(), data
        module_path, symbol = str(row["producing_function"]).split("::")
        module = _load_file(f"trace_{Path(module_path).stem}", ROOT / module_path)
        assert callable(getattr(module, symbol)), row["producing_function"]
        test_path, test_name = str(row["pinning_test"]).split("::")
        assert test_name in _test_functions(ROOT / test_path), row["pinning_test"]


def test_every_svg_has_exactly_one_traceability_row() -> None:
    figures = [str(r["figure"]) for r in _trace_rows() if str(r["figure"]).endswith(".svg")]
    on_disk = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "docs" / "img").glob("*.svg"))
    assert sorted(figures) == on_disk
    assert len(set(figures)) == len(figures)


def test_traceability_values_hold_no_forbidden_content() -> None:
    def values(item: object) -> list[str]:
        if isinstance(item, str):
            return [item]
        if isinstance(item, list):
            return [v for entry in item for v in values(entry)]
        if isinstance(item, dict):
            return [v for entry in item.values() for v in values(entry)]
        return []

    for row in _trace_rows():
        for value in values(row):
            for pattern in TRACE_FORBIDDEN:
                assert not pattern.search(value), (pattern.pattern, value)


def test_forbidden_patterns_catch_each_kind_of_leak() -> None:
    leaks = ("a.py:12", "notes/x", "eval.db", "D:\\data")
    for leak, pattern in zip(leaks, TRACE_FORBIDDEN, strict=True):
        assert pattern.search(leak)


@pytest.mark.parametrize(("k", "n"), WILSON_CASES)
def test_both_wilson_implementations_match_scipy(k: int, n: int) -> None:
    figures = _load_file("build_figures_pin", ROOT / "docs" / "report" / "build_figures.py")
    ci = stats.binomtest(k, n).proportion_ci(confidence_level=0.95, method="wilson")
    low, high = figures.wilson(k, n)
    assert low == pytest.approx(ci.low, abs=1e-9)
    assert high == pytest.approx(ci.high, abs=1e-9)
    interval = build_report.wilson_interval(k, n)
    assert interval.low == pytest.approx(ci.low, abs=1e-9)
    assert interval.high == pytest.approx(ci.high, abs=1e-9)


def _stages(site: Path) -> dict[str, str]:
    text = (site / "index.html").read_text(encoding="utf-8")
    return {
        name: re.search(rf'<details id="stage-{name}"[^>]*>(.*?)</details>', text, re.S).group(1)  # type: ignore[union-attr]
        for name in STAGE_IDS
    }


def _plain(fragment: str) -> str:
    stripped = re.sub(r"<(code|figcaption)>.*?</\1>", " ", fragment, flags=re.S)
    return re.sub(r"\bversions? \d\b(?![.\d])", " ", re.sub(r"<[^>]+>", " ", stripped))


def _numbers(fragment: str) -> set[str]:
    return set(NUMBER.findall(_plain(fragment)))


def _lifecycle_html(site: Path) -> str:
    text = (site / "index.html").read_text(encoding="utf-8")
    return text[text.index('<section id="lifecycle"') : text.index('<section id="cohort"')]


def _wilson(k: int, n: int) -> list[str]:
    ci = stats.binomtest(k, n).proportion_ci(confidence_level=0.95, method="wilson")
    return [f"{ci.low:.3f}", f"{ci.high:.3f}"]


def _csv(name: str) -> list[dict[str, str]]:
    with (DATA_DIR / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _expected_numbers() -> set[str]:
    rec = _csv("eval_recommendation.csv")
    resolved = {r["recommendation"]: int(r["n_resolved"]) for r in rec}
    correct = {r["recommendation"]: int(r["n_synth_correct"]) for r in rec}
    bull, bear = ("BUY",), ("SELL", "AVOID")
    b, bc = sum(resolved[x] for x in bull), sum(correct[x] for x in bull)
    s, sc = sum(resolved[x] for x in bear), sum(correct[x] for x in bear)
    n, k = b + s, bc + sc
    up, down = bc + (s - sc), sc + (b - bc)
    out = {f"{n:,}", f"{k:,}", f"{k / n:.3f}", *_wilson(k, n)}
    out |= {f"{correct[x] / resolved[x]:.3f}" for x in ("BUY", "SELL", "AVOID")}
    out |= {f"{down / n:.3f}", f"{up / n:.3f}", f"{(b / n) * (up / n) + (s / n) * (down / n):.3f}"}
    out |= {"1", "10"}
    gate = _csv("eval_ml_gate.csv")
    total, skipped = sum(int(r["n_rows"]) for r in gate), sum(int(r["n_skipped"]) for r in gate)
    g_n, g_k = sum(int(r["n_ml_resolved"]) for r in gate), sum(int(r["n_ml_correct"]) for r in gate)
    out |= {f"{total:,}", f"{skipped:,}", f"{g_n:,}", f"{g_k:,}", f"{g_k / g_n:.3f}", *_wilson(g_k, g_n)}
    sharpe = _csv("eval_backtest_sharpe.csv")
    out |= {f"{sum(int(r['n_rows']) for r in sharpe):,}", str(len(sharpe))}
    runs = _csv("run_history.csv")
    out |= {str(len(runs)), str(sum(1 for r in runs if r["outcome"] == "complete" and r["exit_code"].strip() == "0"))}
    ledger = [
        json.loads(line)
        for line in (DATA_DIR / "llm_usage.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    out |= {f"{sum(int(m['calls']) for run in ledger for m in run['by_model']):,}", str(len(ledger))}
    v3 = _csv("detection_curve_v3.csv")
    for signal in sorted({r["signal"] for r in v3}, key=float):
        values = [float(r["model_balanced_accuracy"]) for r in v3 if r["signal"] == signal]
        half = stats.t.ppf(0.975, len(values) - 1) * statistics.stdev(values) / math.sqrt(len(values))
        mean = statistics.fmean(values)
        out |= {f"{mean:.3f}", f"{mean - half:.3f}", f"{mean + half:.3f}", f"{float(signal):.2f}", str(len(values))}
    return out | {"0", "95", f"{build_report.CHANCE:.2f}"}


NOTE_SOURCES = (
    (build_report.CORRECTION_17_NOV, (ROOT / "docs" / "cards" / "data-card.md", ROOT / "docs" / "evaluation.md")),
    (build_report.CORRECTION_22_NOV, (ROOT / "docs" / "prereg" / "control-v3-deviations.md",)),
    (build_report.LIMITS[2], (ROOT / "docs" / "evaluation.md",)),
)
TIMELINE_KEYS = {"10 November 2026": "pilot", "15 November 2026": "power_v3", "22 November 2026": "cross-validation"}


def _timeline_lines() -> list[str]:
    lines = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8").splitlines()
    for path in sorted((ROOT / "docs" / "prereg").glob("*.md")):
        lines += path.read_text(encoding="utf-8").splitlines()
    return lines


def test_lifecycle_section_has_six_stages_in_order_after_the_summary(site: Path) -> None:
    text = (site / "index.html").read_text(encoding="utf-8")
    ids = re.findall(r'<details id="stage-([a-z-]+)"', text)
    assert ids == list(STAGE_IDS)
    assert text.index('<section id="lifecycle"') < text.index('<section id="cohort"')
    assert text.count("<details") == 6


def test_every_number_in_the_lifecycle_section_has_a_source(site: Path) -> None:
    section = _lifecycle_html(site)
    expected = _expected_numbers()
    for note, sources in NOTE_SOURCES:
        source_text = "".join(source.read_text(encoding="utf-8") for source in sources)
        for token in _numbers(note):
            assert token in source_text or token in expected, token
            expected.add(token)
    dates = set(TIMELINE_KEYS)
    for date in dates:
        expected |= _numbers(date)
    unsourced = _numbers(section) - expected
    assert not unsourced, sorted(unsourced)


def test_the_headline_values_are_on_the_page(site: Path) -> None:
    section = _plain(_lifecycle_html(site))
    expected = _expected_numbers()
    for value in ("629", "314", "0.499", "46", "0.516", "0.530", "0.565", "120", "64", "128"):
        assert value in expected and value in section, value


def test_timeline_prints_a_date_only_where_a_source_line_states_it(site: Path) -> None:
    text = (site / "index.html").read_text(encoding="utf-8")
    items = re.findall(r"<li>(.*?)</li>", re.search(r'<ol class="timeline">(.*?)</ol>', text, re.S).group(1), re.S)  # type: ignore[union-attr]
    lines = _timeline_lines()
    dated = []
    for item in items:
        match = re.search(r"\d{1,2} [A-Z][a-z]+ 2026", item)
        if match is None:
            assert "issues/1" in item and not re.search(r"January|February|March|April|May|June|July|August", item)
            assert not re.search(r"September|October|November|December|20\d\d", _plain(item))
            continue
        date = match.group(0)
        assert any(date in line and TIMELINE_KEYS[date] in line for line in lines), date
        dated.append(date)
    assert dated == list(TIMELINE_KEYS)


def test_stage_without_a_traceability_row_prints_one_line_and_no_number(site: Path) -> None:
    rows = _trace_rows()
    stages = _stages(site)
    for name in STAGE_IDS:
        label = f"Life cycle: {name.replace('-', ' ')}"
        if any(r["report_section"] == label for r in rows):
            assert "<img" in stages[name]
    assert "<img" not in stages["features"]
    assert (
        re.sub(r"<[^>]+>", "", stages["features"]).replace("Features", "").strip() == build_report.NO_STAGE_EVALUATION
    )
    assert _numbers(stages["features"]) == set()
    assert "<img" not in stages["data"]


def test_the_data_stage_prints_no_number_and_links_to_the_cohort_section(site: Path) -> None:
    data = _stages(site)["data"]
    assert build_report.CORRECTION_17_NOV not in data
    assert 'href="#cohort"' in data
    assert build_report.NO_STAGE_EVALUATION in data
    assert _numbers(data) <= {"1"}


def test_the_correction_notes_keep_their_wording(site: Path) -> None:
    text = (site / "index.html").read_text(encoding="utf-8")
    assert text.count(build_report.CORRECTION_17_NOV) == 1
    assert text.count(build_report.CORRECTION_22_NOV) == 2
    assert "Correction, 17 November 2026." in build_report.CORRECTION_17_NOV
    assert "Correction of 22 November 2026" in build_report.CORRECTION_22_NOV


def test_backtest_stage_calls_the_figure_a_private_performance_distribution(site: Path) -> None:
    stage = _stages(site)["backtest"]
    plain = _plain(stage)
    assert (
        "This figure counts rows per Sharpe-ratio bin from the private backtesting step. It is a performance "
        "distribution; the public tree cannot rebuild it." in plain
    )
    assert "states no return and no performance" not in plain
    assert not re.search(r"mean|average|annuali[sz]ed|\bper year\b", plain, re.I)
    assert _numbers(stage) <= _expected_numbers()
    assert "backtest_sharpe_distribution.svg" in stage


def test_every_trace_figure_sits_in_its_stage_with_its_pinning_test(site: Path) -> None:
    stages = _stages(site)
    for row in _trace_rows():
        figure = str(row["figure"])
        if not figure.endswith(".svg") or figure.endswith(
            (".dark.svg", "/banner.svg", "/banner.dark.svg")
        ):  # README-only files
            continue
        name = str(row["report_section"]).removeprefix("Life cycle: ").replace(" ", "-")
        stage = stages[name]
        assert f'src="img/{Path(str(row["figure"])).name}"' in stage
        assert str(row["pinning_test"]) in stage


def test_lifecycle_figures_ship_with_the_page(site: Path) -> None:
    for name in build_report.lifecycle_figures():
        assert (site / "img" / name).is_file()


def test_lifecycle_section_refuses_an_unknown_stage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rows = _trace_rows()
    rows[0] = {**rows[0], "report_section": "Life cycle: elsewhere"}
    bad = tmp_path / "traceability.json"
    bad.write_text(json.dumps(rows), encoding="utf-8")
    monkeypatch.setattr(build_report, "TRACEABILITY_FILE", bad)
    with pytest.raises(ValueError, match="not usable"):
        build_report.lifecycle_section()


def test_stage_strip_links_every_stage_and_scripts_stay_in_the_evaluation_section(site: Path) -> None:
    text = (site / "index.html").read_text(encoding="utf-8")
    sources = re.findall(r"<script([^>]*)>", text)
    assert [s for s in sources if "src=" in s] == [' src="plotly.min.js"']
    assert "<script" not in text[: text.index('<section id="evaluation"')].lower()
    assert "<script" not in text[text.index('<section id="lifecycle"') :].lower()
    links = re.findall(r'<nav id="stage-strip"[^>]*>.*?</nav>', text, re.S)
    assert len(links) == 1
    assert re.findall(r'href="#stage-([a-z-]+)"', links[0]) == list(STAGE_IDS)
    for name in STAGE_IDS:
        assert f'<details id="stage-{name}"' in text
    assert re.search(r"hidden|display:\s*none", text) is None
    assert re.search(r"<summary>[^<]+</summary>", text)
    release = re.search(r'<details id="stage-release".*?</details>', text, re.S)
    assert release is not None
    assert _numbers(release.group(0)) == _numbers(_stages(site)["release"])


def _own_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for source in DATA_DIR.iterdir():
        if source.is_file():
            shutil.copyfile(source, tmp_path / source.name)
    monkeypatch.setattr(build_report, "DATA_DIR", tmp_path)
    return tmp_path


def _recommendation_rows(all_correct: bool) -> str:
    lines = ["recommendation,n_rows,n_resolved,n_synth_correct"]
    for r in _csv("eval_recommendation.csv"):
        correct = r["n_resolved"] if all_correct else r["n_synth_correct"]
        lines.append(f"{r['recommendation']},{r['n_rows']},{r['n_resolved']},{correct}")
    return "\n".join(lines) + "\n"


def _recorded_interval(all_correct: bool) -> tuple[int, int, list[str]]:
    rows = [r for r in _csv("eval_recommendation.csv") if r["recommendation"] != "HOLD"]
    n = sum(int(r["n_resolved"]) for r in rows)
    k = n if all_correct else sum(int(r["n_synth_correct"]) for r in rows)
    return n, k, _wilson(k, n)


def test_the_paired_sentence_follows_the_paired_p_value(monkeypatch: pytest.MonkeyPatch) -> None:
    summaries = build_report.control()
    real = build_report.gate_comparison(summaries)
    assert real is not None
    assert real.paired_p_value >= 0.05
    assert "found no clear change in how often the gate passed" in build_report._gate_note(summaries)
    for p_value, phrase in ((0.01, "found a clear change"), (0.05, "found no clear change")):
        monkeypatch.setattr(build_report, "gate_comparison", lambda s, p=p_value: replace(real, paired_p_value=p))
        assert phrase in build_report._gate_note(summaries)


def test_the_side_by_side_verdict_follows_the_recorded_interval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    n, k, (low, high) = _recorded_interval(all_correct=False)
    expected = "contains" if float(low) <= 0.5 <= float(high) else "excludes"
    assert f"the interval {expected} 0.50" in build_report._side_by_side()
    data = _own_data(tmp_path, monkeypatch)
    (data / "eval_recommendation.csv").write_text(_recommendation_rows(all_correct=True), encoding="utf-8")
    _, _, (low, high) = _recorded_interval(all_correct=True)
    assert float(low) > 0.5
    flipped = build_report._side_by_side()
    assert "the interval excludes 0.50" in flipped
    assert "the interval contains 0.50" not in flipped


def test_the_design_effect_sentence_follows_every_interval(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    n, k, _ = _recorded_interval(all_correct=False)
    effects = [r.effect for r in build_report.design_effect_rows(k, n)]
    contained = all(
        float(_wilson(round(k / e), round(n / e))[0]) <= 0.5 <= float(_wilson(round(k / e), round(n / e))[1])
        for e in effects
    )
    assert contained
    assert "every interval still contains 0.50" in build_report._evaluation_result()
    data = _own_data(tmp_path, monkeypatch)
    (data / "eval_recommendation.csv").write_text(_recommendation_rows(all_correct=True), encoding="utf-8")
    flipped = build_report._evaluation_result()
    assert "not every interval contains 0.50" in flipped
    assert "every interval still contains" not in flipped


def test_the_ml_gate_credits_the_recorded_predictions_not_one_model(site: Path) -> None:
    wording = "carry the LightGBM member's direction, or the selected model's for any recorded before the two-model"
    text = (site / "index.html").read_text(encoding="utf-8").replace("&#x27;", "'")
    assert "recorded LightGBM direction" not in text
    assert wording in text
    assert wording in build_report._model_gate_result()
    ml_alt = dict(build_report.FIGURES)["ml_gate.svg"]
    assert wording in ml_alt
    assert wording in EVALUATION_TEXT
    assert (
        "carry the LightGBM member's direction when they were recorded with the two-model ensemble" in MODEL_CARD_TEXT
    )


def test_the_recommendation_file_must_have_its_header(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data = _own_data(tmp_path, monkeypatch)
    text = (data / "eval_recommendation.csv").read_text(encoding="utf-8")
    (data / "eval_recommendation.csv").write_text(text.replace("n_rows", "rows", 1), encoding="utf-8")
    with pytest.raises(ValueError, match="unexpected header"):
        build_report.read_csv("eval_recommendation.csv")
    with pytest.raises(ValueError, match="unexpected header"):
        build_report.cohort()


def test_the_recommendation_file_must_hold_exactly_the_four_labels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = _own_data(tmp_path, monkeypatch)
    text = (data / "eval_recommendation.csv").read_text(encoding="utf-8")
    (data / "eval_recommendation.csv").write_text(text.replace("AVOID", "STRONG_BUY", 1), encoding="utf-8")
    with pytest.raises(ValueError, match="unexpected recommendation labels"):
        build_report.cohort()
    (data / "eval_recommendation.csv").write_text(text + "WATCH,1,0,0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unexpected recommendation labels"):
        build_report.cohort()


def test_the_gate_comparison_refuses_different_seed_ids(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data = _own_data(tmp_path, monkeypatch)
    lines = (data / "detection_curve.csv").read_text(encoding="utf-8").splitlines()
    header = lines[0].split(",")
    last_signal = max({line.split(",")[0] for line in lines[1:]}, key=float)
    out = [lines[0]]
    for line in lines[1:]:
        cells = line.split(",")
        if cells[0] == last_signal and cells[header.index("seed")] == "0":
            cells[header.index("seed")] = "999"
        out.append(",".join(cells))
    (data / "detection_curve.csv").write_text("\n".join(out) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="same seed ids"):
        build_report.gate_comparison(build_report.control())


def test_the_data_card_lists_the_literals_and_the_universe_rule() -> None:
    for literal in ("10 November 2026", "15 November 2026", "22 November 2026", "46 seeds per signal strength"):
        assert literal in DATA_CARD_TEXT
    assert (
        "The universe is 50 widely followed US-listed names adopted by the author in the predecessor private "
        "project, plus SolarEdge (SEDG) added by the author. The selection date was not recorded. The list was "
        "chosen with knowledge of market attention at the time, so results speak for these names only."
    ) in DATA_CARD_TEXT
    assert "row unit and window not recorded in the public tree" in DATA_CARD_TEXT
    assert "209 ticker-days" in DATA_CARD_TEXT


def test_traceability_table_lists_every_light_figure_with_its_data_files(site: Path) -> None:
    text = (site / "index.html").read_text(encoding="utf-8")
    table = text.split('<section id="traceability">', 1)[1].split("</section>", 1)[0]
    rows = build_report.svg_rows()
    assert rows and table.count("<tr><td>") == len(rows)
    for row in rows:
        assert f"<code>{Path(row['figure']).name}</code>" in table
        for data in row["data_files"]:
            assert f"<code>{data}</code>" in table, (row["figure"], data)
