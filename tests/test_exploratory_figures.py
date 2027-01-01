"""The exploratory charts draw, and their captions quote, numbers recomputed here from the committed files."""

from __future__ import annotations

import csv
import importlib.util
import json
import math
import re
import statistics
import sys
from collections.abc import Callable, Iterator
from datetime import date, timedelta
from pathlib import Path
from types import ModuleType

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.figure import Figure
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "docs" / "data"
README = (ROOT / "README.md").read_text(encoding="utf-8")
EVALUATION = (ROOT / "docs" / "evaluation.md").read_text(encoding="utf-8")


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "build_figures_exploratory", ROOT / "docs" / "report" / "build_figures.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


bf = _load()


@pytest.fixture
def draw() -> Iterator[Callable[[str], tuple[Figure, list[str]]]]:
    """Build a figure by function name and return it with every string it draws."""

    def build(name: str) -> tuple[Figure, list[str]]:
        fig = getattr(bf, name)()
        texts = [t.get_text() for t in fig.texts] + [t.get_text() for ax in fig.axes for t in ax.texts]
        return fig, texts

    yield build
    plt.close("all")


def _rows(name: str) -> list[dict[str, str]]:
    return list(csv.DictReader((DATA / name).read_text(encoding="utf-8").splitlines()))


def _contract() -> dict[str, dict[str, str]]:
    return {r["metric"]: r for r in _rows("eval_contract_rows.csv")}


def _control(signal: float | None = None) -> list[dict[str, str]]:
    rows = _rows("detection_curve_v3.csv")
    return [r for r in rows if signal is None or float(r["signal"]) == signal]


def _accuracy(rows: list[dict[str, str]]) -> list[float]:
    return [float(r["model_balanced_accuracy"]) for r in rows]


def _ledger() -> dict[date, dict[str, int]]:
    days: dict[date, dict[str, int]] = {}
    for line in (DATA / "llm_usage.jsonl").read_text(encoding="utf-8").splitlines():
        run = json.loads(line)
        calls = days.setdefault(date.fromisoformat(run["ts"][:10]), {})
        for entry in run["by_model"]:
            calls[entry["provider"]] = calls.get(entry["provider"], 0) + entry["calls"]
    return days


def _caption(page: str, heading: str) -> str:
    """The text under one chart heading, on one line."""
    section = page.split(f"### {heading}\n", 1)[1]
    return " ".join(re.split(r"\n#{2,3} ", section, maxsplit=1)[0].split())


def _pct(value: float) -> str:
    return f"{100 * value:.0f}%"


def test_later_block_split_reproduces_the_published_mcc_and_hit_rate() -> None:
    rows = _contract()
    split = bf.block_direction()
    assert (split.buy_rose, split.buys, split.other_rose, split.others) == (7, 31, 71, 165)
    tp, fp = split.buy_rose, split.buys - split.buy_rose
    fn, tn = split.other_rose, split.others - split.other_rose
    mcc = (tp * tn - fp * fn) / math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    assert mcc == pytest.approx(float(rows["pooled MCC"]["estimate"]), abs=1e-9)
    assert (tp + tn) / 196 == pytest.approx(float(rows["hit rate"]["estimate"]), abs=1e-9)


def test_direction_chart_draws_the_published_counts(draw: Callable[[str], tuple[Figure, list[str]]]) -> None:
    fig, texts = draw("fig_calls_direction")
    rows = {r["recommendation"]: r for r in _rows("eval_recommendation.csv")}
    buys = int(rows["BUY"]["n_resolved"])
    rose_after_buy = int(rows["BUY"]["n_synth_correct"])
    others = sum(int(rows[k]["n_resolved"]) for k in ("SELL", "AVOID"))
    rose_after_other = others - sum(int(rows[k]["n_synth_correct"]) for k in ("SELL", "AVOID"))
    for k, n in ((rose_after_buy, buys), (rose_after_other, others), (7, 31), (71, 165)):
        assert f"{_pct(k / n)} ({k} of {n})" in texts
    parts = [float(_contract()[f"{k} mean"]["estimate"]) for k in ("within-date", "between-date", "fold-wide")]
    assert [bar.get_width() for bar in fig.axes[2].patches] == pytest.approx(parts)
    assert parts[0] + parts[1] == pytest.approx(parts[2], abs=1e-9)
    caption = _caption(README, 'Its "buy" calls did not pick the prices that rose')
    assert rose_after_buy / buys < rose_after_other / others and 7 / 31 < 71 / 165
    assert "In both samples it sits to the left" in caption and 'only 31 "buy" calls' in caption


def test_gate_score_chart_draws_the_recomputed_shares(draw: Callable[[str], tuple[Figure, list[str]]]) -> None:
    fig, texts = draw("fig_gate_scores")
    gate = _rows("eval_ml_gate.csv")
    total = sum(int(r["n_rows"]) for r in gate)
    live = [int(r["n_rows"]) / total for r in gate]
    live_mean = sum(float(r["cv_f1_bin"]) * int(r["n_rows"]) for r in gate) / total
    noise, strong = ([float(r["cv_f1_mean"]) for r in _control(s)] for s in (0.0, 0.6))
    panels = fig.axes[1:]
    assert [bar.get_height() for bar in panels[1].patches] == pytest.approx(live)
    for panel, scores in ((panels[0], noise), (panels[2], strong)):
        for bar in panel.patches:
            centre = bar.get_x() + bar.get_width() / 2
            inside = [s for s in scores if centre - 0.025 <= s < centre + 0.025]
            assert bar.get_height() == pytest.approx(len(inside) / len(scores))
        assert sum(bar.get_height() for bar in panel.patches) == pytest.approx(1)
    means = [statistics.fmean(noise), live_mean, statistics.fmean(strong)]
    assert [t for t in texts if t.startswith("average")] == [f"average {m:.2f}" for m in means]
    caption = _caption(README, "To the model, real prices look like noise")
    for quoted in (f"score {live_mean:.2f} on average", f"the {means[0]:.2f} that pure", f"the {means[2]:.2f} of a"):
        assert quoted in caption
    assert f"{sum(int(r['n_skipped']) for r in gate):,} of {total:,} real rows" in caption
    refused = sum(r["gate_passed"] == "False" for r in _control(0.0))
    assert f"{refused} of {len(noise)} fits on pure noise" in caption


def test_supplier_chart_draws_the_ledger_and_the_history(draw: Callable[[str], tuple[Figure, list[str]]]) -> None:
    fig, texts = draw("fig_supplier_change")
    ledger = _ledger()
    history = {date.fromisoformat(r["run_date"]): r["exit_code"] for r in _rows("run_history.csv")}
    span = (max(history) - min(history)).days + 1
    weekdays = [d for d in (min(history) + timedelta(i) for i in range(span)) if d.weekday() < 5]
    paid = [ledger.get(d, {}).get("anthropic", 0) for d in weekdays]
    free = [sum(ledger.get(d, {}).values()) - p for d, p in zip(weekdays, paid, strict=True)]
    heights = [bar.get_height() for bar in fig.axes[1].patches]
    assert heights == free + [p for p in paid if p]

    last = max(d for d, calls in ledger.items() if calls.get("nvidia_nim"))
    assert last == date(2026, 10, 19)
    first_after = min(d for d, calls in ledger.items() if calls and d > last)
    assert first_after == date(2026, 10, 21)
    before = [(p, p + f) for d, p, f in zip(weekdays, paid, free, strict=True) if d <= last]
    after = [(p, p + f) for d, p, f in zip(weekdays, paid, free, strict=True) if d > last]
    shares = [sum(p for p, _ in part) / sum(n for _, n in part) for part in (before, after)]
    assert sum(p for p, _ in before) == 1
    assert f"NVIDIA serves: paid share {_pct(shares[0])}" in texts
    assert f"NVIDIA gone: paid share {_pct(shares[1])}" in texts

    finished = sum(code == "0" for code in history.values())
    failed, missing = len(history) - finished, sum(d not in history for d in weekdays)
    assert f"{finished} finished" in texts and f"{failed} failed or cut off" in texts
    assert f"{missing} weekdays with no record at all" in texts
    caption = _caption(README, "One average hid a change of supplier")
    calls, all_calls = sum(free), sum(free) + sum(paid)
    assert all_calls == sum(sum(c.values()) for c in ledger.values()), "a call was served at a weekend"
    assert f"{_pct(calls / all_calls)} free calls" in caption and f"took {_pct(shares[1])} of calls" in caption
    assert f"{failed} failed runs" in caption and f"{missing} weekdays with no record" in caption


def test_run_history_and_usage_ledger_reconcile_as_the_data_card_says() -> None:
    ledger = _ledger()
    history = {date.fromisoformat(r["run_date"]): r["exit_code"] for r in _rows("run_history.csv")}
    finished = {d for d, code in history.items() if code == "0"}
    with_calls = {d for d, calls in ledger.items() if calls}
    empty = set(ledger) - with_calls
    failed = set(history) - finished
    assert finished == with_calls
    assert all(d.weekday() >= 5 for d in empty) and not empty & set(history)
    assert not failed & set(ledger)
    card = (ROOT / "docs" / "cards" / "data-card.md").read_text(encoding="utf-8")
    assert f"{len(with_calls)} records hold calls, and they are the {len(finished)} runs" in card
    assert f"The other {len(empty)} are weekend records" in card
    assert f"These {len(failed)} wrote no usage record" in card


def test_calibration_chart_and_caption_quote_the_published_bins(
    draw: Callable[[str], tuple[Figure, list[str]]],
) -> None:
    _, texts = draw("fig_calibration")
    bins = [
        (float(r["conviction_bin"]), int(r["n_correct"]), int(r["n_resolved"])) for r in _rows("eval_calibration.csv")
    ]
    shown = [b for b in bins if b[2] >= 10]
    assert [c for c, _, _ in shown] == [0.6, 0.7, 0.8]
    for _, k, n in shown:
        assert f"{_pct(k / n)} right\n{k} of {n}" in texts
    assert sum(" right\n" in t for t in texts) == len(shown), "a bin with fewer than 10 calls is drawn"
    gaps = [c - k / n for c, k, n in shown]
    assert max(gaps) == gaps[-1], "the chart says the surest calls had the widest gap"
    total = sum(n for _, _, n in bins)
    crowded = sum(n for c, _, n in shown if c < 0.8)
    assert f"{total} resolved development calls; {crowded} of them sit at 0.6 or 0.7" in texts
    assert any(f"{total - sum(n for _, _, n in shown)} calls at 0.5 or less are left out" in t for t in texts)
    rates = [k / n for _, k, n in shown]
    assert rates[0] < rates[1] > rates[2], "the caption says the dots go up and then down"
    caption = _caption(EVALUATION, "Being surer did not make it more often right")
    low, high = bf.wilson(shown[-1][1], shown[-1][2])
    assert f"right on {shown[-1][1]} of {shown[-1][2]}" in caption
    assert f"{_pct(crowded / total)} of calls rated" in caption
    assert f"from {_pct(low)} to {_pct(high)}" in caption


def test_gate_chart_draws_the_mean_of_each_group(draw: Callable[[str], tuple[Figure, list[str]]]) -> None:
    _, texts = draw("fig_gate_pass_refuse")
    passed_total = 0
    for signal in (0.0, 0.3, 0.6):
        for flag, label in (("True", "passed"), ("False", "refused")):
            values = _accuracy([r for r in _control(signal) if r["gate_passed"] == flag])
            assert f"{label} {len(values)}: {statistics.fmean(values):.3f}" in texts
            passed_total += len(values) if flag == "True" else 0
            if signal == 0.6:
                where = "refused fits average {:.3f}" if flag == "False" else "against {:.3f} for the passed"
                caption = _caption(EVALUATION, "Passing the gate did not mark the better models")
                assert where.format(statistics.fmean(values)) in caption
    assert f"Only {passed_total} fits passed" in _caption(EVALUATION, "Passing the gate did not mark the better models")


def test_stuck_chart_draws_the_fits_at_one_half(draw: Callable[[str], tuple[Figure, list[str]]]) -> None:
    fig, texts = draw("fig_stuck_fits")
    every = _accuracy(_control())
    stuck = sum(v == 0.5 for v in every)
    assert (stuck, len(every)) == (37, 138)
    assert f"{stuck} of {len(every)} fits score exactly 50%" in texts
    heights = [bar.get_height() for bar in fig.axes[1].patches]
    assert heights[-1] == stuck and sum(heights) == len(every)
    top = max(bar.get_y() + bar.get_height() for bar in fig.axes[1].patches)
    assert top <= fig.axes[1].get_ylim()[1], "the tallest bar is cut off"
    strong = _accuracy(_control(0.6))
    caption = _caption(EVALUATION, "One model in four gives the same answer every day")
    without = statistics.fmean(v for v in strong if v != 0.5)
    assert f"from {statistics.fmean(strong):.3f} to {without:.3f} without them" in caption
    assert f"{stuck} of {len(every)} fits" in caption


def test_fault_chart_draws_the_contract_counts(draw: Callable[[str], tuple[Figure, list[str]]]) -> None:
    _, texts = draw("fig_data_faults")
    contract = (ROOT / "docs" / "prereg" / "eval-contract-v1.md").read_text(encoding="utf-8")
    assert "718 rows on a non-session brief date, 352 with a resolution date" in contract
    assert "(486 rows), 286 UNRESOLVABLE" in contract and "development fold 2,609 rows" in contract
    rows = _contract()
    later = {k: int(rows[k]["n"]) for k in ("rows", "unresolvable", "pending")}
    assert later == {"rows": 700, "unresolvable": 100, "pending": 200}
    assert [int(rows[k]["n"]) for k in ("non_session_brief_date", "duplicate_rows", "resolution_not_5_sessions")] == [
        0,
        0,
        0,
    ]
    for count in (718, 486, 352, 286):
        assert f"{_pct(count / 2609)} ({count})" in texts
    assert f"{_pct(100 / 700)} (100)" in texts and texts.count("0% (0)") == 3
    caption = _caption(EVALUATION, "Three data faults disappeared and one did not")
    assert f"went from {_pct(286 / 2609)} to {_pct(100 / 700)}, and 200 more rows" in caption


@pytest.mark.parametrize(
    ("old", "new"),
    [("718 rows on a non-session", "rows on a non-session"), ("286 UNRESOLVABLE", "UNRESOLVABLE")],
)
def test_a_contract_that_lacks_or_repeats_a_count_is_refused(old: str, new: str) -> None:
    text = (ROOT / "docs" / "prereg" / "eval-contract-v1.md").read_text(encoding="utf-8")
    assert bf.contract_faults(text)["non-session day"] == 718
    with pytest.raises(bf.FigureDataError, match="0 times, expected once"):
        bf.contract_faults(text.replace(old, new))
    with pytest.raises(bf.FigureDataError, match="2 times, expected once"):
        bf.contract_faults(text + text)


def _rank_correlation(column: str) -> tuple[float, float, float]:
    """Mean over strengths of the Spearman correlation with accuracy, with a bootstrap interval over seeds."""
    scores = np.array([[float(r[column]) for r in _control(s)] for s in (0.0, 0.3, 0.6)])
    accuracy = np.array([_accuracy(_control(s)) for s in (0.0, 0.3, 0.6)])

    def rho(index: np.ndarray) -> float:
        return statistics.fmean(float(spearmanr(scores[j][index], accuracy[j][index])[0]) for j in range(3))

    rng = np.random.default_rng(20261225)
    draws = [rho(rng.integers(0, 46, 46)) for _ in range(1000)]
    low, high = np.percentile(draws, [2.5, 97.5])
    return rho(np.arange(46)), float(low), float(high)


@pytest.mark.parametrize(
    ("column", "quoted"),
    [("cv_f1_mean", (0.01, -0.20, 0.23)), ("holdout_brier_ensemble", (-0.29, -0.49, -0.06))],
)
def test_the_quoted_rank_correlations_are_recomputed(column: str, quoted: tuple[float, float, float]) -> None:
    point, low, high = _rank_correlation(column)
    assert round(point, 2) == quoted[0]
    assert (low, high) == pytest.approx(quoted[1:], abs=0.03), "bootstrap ends, within resampling noise"
    assert f"{quoted[0]}" in EVALUATION and "95% interval" in EVALUATION
    assert f"{quoted[1]:.2f} to {quoted[2]:.2f}" in EVALUATION


def test_the_looks_without_a_chart_quote_recomputed_numbers() -> None:
    looks = " ".join(EVALUATION.split("## Exploratory looks\n", 1)[1].split("\n## ", 1)[0].split())
    calls = {r["recommendation"]: r for r in _rows("eval_recommendation.csv")}
    for name in ("SELL", "AVOID"):
        n = int(calls[name]["n_resolved"])
        rose = n - int(calls[name]["n_synth_correct"])
        assert f"{rose} of {n}" in looks
    gate = _rows("eval_ml_gate.csv")
    top = [r for r in gate if int(r["n_ml_resolved"]) >= 10]
    assert ["{n_ml_correct} of {n_ml_resolved}".format(**r) for r in top] == ["10 of 19", "46 of 79", "8 of 11"]
    assert "10 of 19, 46 of 79 and 8 of 11" in looks
    shown = {r["cv_f1_bin"]: int(r["n_rows"]) - int(r["n_skipped"]) for r in gate}
    low = sum(n for score, n in shown.items() if float(score) < 0.5)
    assert f"{low} of the {sum(shown.values())} predictions" in looks
    strong = _control(0.6)
    passed = [r for r in strong if r["gate_passed"] == "True"]
    best = sorted(strong, key=lambda r: float(r["holdout_brier_ensemble"]))[: len(passed)]
    means = (statistics.fmean(_accuracy(best)), statistics.fmean(_accuracy(passed)))
    assert f"{means[0]:.3f} against {means[1]:.3f} at the strong signal, on {len(passed)} fits" in looks
    gaps = []
    for signal in (0.0, 0.3, 0.6):
        groups: dict[bool, list[float]] = {True: [], False: []}
        for r in _control(signal):
            groups["lightgbm" in r["model_used"].lower()].append(float(r["model_balanced_accuracy"]))
        gaps.append(statistics.fmean(groups[True]) - statistics.fmean(groups[False]))
    assert "by {:.3f}, {:.3f} and {:.3f}".format(*gaps) in looks
