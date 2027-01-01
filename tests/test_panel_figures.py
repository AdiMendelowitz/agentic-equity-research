"""The model charts draw, and the text about the panel bench quotes, numbers recomputed from the committed files."""

from __future__ import annotations

import csv
import importlib.util
import re
import statistics
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType

import matplotlib.pyplot as plt
import pytest
from matplotlib.axes import Axes
from matplotlib.collections import PathCollection
from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "docs" / "data"
README = (ROOT / "README.md").read_text(encoding="utf-8")
EVALUATION = (ROOT / "docs" / "evaluation.md").read_text(encoding="utf-8")
MODEL_CARD = (ROOT / "docs" / "cards" / "model-card.md").read_text(encoding="utf-8")


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("build_figures_panel", ROOT / "docs" / "report" / "build_figures.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


bf = _load()
Draw = Callable[[str], tuple[Figure, list[str]]]


@pytest.fixture
def draw() -> Iterator[Draw]:
    """Build a figure by function name and return it with every string it draws."""

    def build(name: str) -> tuple[Figure, list[str]]:
        fig = getattr(bf, name)()
        return fig, [t.get_text() for t in fig.texts] + [t.get_text() for ax in fig.axes for t in ax.texts]

    yield build
    plt.close("all")


def _rows(name: str, **match: str) -> list[dict[str, str]]:
    rows = csv.DictReader((DATA / f"{name}.csv").read_text(encoding="utf-8").splitlines())
    return [r for r in rows if all(r[k] == v for k, v in match.items())]


def _section(page: str, heading: str) -> str:
    """The text under one heading up to the next heading of any level, on one line."""
    section = re.split(rf"^#+ {re.escape(heading)}\n", page, maxsplit=1, flags=re.M)[1]
    return " ".join(re.split(r"\n#{2,3} ", section, maxsplit=1)[0].split())


def _panel(fig: Figure, axis: int) -> Axes:
    return fig.axes[axis + 1]  # the first axes hold the card behind the chart


def _points(fig: Figure, axis: int) -> list[list[tuple[float, float]]]:
    found = [c for c in _panel(fig, axis).collections if isinstance(c, PathCollection)]
    return [[(float(x), float(y)) for x, y in c.get_offsets()] for c in found]


def _tests() -> dict[str, dict[str, str]]:
    return {r["test"]: r for r in _rows("panel_tests")}


def _span(row: dict[str, str]) -> str:
    return "{:.4f} ({:.4f} to {:.4f})".format(*(float(row[k]) for k in ("estimate", "interval_low", "interval_high")))


# --- the registered bench ---


def test_the_result_table_quotes_every_registered_comparison() -> None:
    section, tests = _section(EVALUATION, "Panel model bench"), _tests()
    for name, verdict in (
        ("P1", "Yes"),
        ("P2", "Yes"),
        ("P3", "Yes, below"),
        ("P4", "Yes"),
        ("P5", "No, they were worse, by less than"),
    ):
        row = tests[name]
        assert re.search(rf"\| {name} \| [^|]+ \| {re.escape(_span(row))} \| {verdict}", section), name
        assert float(row["p_holm"]) < 0.05 and (float(row["estimate"]) > 0) == verdict.startswith("Yes"), name
        assert (float(row["estimate"]) < float(row["smallest_effect"])) == (name in ("P3", "P5")), name
        assert row["n"] == "20"


def test_the_guard_the_leakage_check_and_the_recommendation_follow_the_tables() -> None:
    section, guard = _section(EVALUATION, "Panel model bench"), _tests()["guard"]
    low, mid, high = (-float(guard[k]) for k in ("interval_high", "estimate", "interval_low"))
    assert guard["verdict"] == "fails" and high > 0.002
    assert f"may be up to {high:.4f} worse than that share, beyond the limit of 0.002" in section
    assert f"The mean loss was {mid:.4f} ({low:.4f} to {high:.4f})" in section
    assert {r["failed"] for r in _rows("panel_null_check")} == {"no"}
    outcome = {r["part"]: r["outcome"] for r in _rows("panel_adoption")}
    assert outcome == {
        "recommended model": "none, blend-v1 stays",
        "next version, features": "scale-free",
        "next version, own strength per ticker": "stays",
        "next version, twelve extra features": "go",
    }
    assert "`panel-v1` is not recommended, because the guard failed" in section
    assert "It is not recommended" in README and "is not recommended" in MODEL_CARD


def test_the_real_price_answers_quote_the_tables() -> None:
    section, tests = _section(EVALUATION, "Panel model bench"), _tests()
    summary = {r["arm"]: r for r in _rows("panel_real_summary")}
    assert f"lower by {_span(tests['S1'])}" in section
    assert tests["S2"]["verdict"] == "no harm above the limit" and float(tests["S2"]["interval_high"]) < 0
    assert f"The plain gain was {_span(tests['S2'])}, so it was worse than a constant" in section
    back = tests["reversal in rough markets"]
    values = [float(back[k]) for k in ("estimate", "interval_low", "interval_high")]
    assert "was {:.3f}, and its interval ({:.3f} to {:.3f}) includes zero".format(*values) in section
    row = summary["panel-v1"]
    assert f"{int(row['n']):,} predictions for {row['tickers']} names in {tests['S1']['n']} blocks" in section
    gain, plain = float(tests["S1"]["estimate"]), -float(tests["S2"]["estimate"])
    assert f"was {gain:.3f} lower than the released blend's, and {plain:.4f} higher than a constant's" in README
    glance = _section(EVALUATION, "Results at a glance")
    assert f"{gain:.4f} lower than the released blend's and {plain:.4f} higher than a constant's" in glance
    losses = [float(summary[a]["log_loss"]) for a in ("blend-v1", "up-rate", "panel-v1")]
    card = (
        "a log loss of {:.3f}, against {:.3f} for a past-only up-rate. The pooled replacement `panel-v1` scored {:.3f}"
    )
    assert card.format(*losses) in MODEL_CARD


def test_ladder_chart_draws_every_universe_and_its_mean(draw: Draw) -> None:
    fig, texts = draw("fig_model_ladder")
    for axis, cell in enumerate(("everywhere", "none")):
        loss = {(r["arm"], r["universe"]): float(r["log_loss"]) for r in _rows("panel_universes", cell=cell)}
        expected = {
            a: [loss["up-rate", str(u)] - loss[a, str(u)] for u in range(7000, 7020)]
            for a, _ in bf.LADDER
            if not (axis and a == "blend-v1")
        }
        groups = _points(fig, axis)
        assert len(groups) == 2 * len(expected)
        low, high = _panel(fig, axis).get_xlim()
        for (arm, gains), small, large in zip(expected.items(), groups[::2], groups[1::2], strict=True):
            assert [x for x, _ in small] == pytest.approx(gains), arm
            assert large[0][0] == pytest.approx(statistics.fmean(gains)), arm
            assert low < min(gains) and max(gains) < high, "a universe is drawn outside the panel"
            assert (f"{statistics.fmean(gains):+.4f}" if axis else f"{statistics.fmean(gains):+.3f}") in texts, arm
        if axis:
            blend = statistics.fmean(loss["up-rate", str(u)] - loss["blend-v1", str(u)] for u in range(7000, 7020))
            assert f"off the scale, mean {blend:+.3f}" in texts
            means = {a: statistics.fmean(g) for a, g in expected.items()}
            assert max(means, key=lambda a: means[a]) == "panel-common"
            assert f"loses {-min(expected['panel-v1']):.3f} with `panel-v1`" in EVALUATION


def test_the_loss_after_the_signal_stops_is_recomputed() -> None:
    after = {
        arm: statistics.fmean(
            float(r["log_loss"]) for r in _rows("panel_switch", cell="switch-off", arm=arm, period="after")
        )
        for arm in ("panel-v1", "up-rate")
    }
    assert f"`panel-v1` was {after['panel-v1'] - after['up-rate']:.3f} worse than the up-rate afterwards" in EVALUATION


# --- the exploratory charts ---


def test_real_model_chart_and_caption_quote_the_data(draw: Draw) -> None:
    fig, texts = draw("fig_real_models")
    rows = _rows("explore_real_models")
    for row in rows:
        assert row["model"] in texts and f"{float(row['gain_over_up_rate']):+.3f}" in texts
    assert [g[0][0] for g in _points(fig, 0)] == pytest.approx([float(r["gain_over_up_rate"]) for r in rows])
    assert all(float(r["gain_over_up_rate"]) < 0 for r in rows), "the caption says that the constant scores better"
    bands = _rows("explore_real_bands")
    caption = _section(README, "On real prices, its confidence carried no information")
    first, last = (f"{100 * float(b['mean_prob']):.0f}%" for b in (bands[0], bands[-1]))
    assert f"whether it said {first} or {last}" in caption
    assert all(0.45 < float(b["up_rate"]) < 0.55 for b in bands)
    later = [b for b in _rows("panel_real_bands", arm="blend-v1") if int(b["n"]) >= 1000]
    assert "The registered test on later prices showed the same" in caption
    assert len(later) == 6 and all(0.5 < float(b["up_rate"]) < 0.56 for b in later)


def test_price_level_chart_and_caption_quote_the_data(draw: Draw) -> None:
    fig, texts = draw("fig_price_level")
    for axis, days in enumerate(("real order", "shuffled")):
        rows = _rows("explore_price_level", days=days)
        heights = [p.get_height() for p in _panel(fig, axis).patches]
        assert heights == pytest.approx([int(r["count"]) / int(r["total"]) for r in rows])
        assert sum(int(r["count"]) for r in rows) == int(rows[0]["total"]), "a name falls outside the bars"
        share, mean = float(rows[0]["share_negative"]), float(rows[0]["mean"])
        assert f"{100 * share:.0f}% of the correlations are negative, mean {mean:.2f}" in texts
    real = _rows("explore_price_level", days="real order")[0]
    same = round(float(real["share_negative"]) * int(real["total"]))
    caption = _section(README, 'The price level "predicts" shuffled days too')
    assert f"{same} of {real['total']} names lean the same way on the left" in caption


def test_signal_chart_and_caption_quote_the_data(draw: Draw) -> None:
    fig, texts = draw("fig_signal_years")
    rows = _rows("explore_signal_years")
    cells = [r for r in rows if r["period"] != "2016 to 2022"]
    assert len(_panel(fig, 0).patches) == len(cells) == 40
    for row in cells:
        shown = f"{float(row['rank_correlation']):+.2f}"
        assert ("0.00" if shown[1:] == "0.00" else shown) in texts, row
    recent = sorted(float(r["rank_correlation"]) for r in cells if r["period"] == "May to Nov 2026")
    assert min(float(r["rank_correlation"]) for r in cells if "2026" not in r["period"]) > recent[1]
    whole = [r for r in rows if r["period"] == "2016 to 2022"][:2]
    assert all(float(r["interval_low"]) < 0 < float(r["interval_high"]) for r in whole)
    caption = _section(EVALUATION, "A promising signal that did not hold")
    assert f"at {recent[0]:.2f} and {recent[1]:.2f}" in caption
    assert "average {:.2f} and {:.2f}".format(*(float(r["rank_correlation"]) for r in whole)) in caption


def test_rough_market_chart_and_caption_quote_the_data(draw: Draw) -> None:
    fig, texts = draw("fig_rough_markets")
    fifths = _rows("explore_rough_markets", split="volatility fifth")
    years = _rows("explore_rough_markets", split="rougher half of days")
    assert all(f"{float(r['rank_correlation']):+.3f}" in texts for r in fifths)
    assert [p.get_height() for p in _panel(fig, 1).patches] == pytest.approx(
        [float(r["rank_correlation"]) for r in years]
    )
    assert all(float(r["rank_correlation"]) < 0 for r in years)
    caption = _section(EVALUATION, "Last week's losers in rough markets")
    ends = [float(r["rank_correlation"]) for r in (fifths[0], fifths[-1])]
    assert "from {:.2f} on the calmest days to {:.2f} on the roughest".format(*ends) in caption
    low, high = (float(fifths[-1][k]) for k in ("interval_low", "interval_high"))
    assert f"from {low:.3f} to {high:.3f} and includes zero" in caption and low < 0 < high


def test_drift_chart_draws_two_kinds_of_feature_on_both_sides_and_counts_the_rest(draw: Draw) -> None:
    fig, texts = draw("fig_feature_drift")
    left_out = _rows("explore_drift", days="shuffled", kind="raw other")
    assert f"{len(left_out)} other raw columns are not drawn" in " ".join(texts)
    level = {}
    for axis, days in enumerate(("real order", "shuffled")):
        groups = _points(fig, axis)
        for kind, points in zip(("raw level", "scale-free"), groups, strict=True):
            rows = _rows("explore_drift", days=days, kind=kind)
            assert points == [pytest.approx((float(r["drift"]), abs(float(r["rank_correlation"])))) for r in rows]
            assert max(x for x, _ in points) < 1.95 and max(y for _, y in points) < 0.2
            level[days, kind] = statistics.fmean(y for _, y in points)
    assert level["shuffled", "raw level"] > 0.75 * level["real order", "raw level"], "the squares stay as high"
    assert level["shuffled", "scale-free"] < 0.5 * level["shuffled", "raw level"]


def test_breadth_caption_quotes_the_data(draw: Draw) -> None:
    _, texts = draw("fig_breadth")
    share = [float(r["share_up"]) for r in _rows("explore_breadth")]
    outside = re.search(r"(\d+)% of days fall outside", " ".join(texts))
    assert outside is not None
    caption = _section(EVALUATION, "Fifty names are not fifty separate lessons")
    assert f"leaves the band on {outside.group(1)}% of days" in caption
    assert f"runs from {100 * min(share):.0f}% to {100 * max(share):.0f}%" in caption


def test_certainty_caption_quotes_the_data(draw: Draw) -> None:
    _, texts = draw("fig_certainty")
    rows = _rows("explore_certainty")
    assert all(f"rose {r['rose']} of {r['rows']}" in texts for r in rows)
    assert any(t.startswith(f"Exploratory. {sum(int(r['rows']) for r in rows)} resolved") for t in texts)
    caption = _section(EVALUATION, "Its strongest opinions were not its best")
    first = rows[0]
    assert f"said {100 * float(first['mean_prob']):.0f}% on average" in caption
    assert f"rose {first['rose']} times out of {first['rows']}" in caption
    assert f"first band has only {first['rows']} rows" in caption


def test_memorising_chart_and_caption_quote_the_data(draw: Draw) -> None:
    fig, texts = draw("fig_memorising")
    last = _rows("explore_memory", panel="trees")[-1]
    assert last["step"] == "200"
    new, train = (f"{float(last[k]):.2f}" for k in ("new_loss", "train_loss"))
    assert f"new rows {new}" in texts and f"training rows {train}" in texts
    caption = _section(EVALUATION, "The model memorises, and more trees make it worse")
    assert f"falls to {train} while the loss on new rows climbs to {new}" in caption
    for model in ("lgbm", "logistic"):
        loss = {r["step"]: float(r["new_loss"]) for r in _rows("explore_memory", panel="rows", model=model)}
        assert loss["25 names"] < loss["5 names"] < loss["all"]


def test_the_looks_log_counts_what_the_pages_say() -> None:
    log = (ROOT / "docs" / "panel-bench" / "looks.md").read_text(encoding="utf-8")
    numbers = [int(n) for n in re.findall(r"^(\d+)\. ", log, flags=re.M)]
    assert numbers == list(range(1, 36))
    assert "from 33 logged [looks](panel-bench/looks.md)" in EVALUATION
    assert log.index("## Rehearsals of the finished code") < log.index("\n34. ") and log.index("\n33. ") < log.index(
        "## Rehearsals of the finished code"
    )
