from __future__ import annotations

import csv
import importlib.util
import json
import re
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parent.parent
IMG_DIR = ROOT / "docs" / "img"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("build_figures", ROOT / "docs" / "report" / "build_figures.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Register before exec: @dataclass under `from __future__ import annotations` looks the class's
    # module up in sys.modules (Python docs recipe for importing a source file directly).
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


build_figures = _load()


def _build(out: Path) -> dict[str, bytes]:
    assert build_figures.main(["--out", str(out)]) == 0
    return {p.name: p.read_bytes() for p in sorted(out.glob("*.svg"))}


def test_build_is_byte_identical_across_runs(tmp_path: Path) -> None:
    first = _build(tmp_path / "a")
    second = _build(tmp_path / "b")
    assert first.keys() == second.keys()
    assert len(first) == 2 * len(build_figures.FIGURES) + len(build_figures.BANNER_NAMES)
    for name in first:
        assert first[name] == second[name], name


def _portable(svg: bytes) -> bytes:
    """Drop the two things that differ between platforms without changing the drawing: the sign of zero and the
    content-hashed element ids derived from it."""
    text = re.sub(rb"(?<![\d.])-0(?![\d.])", b"0", svg)
    return re.sub(rb"\b([mp])[0-9a-f]{10}\b", rb"\1ID", text)


def test_committed_figures_match_a_fresh_build(tmp_path: Path) -> None:
    fresh = _build(tmp_path / "fresh")
    committed = sorted(IMG_DIR.glob("*.svg"))
    assert [p.name for p in committed] == sorted(fresh)
    for path in committed:
        data = path.read_bytes()
        assert data, path.name
        stale = f"{path.name} is stale: rerun docs/report/build_figures.py"
        assert _portable(data) == _portable(fresh[path.name]), stale


def test_portable_form_ignores_only_zero_sign_and_hashed_ids() -> None:
    a = b'<path id="mc91ad6a70d" d="M -0 5.4 L -5.4 -0 L -0.5 1"/>'
    b = b'<path id="m236070abc9" d="M 0 5.4 L -5.4 0 L -0.5 1"/>'
    assert _portable(a) == _portable(b)
    assert _portable(a) != _portable(a.replace(b"5.4", b"5.5"))


def test_figures_hold_no_ticker_or_price_text() -> None:
    svgs = sorted(IMG_DIR.glob("*.svg"))
    assert svgs
    banned_words = re.compile(r"\b(profit|returns?|alpha|outperform\w*|performance)\b", re.IGNORECASE)
    for path in svgs:
        text = path.read_text(encoding="utf-8")
        for symbol in ("AAPL", "MSFT", "GOOGL", "AMZN", "META"):
            assert symbol not in text, (path.name, symbol)
        assert re.search(r"\$\s?\d", text) is None, path.name
        assert banned_words.search(text) is None, path.name


def test_detection_figure_draws_no_raw_accuracy_on_the_balanced_accuracy_axis(tmp_path: Path) -> None:
    svg = _build(tmp_path)["detection_curve.svg"].decode("utf-8")
    assert "majority-class accuracy (baseline)" not in svg
    assert "0.50, chance and majority-class balanced accuracy" in svg
    assert "95% normal interval" in svg
    assert "Control v2" in svg


def test_ml_gate_title_separates_predictions_from_resolved_predictions(tmp_path: Path) -> None:
    rows = build_figures.read_rows("eval_ml_gate.csv")
    predicted = sum(int(r["n_rows"]) - int(r["n_skipped"]) for r in rows)
    resolved = sum(int(r["n_ml_resolved"]) for r in rows)
    svg = _build(tmp_path)["ml_gate.svg"].decode("utf-8")
    assert f"{predicted} predictions, {resolved} resolved" in svg


def test_wilson_interval_matches_hand_computed_values() -> None:
    # 5 of 10: centre 0.5, half-width 0.2634, so [0.2366, 0.7634].
    lo, hi = build_figures.wilson(5, 10)
    assert lo == pytest.approx(0.2366, abs=5e-4)
    assert hi == pytest.approx(0.7634, abs=5e-4)
    # 0 of 4: lower bound 0, upper bound z^2 / (n + z^2) = 3.8415 / 7.8415 = 0.4899.
    lo, hi = build_figures.wilson(0, 4)
    assert lo == pytest.approx(0.0, abs=1e-9)
    assert hi == pytest.approx(0.4899, abs=5e-4)


def test_wilson_rejects_empty_sample() -> None:
    with pytest.raises(ValueError):
        build_figures.wilson(0, 0)


def test_sharpe_bins_are_numerically_ascending() -> None:
    order = build_figures.sharpe_bin_order()
    values = [float(label) for label in order]
    assert values == sorted(values)
    assert values == [-1.5, -1.0, -0.5, 0.0, 0.5, 1.0]


def test_ordered_bins_sorts_numerically_not_lexically() -> None:
    assert build_figures.ordered_bins(["-0.5", "-1.0", "-1.5", "0.0"]) == ["-1.5", "-1.0", "-0.5", "0.0"]
    assert build_figures.ordered_bins(["0.1-0.3", "-0.5--0.1"]) == ["-0.5--0.1", "0.1-0.3"]
    assert build_figures.bin_midpoint("-0.5--0.1") == pytest.approx(-0.3)


def test_ordered_bins_refuse_an_unparseable_or_duplicate_label() -> None:
    with pytest.raises(build_figures.FigureDataError, match="unparseable bin label"):
        build_figures.ordered_bins(["b", "a"])
    with pytest.raises(build_figures.FigureDataError, match="duplicate bin label"):
        build_figures.ordered_bins(["0.5", "1.0", "0.5"])
    with pytest.raises(build_figures.FigureDataError, match="duplicate bin label"):
        build_figures.sorted_by_bin([{"b": "0.5", "n": "1"}, {"b": "0.5", "n": "2"}], "b")


def test_a_data_error_is_a_value_error_not_a_system_exit() -> None:
    assert issubclass(build_figures.FigureDataError, ValueError)
    with pytest.raises(ValueError, match="build_figures: boom"):
        build_figures.fail("boom")


def _own_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for source in (ROOT / "docs" / "data").iterdir():
        if source.is_file():
            (tmp_path / source.name).write_bytes(source.read_bytes())
    monkeypatch.setattr(build_figures, "DATA_DIR", tmp_path)
    return tmp_path


def test_read_rows_rejects_an_unexpected_header(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data = _own_data(tmp_path, monkeypatch)
    text = (data / "eval_calibration.csv").read_text(encoding="utf-8")
    (data / "eval_calibration.csv").write_text(text.replace("n_correct", "n_right", 1), encoding="utf-8")
    with pytest.raises(build_figures.FigureDataError, match="unexpected header in eval_calibration.csv"):
        build_figures.read_rows("eval_calibration.csv")


def test_rule_baselines_reject_resolved_hold_rows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data = _own_data(tmp_path, monkeypatch)
    lines = (data / "eval_recommendation.csv").read_text(encoding="utf-8").splitlines()
    changed = [line.replace(",0,0", ",3,1") if line.startswith("HOLD,") else line for line in lines]
    assert changed != lines
    (data / "eval_recommendation.csv").write_text("\n".join(changed) + "\n", encoding="utf-8")
    with pytest.raises(build_figures.FigureDataError, match="HOLD rows are resolved"):
        build_figures.rule_baselines()


def test_v3_points_need_two_scored_seeds_at_every_signal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data = _own_data(tmp_path, monkeypatch)
    lines = (data / "detection_curve_v3.csv").read_text(encoding="utf-8").splitlines()
    seen: set[str] = set()
    kept = [lines[0]]
    for line in lines[1:]:
        signal = line.split(",")[0]
        if signal == lines[1].split(",")[0] and signal in seen:
            continue
        seen.add(signal)
        kept.append(line)
    assert len(kept) < len(lines)
    (data / "detection_curve_v3.csv").write_text("\n".join(kept) + "\n", encoding="utf-8")
    with pytest.raises(build_figures.FigureDataError, match="fewer than two scored seeds"):
        build_figures.v3_points()


GAP_8_FIGURES = ("backtest_sharpe_distribution.svg", "run_reliability.svg", "llm_usage.svg")
DATA_DIR = ROOT / "docs" / "data"


def _svg_text(name: str) -> str:
    svg = (IMG_DIR / name).read_text(encoding="utf-8")
    return " | ".join(re.findall(r"<text[^>]*>([^<]*)</text>", svg))


def _rows(name: str) -> list[dict[str, str]]:
    with (DATA_DIR / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_gap_8_figures_have_alt_text_on_the_built_page(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location("build_report_alt", ROOT / "docs" / "report" / "build_report.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    page = module.build(tmp_path).read_text(encoding="utf-8")
    for name in GAP_8_FIGURES:
        match = re.search(rf'<img src="img/{re.escape(name)}" alt="([^"]*)"', page)
        assert match is not None, name
        assert match.group(1).strip(), name


def test_sharpe_figure_draws_the_row_count_of_every_bin() -> None:
    text = _svg_text("backtest_sharpe_distribution.svg")
    rows = _rows("eval_backtest_sharpe.csv")
    for row in rows:
        assert f"n={int(row['n_rows'])}" in text.split(" | "), row
    assert f"n={sum(int(r['n_rows']) for r in rows)} rows" in text
    assert "no trading result is implied" in text


def test_run_reliability_figure_draws_the_outcome_counts() -> None:
    text = _svg_text("run_reliability.svg")
    rows = _rows("run_history.csv")
    ok = [r for r in rows if r["outcome"] == "complete" and r["exit_code"].strip() == "0"]
    bad = [r for r in rows if r["outcome"] == "complete" and r["exit_code"].strip() != "0"]
    missing = [r for r in rows if r["outcome"] != "complete"]
    assert f"{len(ok)} of {len(rows)} ({100 * len(ok) / len(rows):.0f}%) completed with exit code 0" in text
    assert f"complete, exit code 0 (n={len(ok)})" in text
    assert f"complete, non-zero exit code (n={len(bad)})" in text
    assert f"no end line logged (n={len(missing)})" in text


def test_llm_usage_figure_draws_the_calls_of_every_model() -> None:
    text = _svg_text("llm_usage.svg")
    runs = [
        json.loads(line)
        for line in (DATA_DIR / "llm_usage.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    calls: dict[str, int] = {}
    for run in runs:
        for entry in run["by_model"]:
            key = f"{entry['provider']}: {entry['model']}"
            calls[key] = calls.get(key, 0) + int(entry["calls"])
    assert f"summed over {len(runs)} logged runs" in text
    labels = text.split(" | ")
    for key, value in calls.items():
        assert key in labels, key
        assert f"{value:,}" in labels, key


def test_every_light_figure_has_exactly_one_dark_partner_and_both_have_traceability_rows() -> None:
    banners = {"banner.svg", "banner.dark.svg"}
    light = sorted(p.name for p in IMG_DIR.glob("*.svg") if not p.name.endswith(".dark.svg") and p.name not in banners)
    dark = sorted(p.name for p in IMG_DIR.glob("*.dark.svg") if p.name not in banners)
    assert light
    assert dark == [name.removesuffix(".svg") + ".dark.svg" for name in light]
    rows = {r["figure"] for r in json.loads((ROOT / "docs" / "report" / "traceability.json").read_text("utf-8"))}
    for name in [*light, *dark, *sorted(banners)]:
        assert f"docs/img/{name}" in rows, name


def test_the_dark_figures_are_transparent_and_the_light_ones_opaque_white() -> None:
    for path in IMG_DIR.glob("*.svg"):
        if path.name in {"banner.svg", "banner.dark.svg"}:
            continue
        text = path.read_text(encoding="utf-8")
        assert ("#ffffff" in text) is (not path.name.endswith(".dark.svg")), path.name


BANNER_THEMES = {"light": "banner.svg", "dark": "banner.dark.svg"}


@pytest.mark.parametrize("theme", sorted(BANNER_THEMES))
def test_banner_quotes_are_computed_from_the_data(theme: str) -> None:
    svg = (IMG_DIR / BANNER_THEMES[theme]).read_text(encoding="utf-8")
    quotes = build_figures.banner_quotes()
    zero = build_figures.v3_points()[0]
    shown = {
        "control_top": ">0.565<",
        "oos_right": ">101 of 196<",
        "down_right": ">always down: 118<",
        "free_pct": ">82%<",
        "calls": ">7,033 calls logged<",
        "zero_pass": ">4 of 46<",
        "chance": ">chance is 0.50<",
    }
    for key, fragment in shown.items():
        assert fragment in svg, (key, fragment)
    assert quotes["control_top"] == "0.565" and quotes["oos_right"] == "101" and quotes["down_right"] == "118"
    assert quotes["oos_n"] == "196" and quotes["free_pct"] == "82%" and quotes["calls"] == "7,033"
    assert (quotes["zero_pass"], quotes["zero_seeds"]) == (str(zero.gate_passed), str(zero.seeds)) == ("4", "46")
    assert "Five LLM agents and an abstaining ML second opinion, scored against a pre-registered contract" in svg
    assert svg == build_figures.fig_banner(theme)
    assert "<metadata" not in svg and "c2pa" not in svg
    assert 'role="img"' in svg and "<title>" in svg and 'aria-label="Agentic Equity Research.' in svg
    label = re.search(r'aria-label="([^"]*)"', svg)
    assert label is not None
    for fact in ("0.565", "101 of 196", "always down: 118", "82%", "7,033 calls logged", "4 of 46"):
        assert fact in label.group(1), fact


@pytest.mark.parametrize("theme", sorted(BANNER_THEMES))
def test_an_edited_banner_quote_is_detected(theme: str) -> None:
    svg = (IMG_DIR / BANNER_THEMES[theme]).read_text(encoding="utf-8")
    assert ">4 of 46<" in svg
    assert svg.replace(">4 of 46<", ">5 of 46<") != build_figures.fig_banner(theme)


def _texts(name: str) -> list[str]:
    return re.findall(r"<text[^>]*>([^<]*)</text>", (IMG_DIR / name).read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", ["answer.svg", "answer.dark.svg"])
def test_answer_figure_draws_the_counts_and_words_of_the_readme_table(name: str) -> None:
    blob = " | ".join(_texts(name))
    correct, down, up, resolved = build_figures.rule_baselines()
    counts = build_figures.baseline_counts()
    n = counts["call"][1]
    skill, gate_n = build_figures.brier_skill()
    first, second, _, paid, total = build_figures.routing_counts()
    readme = (IMG_DIR.parents[1] / "README.md").read_text(encoding="utf-8")
    roadmap = re.search(r"Do five agents beat one model\? .*Not tested\. (Roadmap item \d+) \|", readme)
    assert roadmap is not None
    expected = [
        f"{correct} of {resolved}",
        f"{down} of {resolved}",
        f"{up} of {resolved}",
        f"Development sample, {resolved} resolved calls",
        f"One exploratory block, {n} rows",
        f"{counts['call'][0]} of {n}",
        f"{counts['always_down'][0]} of {n}",
        f"{counts['base_rate'][0]} of {n}",
        f"{counts['momentum'][0]} of {n}",
        f"{gate_n} out-of-sample rows",
        f"Brier skill {skill:.2f}",
        f"{first:,} ({100 * first / total:.0f}%)",
        f"{second:,} ({100 * second / total:.0f}%)",
        f"{paid:,} ({100 * paid / total:.0f}%)",
        f"What it cost: {total:,} model calls over 33 logged runs",
        "Yes",
        "Not shown",
        "Not tested",
        f"{roadmap[1]}, not scheduled",
    ]
    for item in expected:
        assert item in blob, item
    assert (correct, down, up, resolved, gate_n) == (314, 350, 279, 629, 18)
    assert skill == pytest.approx(-1.123662895)


@pytest.mark.parametrize("name", ["routing.svg", "routing.dark.svg"])
def test_routing_figure_draws_the_calls_of_every_venue(name: str) -> None:
    blob = " | ".join(_texts(name))
    first, second, local, paid, total = build_figures.routing_counts()
    assert local == 0 and (first, second, paid, total) == (3121, 2674, 1238, 7033)
    for count in (first, second, paid):
        assert f"{count:,}" in blob and f"({100 * count / total:.0f}%)" in blob, count
    assert "none" in blob and "logged" in blob
    assert f"Filled and metered: {total:,} calls over 33 runs, none without usage" in blob


def test_building_the_figures_leaves_matplotlib_settings_as_they_were(tmp_path: Path) -> None:
    # reproduce.py draws the bench figures after this build, in the same process, and they must match Block C's.
    import matplotlib

    with matplotlib.rc_context():
        matplotlib.rcdefaults()
        before = dict(matplotlib.rcParams)
        _load().main(["--out", str(tmp_path)])  # a fresh import, so that import-time changes count too
        changed = {key for key, value in before.items() if matplotlib.rcParams[key] != value}
    assert changed <= {"backend", "backend_fallback"}, sorted(changed)
