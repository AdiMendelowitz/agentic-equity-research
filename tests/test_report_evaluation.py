"""The evaluation section of the report: banner and order, the contract's bound wording, row coverage, the vendored
plotly.min.js and the line-ending-blind footer hash."""

from __future__ import annotations

import csv
import hashlib
import html
import importlib.util
import re
import sys
from pathlib import Path
from types import ModuleType

import pytest

pytest.importorskip("plotly")

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "docs" / "data"
SNAPSHOT = ROOT / "docs" / "report" / "page_snapshot.html"
PLOTLY_JS = ROOT / "docs" / "report" / "plotly.min.js"
CONTRACT = ROOT / "docs" / "prereg" / "eval-contract-v1.md"
PLOTLY_JS_SHA256 = "3b6e15d45dbb7fca5bd2094291e961ddc5472cd887009e6009a56dab668d721f"
FORBIDDEN_WORDS = re.compile(r"\b(passed|failed|significant|outperform\w*)\b", re.IGNORECASE)


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("build_report_eval", ROOT / "docs" / "report" / "build_report.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


build_report = _load()


def _section() -> str:
    text = SNAPSHOT.read_text(encoding="utf-8")
    return text[text.index('<section id="evaluation"') : text.index('<section id="lifecycle"')]


def _csv(name: str) -> list[dict[str, str]]:
    with (DATA_DIR / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_snapshot_is_the_current_build(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GITHUB_SHA", raising=False)
    built = build_report.build(tmp_path).read_text(encoding="utf-8")
    built = re.sub(r"Commit: <code>[^<]*</code>", "Commit: <code>COMMIT</code>", built)
    built = re.sub(r"Built with Python [0-9.]+", "Built with Python VERSION", built)
    assert built == SNAPSHOT.read_text(encoding="utf-8")


def test_banner_comes_first_and_the_row_1_bound_leads() -> None:
    text = SNAPSHOT.read_text(encoding="utf-8")
    banner = build_report.html.escape(build_report.figures_plotly.EVAL_BANNER)
    first_section = text.index("<section")
    assert text.index('<section id="evaluation"') == first_section
    section = _section()
    assert section.index(banner) < section.index("<h3>Row 1 bound")
    order = ["<h3>Row 1 bound", 'id="evaluation-rows"', "<h3>Development fold"]
    assert [section.index(o) for o in order] == sorted(section.index(o) for o in order)


def test_bound_rows_quote_the_contract_for_each_design_effect() -> None:
    section = _section()
    bounds = [r for r in _csv("eval_edge_bounds.csv") if r["comparison"].startswith("row 1 ")]
    assert [r["design_effect"] for r in bounds] == ["1", "2", "5", "10"]
    for r in bounds:
        assert f"Row 1 means above {float(r['interval_high']):.4f} are ruled out at 95 percent under that D." in section
    assert "the row 1 mean, in units of the date-centred score" in section


def test_evaluation_section_uses_none_of_the_verdict_words() -> None:
    plain = re.sub(r"<script.*?</script>", "", _section(), flags=re.S)
    assert not FORBIDDEN_WORDS.search(plain), FORBIDDEN_WORDS.search(plain)


def test_every_contract_row_id_is_rendered() -> None:
    table = re.search(r'<table id="evaluation-rows">.*?</table>', _section(), re.S)
    assert table is not None
    rendered = set(re.findall(r"<tr><td>([^<]+)</td>", table.group(0)))
    assert rendered == {r["row"] for r in _csv("eval_contract_rows.csv")}


def _contract_row_ids() -> set[str]:
    text = CONTRACT.read_text(encoding="utf-8")
    table = text[text.index("## 3. Rows") : text.index("## 4. ")]
    return set(re.findall(r"^\| (\w+) \|", table, re.M)) - {"row"}


def _unfigured_table() -> list[list[str]]:
    table = re.search(r'<table id="unfigured-rows">.*?</table>', _section(), re.S)
    assert table is not None
    rows = re.findall(r"<tr><td>(.*?)</td></tr>", table.group(0), re.S)
    return [[html.unescape(re.sub(r"</?code>", "", cell)) for cell in row.split("</td><td>")] for row in rows]


def test_every_contract_row_is_rendered_or_listed_as_having_no_figure() -> None:
    ids = _contract_row_ids()
    assert {"1", "5", "12", "15"} <= ids
    rendered = {r["row"] for r in _csv("eval_contract_rows.csv")}
    listed = {row[0] for row in _unfigured_table()}
    assert ids <= rendered | listed
    assert listed <= ids
    assert listed & rendered == {"2d"}
    assert listed - rendered == {"3", "5", "12", "13", "14", "15"}


def test_unfigured_rows_quote_the_contract_and_point_at_files_that_exist() -> None:
    contract = CONTRACT.read_text(encoding="utf-8")
    for row_id, listed, reason, evidence in _unfigured_table():
        assert listed in contract, row_id
        assert reason and evidence
        for path, _, test_name in re.findall(r"((?:src|tests|docs)/[\w/.-]+\.\w+)(::(\w+))?", evidence):
            assert (ROOT / path).is_file(), (row_id, path)
            if test_name:
                assert f"def {test_name}(" in (ROOT / path).read_text(encoding="utf-8"), (row_id, test_name)
    reasons = {row[0]: row[2] for row in _unfigured_table()}
    assert "not run: the store holds no prompt or response text" in reasons["12"]
    assert "not in the public files" in reasons["3"].lower()
    assert reasons["5"] == reasons["13"] == reasons["14"] == reasons["15"]
    assert "one block" in reasons["2d"]


def test_model_card_lists_the_same_rows_with_no_figure() -> None:
    card = (ROOT / "docs" / "cards" / "model-card.md").read_text(encoding="utf-8")
    block = card[card.index("**Contract rows with no figure for this fold.**") : card.index("**Timeline (UTC).**")]
    listed = re.findall(r"^\| (\w+) \|", block, re.M)
    assert [i for i in listed if i != "Row"] == [row[0] for row in _unfigured_table()]


def test_row_10_note_names_the_base_rate_behind_the_published_brier_skill() -> None:
    rows = [r for r in _csv("eval_contract_rows.csv") if r["row"] == "10"]
    by_metric = {r["metric"]: r for r in rows}
    n = int(by_metric["Brier score"]["n"])
    ups = sum(round(int(r["n"]) * float(r["estimate"])) for r in rows if r["metric"].startswith("reliability bin"))
    base = ups / n
    skill = float(by_metric["Brier skill against the base rate"]["estimate"])
    assert skill == pytest.approx(1 - float(by_metric["Brier score"]["estimate"]) / (base * (1 - base)), abs=1e-8)
    section = _section()
    rows_end = section.index("</table>", section.index('id="evaluation-rows"'))
    note = section[rows_end : section.index('id="unfigured-rows"')]
    assert f"{ups} of {n}" in note and f"{skill:.4f}" in note
    card = (ROOT / "docs" / "cards" / "model-card.md").read_text(encoding="utf-8")
    assert f"{ups} of {n}" in card[card.index("**Out-of-sample fold.**") : card.index("**Timeline (UTC).**")]


def test_gate_rows_are_listed_as_a_verification_limit_against_the_scored_rows() -> None:
    limits = [d for d, kind, _ in build_report.DEVIATIONS if kind == "verification limit"]
    gate_rows = _csv("eval_contract_rows.csv")
    n_gate = next(r["n"] for r in gate_rows if r["metric"] == "Brier score")
    n_scored = next(r["n"] for r in gate_rows if r["row"] == "4" and r["metric"] == "scored")
    assert any(f"{n_gate} rows with a gate output" in d and f"{n_scored} scored rows" in d for d in limits)


def test_denominator_flow_holds_only_published_counts() -> None:
    table = re.search(r'<table id="denominator-flow">.*?</table>', _section(), re.S)
    assert table is not None
    shown = re.findall(r"<tr><td>([^<]+)</td><td class=\"n\">([0-9,]+)</td></tr>", table.group(0))
    published = [(r["metric"], f"{int(r['n']):,}") for r in _csv("eval_contract_rows.csv") if r["row"] == "4"]
    assert shown == published
    counts = {name: int(n.replace(",", "")) for name, n in shown}
    assert counts["rows"] - counts["pending"] - counts["unresolvable"] == counts["eligible"]
    assert counts["eligible"] - counts["hold_or_other"] == counts["scored"]
    assert "not all exclusive steps" in _section()


def test_timeline_names_the_issue_and_the_disclosure_sentence() -> None:
    section = _section()
    assert f'href="{build_report.ISSUE_URL}{build_report.CONTRACT_ISSUE}"' in section
    assert "2026-12-19 16:59:19 UTC" in section and "2026-12-19 13:19:43 UTC" in section
    assert build_report.html.escape(build_report.DISCLOSURE) in section
    assert section.count("<tr>", section.index('id="deviations"')) == len(build_report.DEVIATIONS) + 1
    assert (
        build_report.html.escape(build_report.DISCLOSURE + " " + build_report.figures_plotly.TIMELINE_NOTE) in section
    )


def test_bound_caveat_sits_directly_beside_every_bound_view() -> None:
    section = _section()
    caveat = f'<p class="caveat">{build_report.html.escape(build_report.figures_plotly.BOUND_CAVEAT)}</p>'
    assert section.count(caveat) == 3
    table_end = section.index("</table>", section.index('id="row1-bound"')) + len("</table>")
    assert section.startswith(caveat, table_end)
    for view in ("edge-bounds", "hit-rate-bounds"):
        figure_end = section.index("</figure>", section.index(f'id="evaluation-view-{view}"')) + len("</figure>")
        assert section.startswith(caveat, figure_end), view


def test_deviations_table_has_a_kind_per_row_and_the_model_card_matches() -> None:
    kinds = {"timing disclosure", "analysis change or omission", "verification limit"}
    assert [kind for _, kind, _ in build_report.DEVIATIONS] and {k for _, k, _ in build_report.DEVIATIONS} <= kinds
    section = _section()
    assert '<th scope="col">Kind</th>' in section[section.index('id="deviations"') :]
    for item, kind, _ in build_report.DEVIATIONS:
        assert f"<td>{build_report.html.escape(item)}</td><td>{kind}</td>" in section
    card = (ROOT / "docs" / "cards" / "model-card.md").read_text(encoding="utf-8")
    table = card[card.index("**Deviations and unresolved checks.**") :]
    rows = [
        ln.split("|")[1:4]
        for ln in table.splitlines()
        if ln.startswith("| ") and not ln.startswith(("| Item", "| ---"))
    ]
    assert [(i.strip(), k.strip()) for i, k, _ in rows[: len(build_report.DEVIATIONS)]] == [
        (i, k) for i, k, _ in build_report.DEVIATIONS
    ]
    fixed = next(i for i, _, _ in build_report.DEVIATIONS if "fixed D = 3" in i)
    assert "fixed before the digest" in fixed and "governs only the later study" in fixed


def test_vendored_plotly_is_the_installed_one_and_loads_by_relative_path() -> None:
    import plotly

    installed = Path(plotly.__file__).parent / "package_data" / "plotly.min.js"
    assert hashlib.sha256(PLOTLY_JS.read_bytes()).hexdigest() == PLOTLY_JS_SHA256
    assert PLOTLY_JS.read_bytes() == installed.read_bytes()
    assert PLOTLY_JS.read_bytes().startswith(b"/**\n* plotly.js")
    text = SNAPSHOT.read_text(encoding="utf-8")
    assert '<script src="plotly.min.js"></script>' in text
    assert not re.search(r"cdn\.|https?://[^\"'\s]*plotly", text, re.IGNORECASE)


def test_built_site_ships_plotly(tmp_path: Path) -> None:
    build_report.build(tmp_path)
    assert (tmp_path / "plotly.min.js").read_bytes() == PLOTLY_JS.read_bytes()


def test_footer_hash_ignores_line_endings(tmp_path: Path) -> None:
    lf, crlf = tmp_path / "lf.csv", tmp_path / "crlf.csv"
    lf.write_bytes(b"a,b\n1,2\n")
    crlf.write_bytes(b"a,b\r\n1,2\r\n")
    assert build_report.sha256(lf) == build_report.sha256(crlf)
    assert build_report.sha256(lf) == hashlib.sha256(b"a,b\n1,2\n").hexdigest()


def test_worked_example_literals_are_the_hand_values() -> None:
    from test_eval_hand_example import EXPECTED_MEAN, EXPECTED_VARIANCE, FOLD, frame

    from aer.evaluation.scoring import bound_template

    assert build_report.WORKED_EXAMPLE_MEAN == EXPECTED_MEAN
    assert build_report.WORKED_EXAMPLE_VARIANCE == EXPECTED_VARIANCE
    assert build_report.WORKED_EXAMPLE_N == len(FOLD)
    first = bound_template(frame(FOLD))[0]
    low, high = build_report.worked_example_bounds()
    assert abs(first.row1_lower - low) < 1e-12 and abs(first.row1_upper - high) < 1e-12
    section = _section()
    assert "Worked example (synthetic)" in section and f"{low:.4f} to {high:.4f}" in section
