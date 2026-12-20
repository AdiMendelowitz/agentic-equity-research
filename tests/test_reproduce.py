"""The reproduction command compares artefacts correctly and can skip the slow control run."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("reproduce", ROOT / "docs" / "report" / "reproduce.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Register before exec: @dataclass under `from __future__ import annotations` looks the class's
    # module up in sys.modules (Python docs recipe for importing a source file directly).
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


reproduce = _load()


def _write(path: Path, data: bytes) -> Path:
    path.write_bytes(data)
    return path


def test_identical_bytes_match(tmp_path: Path) -> None:
    a = _write(tmp_path / "a.csv", b"x,y\n1,2\n")
    b = _write(tmp_path / "b.csv", b"x,y\n1,2\n")
    assert reproduce.compare_files(a, b) == "MATCH"


def test_one_changed_byte_differs(tmp_path: Path) -> None:
    a = _write(tmp_path / "a.csv", b"x,y\n1,2\n")
    b = _write(tmp_path / "b.csv", b"x,y\n1,3\n")
    assert reproduce.compare_files(a, b) == "DIFFERS"


def test_missing_file_differs(tmp_path: Path) -> None:
    a = _write(tmp_path / "a.csv", b"x\n")
    assert reproduce.compare_files(a, tmp_path / "absent.csv") == "DIFFERS"
    assert reproduce.compare_files(tmp_path / "absent.csv", a) == "DIFFERS"


def test_portable_treats_negative_zero_and_zero_alike() -> None:
    assert reproduce.portable(b"M -0 5.4 L -5.4 -0") == reproduce.portable(b"M 0 5.4 L -5.4 0")
    assert reproduce.portable(b"M -0.5 1") != reproduce.portable(b"M 0.5 1")
    assert reproduce.portable(b'id="mc91ad6a70d"') == reproduce.portable(b'id="m236070abc9"')


def test_svg_comparison_uses_the_portable_form(tmp_path: Path) -> None:
    fresh, committed = tmp_path / "fresh", tmp_path / "committed"
    fresh.mkdir()
    committed.mkdir()
    _write(fresh / "same.svg", b'<path id="mc91ad6a70d" d="M -0 1"/>')
    _write(committed / "same.svg", b'<path id="m236070abc9" d="M 0 1"/>')
    _write(fresh / "changed.svg", b'<path d="M 0 1"/>')
    _write(committed / "changed.svg", b'<path d="M 0 2"/>')
    _write(fresh / "only_fresh.svg", b"<svg/>")
    _write(committed / "only_committed.svg", b"<svg/>")
    result = reproduce.compare_svg_dirs(fresh, committed)
    assert result == {
        "changed.svg": "DIFFERS",
        "only_committed.svg": "DIFFERS",
        "only_fresh.svg": "DIFFERS",
        "same.svg": "MATCH",
    }


def test_skip_control_marks_it_skipped_without_running_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def explode(scratch: Path) -> str:
        raise AssertionError("the control must not run with --skip-control")

    monkeypatch.setattr(reproduce, "SCRATCH", tmp_path / "reproduce")
    monkeypatch.setattr(reproduce, "run_control", explode)
    monkeypatch.setattr(reproduce, "check_figures", lambda scratch: {"one.svg": "MATCH"})
    monkeypatch.setattr(reproduce, "check_exploratory", lambda scratch: "MATCH")
    monkeypatch.setattr(reproduce, "check_report", lambda scratch: "MATCH")
    assert reproduce.main(["--skip-control"]) == 0
    out = capsys.readouterr().out
    assert "SKIPPED  docs/data/detection_curve_v3.csv" in out
    assert "SKIPPED  docs/data/exploratory_zero_signal_v3.csv" in out
    for name in reproduce.private_data_files():
        assert f"{reproduce.PRIVATE_SKIP} docs/data/{name}" in out
    assert out.strip().endswith("RESULT: REPRODUCED")
    assert not (tmp_path / "reproduce").exists()


def test_cards_quote_the_published_counts() -> None:
    model = (ROOT / "docs" / "cards" / "model-card.md").read_text(encoding="utf-8")
    data = (ROOT / "docs" / "cards" / "data-card.md").read_text(encoding="utf-8")
    assert "314 of 629" in model and "350 of 629" in model and "64 of the 120" in model
    assert "2,321 ticker-days" in data and "314 of 629" in data
    assert "22 completed with exit code 0" in data


def test_any_difference_gives_exit_code_one_and_keep_leaves_scratch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(reproduce, "SCRATCH", tmp_path / "reproduce")
    monkeypatch.setattr(reproduce, "check_figures", lambda scratch: {"one.svg": "DIFFERS"})
    monkeypatch.setattr(reproduce, "check_exploratory", lambda scratch: "MATCH")
    monkeypatch.setattr(reproduce, "check_report", lambda scratch: "MATCH")
    assert reproduce.main(["--skip-control", "--keep"]) == 1
    assert capsys.readouterr().out.strip().endswith("RESULT: DIFFERS")
    assert (tmp_path / "reproduce").is_dir()


def test_a_step_that_raises_gives_exit_code_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def explode(scratch: Path) -> str:
        raise RuntimeError("page build failed")

    monkeypatch.setattr(reproduce, "SCRATCH", tmp_path / "reproduce")
    monkeypatch.setattr(reproduce, "check_figures", lambda scratch: {"one.svg": "MATCH"})
    monkeypatch.setattr(reproduce, "check_exploratory", lambda scratch: "MATCH")
    monkeypatch.setattr(reproduce, "check_report", explode)
    assert reproduce.main(["--skip-control"]) == 1
    captured = capsys.readouterr()
    assert "DIFFERS  report page" in captured.out
    assert "RuntimeError" in captured.err


def test_a_figure_build_that_raises_is_reported_as_differing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def explode(scratch: Path) -> dict[str, str]:
        raise ValueError("unexpected header")

    monkeypatch.setattr(reproduce, "SCRATCH", tmp_path / "reproduce")
    monkeypatch.setattr(reproduce, "check_figures", explode)
    monkeypatch.setattr(reproduce, "check_exploratory", lambda scratch: "MATCH")
    monkeypatch.setattr(reproduce, "check_report", lambda scratch: "MATCH")
    assert reproduce.main(["--skip-control"]) == 1
    assert capsys.readouterr().out.strip().endswith("RESULT: DIFFERS")


def test_private_data_files_are_named_and_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(reproduce, "SCRATCH", tmp_path / "reproduce")
    monkeypatch.setattr(reproduce, "check_figures", lambda scratch: {})
    monkeypatch.setattr(reproduce, "check_exploratory", lambda scratch: "MATCH")
    monkeypatch.setattr(reproduce, "check_report", lambda scratch: "MATCH")
    assert reproduce.main(["--skip-control"]) == 0
    lines = capsys.readouterr().out.splitlines()
    skipped = [line for line in lines if line.startswith("SKIPPED (built outside this repository)")]
    assert sorted(line.split("docs/data/")[1] for line in skipped) == sorted(reproduce.private_data_files())
    assert "eval_sample.csv" in reproduce.private_data_files()
    assert "detection_curve_v3.csv" not in reproduce.private_data_files()
    assert "exploratory_zero_signal_v3.csv" not in reproduce.private_data_files()


def test_page_comparison_ignores_only_the_commit_and_python_version() -> None:
    page = b"<p>Commit: <code>abc123def456</code>. Built with Python 3.14.0.</p><p>0.516</p>"
    other = b"<p>Commit: <code>local build</code>. Built with Python 3.12.1.</p><p>0.516</p>"
    changed = b"<p>Commit: <code>local build</code>. Built with Python 3.12.1.</p><p>0.517</p>"
    assert reproduce.normalise_page(page) == reproduce.normalise_page(other)
    assert reproduce.normalise_page(page) != reproduce.normalise_page(changed)


def test_the_report_page_equals_the_committed_snapshot(tmp_path: Path) -> None:
    assert reproduce.check_report(tmp_path) == "MATCH"


def test_a_changed_page_differs_from_the_snapshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stale = tmp_path / "page_snapshot.html"
    stale.write_bytes(reproduce.PAGE_SNAPSHOT.read_bytes().replace(b"0.499", b"0.498", 1))
    monkeypatch.setattr(reproduce, "PAGE_SNAPSHOT", stale)
    assert reproduce.check_report(tmp_path / "scratch") == "DIFFERS"


def test_exploratory_step_compares_the_regenerated_summary_with_the_committed_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Fake:
        SUMMARY_PATH = Path("unset")

        def main(self, argv: list[str]) -> int:
            assert argv == reproduce.EXPLORATORY_ARGS
            self.SUMMARY_PATH.write_bytes(committed.read_bytes() + extra)
            return 0

    committed = tmp_path / "committed.csv"
    committed.write_bytes(b"metric,value\nseeds,46.0000\n")
    monkeypatch.setattr(reproduce, "COMMITTED_EXPLORATORY", committed)
    monkeypatch.setattr(reproduce, "load_module", lambda name, path: Fake())
    extra = b""
    assert reproduce.check_exploratory(tmp_path / "scratch") == "MATCH"
    extra = b"seeds,47.0000\n"
    assert reproduce.check_exploratory(tmp_path / "scratch") == "DIFFERS"


def test_without_skip_control_both_slow_steps_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ran: list[str] = []
    monkeypatch.setattr(reproduce, "SCRATCH", tmp_path / "reproduce")
    monkeypatch.setattr(reproduce, "run_control", lambda scratch: ran.append("control") or "MATCH")
    monkeypatch.setattr(reproduce, "check_exploratory", lambda scratch: ran.append("exploratory") or "DIFFERS")
    monkeypatch.setattr(reproduce, "check_figures", lambda scratch: {})
    monkeypatch.setattr(reproduce, "check_report", lambda scratch: "MATCH")
    assert reproduce.main([]) == 1
    assert ran == ["control", "exploratory"]
    assert "DIFFERS  docs/data/exploratory_zero_signal_v3.csv" in capsys.readouterr().out


def test_the_exploratory_step_uses_the_arguments_of_the_committed_file() -> None:
    committed = (ROOT / "docs" / "data" / "exploratory_zero_signal_v3.csv").read_text(encoding="utf-8")
    assert "seeds,300.0000" in committed and "first_seed,2000.0000" in committed
    assert reproduce.EXPLORATORY_ARGS == ["--seeds", "300", "--start", "2000", "--write"]


def test_traceability_rows_and_published_figures_match_both_ways(tmp_path: Path) -> None:
    import json

    trace = ROOT / "docs" / "report" / "traceability.json"
    assert set(reproduce.check_traceability().values()) == {"MATCH"}
    rows = json.loads(trace.read_text(encoding="utf-8"))
    dangling = tmp_path / "dangling.json"
    dangling.write_text(json.dumps(rows + [{**rows[0], "figure": "docs/img/absent.svg"}]), encoding="utf-8")
    assert reproduce.check_traceability(dangling)["traceability row docs/img/absent.svg"] == "DIFFERS"
    missing = tmp_path / "missing.json"
    missing.write_text(json.dumps([r for r in rows if not r["figure"].endswith("::fig_edge_bounds")]), encoding="utf-8")
    result = reproduce.check_traceability(missing)
    assert result["traceability of docs/report/figures_plotly.py::fig_edge_bounds"] == "DIFFERS"
    svg_missing = tmp_path / "svg_missing.json"
    svg_missing.write_text(json.dumps([r for r in rows if r["figure"] != "docs/img/ml_gate.svg"]), encoding="utf-8")
    assert reproduce.check_traceability(svg_missing)["traceability of docs/img/ml_gate.svg"] == "DIFFERS"
    retired = tmp_path / "retired.json"
    retired.write_text(
        json.dumps(rows + [{**rows[0], "figure": "docs/report/figures_plotly.py::finish"}]), encoding="utf-8"
    )
    assert reproduce.check_traceability(retired)["traceability row docs/report/figures_plotly.py::finish"] == "DIFFERS"


def test_a_broken_traceability_row_fails_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(reproduce, "SCRATCH", tmp_path / "reproduce")
    monkeypatch.setattr(reproduce, "check_figures", lambda scratch: {"one.svg": "MATCH"})
    monkeypatch.setattr(reproduce, "check_report", lambda scratch: "MATCH")
    monkeypatch.setattr(reproduce, "check_traceability", lambda: {"traceability of docs/img/x.svg": "DIFFERS"})
    assert reproduce.main(["--skip-control"]) == 1
    assert "DIFFERS  traceability of docs/img/x.svg" in capsys.readouterr().out


def test_an_svg_on_disk_with_no_traceability_row_differs(tmp_path: Path) -> None:
    import json
    import shutil

    img = tmp_path / "img"
    shutil.copytree(reproduce.COMMITTED_IMG, img)
    rows = json.loads(reproduce.TRACE_FILE.read_text(encoding="utf-8"))
    assert set(reproduce.check_traceability(reproduce.TRACE_FILE, img).values()) == {"MATCH"}
    (img / "extra_figure.svg").write_bytes(b"<svg/>")
    result = reproduce.check_traceability(reproduce.TRACE_FILE, img)
    assert result["traceability of docs/img/extra_figure.svg"] == "DIFFERS"
    assert [k for k, v in result.items() if v == "DIFFERS"] == ["traceability of docs/img/extra_figure.svg"]
    assert not any(r["figure"] == "docs/img/extra_figure.svg" for r in rows)


def test_a_figure_name_on_one_side_only_fails_the_run_in_either_direction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fresh, committed = tmp_path / "fresh", tmp_path / "committed"
    fresh.mkdir()
    committed.mkdir()
    _write(fresh / "both.svg", b"<svg/>")
    _write(committed / "both.svg", b"<svg/>")
    assert set(reproduce.compare_svg_dirs(fresh, committed).values()) == {"MATCH"}
    for side, name in ((fresh, "new_in_build.svg"), (committed, "gone_from_build.svg")):
        _write(side / name, b"<svg/>")
        result = reproduce.compare_svg_dirs(fresh, committed)
        assert result[name] == "DIFFERS"
        monkeypatch.setattr(reproduce, "SCRATCH", tmp_path / "reproduce")
        monkeypatch.setattr(reproduce, "check_figures", lambda scratch: reproduce.compare_svg_dirs(fresh, committed))
        monkeypatch.setattr(reproduce, "check_exploratory", lambda scratch: "MATCH")
        monkeypatch.setattr(reproduce, "check_report", lambda scratch: "MATCH")
        assert reproduce.main(["--skip-control"]) == 1
        assert f"DIFFERS  docs/img/{name}" in capsys.readouterr().out
        (side / name).unlink()
