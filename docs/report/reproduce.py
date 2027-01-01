"""Rebuild the published artefacts into a scratch folder and compare them with the committed ones.

Usage: uv run python docs/report/reproduce.py [--skip-control] [--keep]

Five steps, one output line per artefact (MATCH, DIFFERS or SKIPPED):

1. Control v3: the pre-registered control is run again with the functions docs/report/run_control_v3.py calls,
   written to the scratch folder and compared byte for byte with docs/data/detection_curve_v3.csv.
2. Figures: docs/report/build_figures.py is run with --out <scratch>/img and each SVG is compared with docs/img,
   ignoring only the sign of zero and the content-hashed element ids.
3. Exploratory diagnostic: docs/report/explore_zero_signal_v3.py is run with --seeds 300 --start 2000, the
   arguments of the committed file, its summary redirected to the scratch folder, and the file is compared byte for
   byte with docs/data/exploratory_zero_signal_v3.csv. Slow, so --skip-control skips it with the control.
4. Traceability: every docs/report/traceability.json row must name a figure, view and data files that exist, and
   every published figure (each SVG in docs/img and each view of docs/report/figures_plotly.py) must have a row.
5. Report: docs/report/build_report.py builds the page into <scratch>/site and the page is compared with the
   committed docs/report/page_snapshot.html, after the commit and the Python version in the footer are masked.
   A change to the data or to the wording therefore needs a deliberate update of the snapshot.

Every other file in docs/data is built outside this repository, so it prints `SKIPPED (built outside this
repository)` with its name.

The scratch folder is .scratch/reproduce inside the repository (gitignored). It is created and removed by the
script unless --keep is given. Nothing is written outside the repository folder, and docs/data is never written.
The last line is `RESULT: REPRODUCED`, or `RESULT: DIFFERS` with exit code 1 when any artefact differs.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[2]
SCRATCH = ROOT / ".scratch" / "reproduce"
REPORT_DIR = ROOT / "docs" / "report"
COMMITTED_CONTROL = ROOT / "docs" / "data" / "detection_curve_v3.csv"
COMMITTED_IMG = ROOT / "docs" / "img"
DATA_DIR = ROOT / "docs" / "data"
COMMITTED_EXPLORATORY = DATA_DIR / "exploratory_zero_signal_v3.csv"
PAGE_SNAPSHOT = REPORT_DIR / "page_snapshot.html"
TRACE_FILE = REPORT_DIR / "traceability.json"

MATCH = "MATCH"
DIFFERS = "DIFFERS"
SKIPPED = "SKIPPED"
PRIVATE_SKIP = "SKIPPED (built outside this repository)"
EXPLORATORY_LABEL = "docs/data/exploratory_zero_signal_v3.csv"
EXPLORATORY_ARGS = ["--seeds", "300", "--start", "2000", "--write"]
BENCH_PILOT = ROOT / ".scratch" / "bench" / "pilot.json"  # the only thing a run from seeds takes from an earlier one
REBUILT_DATA = frozenset({COMMITTED_CONTROL.name, COMMITTED_EXPLORATORY.name})


def portable(svg: bytes) -> bytes:
    """Drop what differs between platforms without changing the drawing: the sign of zero and hashed ids.

    Copied from `_portable` in tests/test_report_figures.py so that this script and the test agree.
    """
    text = re.sub(rb"(?<![\d.])-0(?![\d.])", b"0", svg)
    return re.sub(rb"\b([mp])[0-9a-f]{10}\b", rb"\1ID", text)


def compare_files(fresh: Path, committed: Path, normalise: Callable[[bytes], bytes] | None = None) -> str:
    """Return MATCH when both files exist and hold the same bytes (after `normalise`), else DIFFERS."""
    if not fresh.is_file() or not committed.is_file():
        return DIFFERS
    left, right = fresh.read_bytes(), committed.read_bytes()
    if normalise is not None:
        left, right = normalise(left), normalise(right)
    return MATCH if left == right else DIFFERS


def compare_svg_dirs(fresh_dir: Path, committed_dir: Path) -> dict[str, str]:
    """Compare every SVG name found in either folder; a name missing on one side is DIFFERS."""
    names = sorted({p.name for p in fresh_dir.glob("*.svg")} | {p.name for p in committed_dir.glob("*.svg")})
    return {name: compare_files(fresh_dir / name, committed_dir / name, portable) for name in names}


def normalise_page(page: bytes) -> bytes:
    """Mask the two footer values that differ between builds: the commit and the Python version."""
    text = re.sub(rb"Commit: <code>[^<]*</code>", b"Commit: <code>COMMIT</code>", page)
    return re.sub(rb"Built with Python [0-9.]+", b"Built with Python VERSION", text)


def private_data_files(data_dir: Path = DATA_DIR) -> list[str]:
    """Names of the data files that this repository cannot rebuild."""
    return sorted(
        p.name
        for p in data_dir.iterdir()
        if p.is_file()
        and p.name not in REBUILT_DATA
        and not p.name.startswith(("bench_", "panel_"))  # see check_bench, check_panel
    )


def load_module(name: str, path: Path) -> ModuleType:
    """Load a source file as a module, registering it in sys.modules first (dataclasses need that)."""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def run_control(scratch: Path) -> str:
    """Re-run the pre-registered control v3 into `scratch` and compare it with the committed CSV.

    Calls the functions docs/report/run_control_v3.py calls: prereg_v3.seeds and SIGNALS, run_cell_v3 and
    write_csv_v3. Slow: it fits every cell of the full grid.
    """
    sys.path.insert(0, str(ROOT / "src"))
    from aer.demo import prereg_v3
    from aer.demo.control_v3 import CellV3, run_cell_v3, write_csv_v3

    started = time.perf_counter()
    cells: list[CellV3] = []
    for signal in prereg_v3.SIGNALS:
        for seed in prereg_v3.seeds():
            cells.append(run_cell_v3(signal, seed))
    out = scratch / "detection_curve_v3.csv"
    scratch.mkdir(parents=True, exist_ok=True)
    write_csv_v3(cells, out)
    print(f"control v3: {len(cells)} cells in {time.perf_counter() - started:.1f} seconds")
    return compare_files(out, COMMITTED_CONTROL)


def check_figures(scratch: Path) -> dict[str, str]:
    """Rebuild the figures into `<scratch>/img` with build_figures.main and compare with docs/img."""
    module = load_module("build_figures", REPORT_DIR / "build_figures.py")
    out = scratch / "img"
    module.main(["--out", str(out)])
    return compare_svg_dirs(out, COMMITTED_IMG)


def check_bench(scratch: Path, data_dir: Path = DATA_DIR, img_dir: Path = COMMITTED_IMG / "bench") -> dict[str, str]:
    """Rebuild the bench tables and figures from the committed per-universe and long-format CSVs."""
    if not (data_dir / "bench_primary.csv").is_file():
        print("bench skipped: docs/data/bench_primary.csv does not exist yet")
        return {"bench tables and figures": SKIPPED}
    from aer.bench import analysis, figures

    out = scratch / "bench"
    analysis.derive(data_dir, out, data_dir / "bench_size_check.csv")
    figures.render(data_dir, out)
    names = ("bench_primary.csv", "bench_null_check.csv")
    results = {f"docs/data/{n}": compare_files(out / n, data_dir / n) for n in names}
    results.update({f"docs/img/bench/{n}": status for n, status in compare_svg_dirs(out, img_dir).items()})
    return results


def check_panel(scratch: Path, data_dir: Path = DATA_DIR) -> dict[str, str]:
    """Rebuild the answers of the panel model bench from its committed tables."""
    names = ("panel_tests.csv", "panel_null_check.csv", "panel_adoption.csv")
    if not (data_dir / names[0]).is_file():
        print("panel bench skipped: docs/data/panel_tests.csv does not exist yet")
        return {"panel bench tables": SKIPPED}
    from aer.panel_bench import analysis

    out = scratch / "panel"
    analysis.derive(data_dir, out)
    return {f"docs/data/{n}": compare_files(out / n, data_dir / n) for n in names}


def _run_tool(name: str, *args: str) -> None:
    script = str(ROOT / "tools" / name)
    subprocess.run([sys.executable, script, *args], check=True, cwd=ROOT)  # noqa: S603  # fixed arguments


def bench_from_seeds(scratch: Path) -> dict[str, str]:
    """Run the harness and the analysis from nothing into `<scratch>/seeds` and compare.

    It takes one to three nights and needs the pilot's settings. It is a clean run, so no checkpoint of an earlier run
    is reused.
    """
    from aer.bench import universe

    out = scratch / "seeds"
    bench_dir = out / "bench"
    ckpt = bench_dir / "ckpt"
    if ckpt.is_dir() and any(ckpt.iterdir()):
        raise RuntimeError(f"refused: {ckpt} is not empty")
    bench_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(BENCH_PILOT, bench_dir / "pilot.json")
    _run_tool("bench_run.py", "--root", str(bench_dir))
    computed = len(list(ckpt.glob("*/*.parquet")))
    print(f"bench from seeds: {computed} checkpoints computed")
    expected = len(universe.CELLS) * len(universe.UNIVERSE_SEEDS)
    if computed != expected:
        raise RuntimeError(f"the run left {computed} checkpoints, not {expected}")
    _run_tool("bench_analyse.py", "--ckpt", str(ckpt), "--out", str(out))
    data = out / "docs" / "data"
    names = {p.name for folder in (data, DATA_DIR) for p in folder.glob("bench_*.csv")}
    names.discard("bench_size_check.csv")  # made from the pilot's proxy, not from the seeds
    results = {f"from seeds: docs/data/{n}": compare_files(data / n, DATA_DIR / n) for n in sorted(names)}
    figures = compare_svg_dirs(out / "docs" / "img" / "bench", COMMITTED_IMG / "bench")
    results.update({f"from seeds: docs/img/bench/{n}": status for n, status in figures.items()})
    return results


def check_exploratory(scratch: Path) -> str:
    """Re-run the exploratory diagnostic with its summary written to `scratch` and compare it with the committed CSV."""
    module = load_module("explore_zero_signal_v3", REPORT_DIR / "explore_zero_signal_v3.py")
    scratch.mkdir(parents=True, exist_ok=True)
    out = scratch / COMMITTED_EXPLORATORY.name
    module.SUMMARY_PATH = out
    with contextlib.redirect_stdout(io.StringIO()):
        module.main(EXPLORATORY_ARGS)
    return compare_files(out, COMMITTED_EXPLORATORY)


def check_traceability(trace_file: Path = TRACE_FILE, img_dir: Path = COMMITTED_IMG) -> dict[str, str]:
    """One status per traceability row (its figure, view and data files exist) and per published figure (it has a row)."""
    rows = json.loads(trace_file.read_text(encoding="utf-8"))
    views = load_module("figures_plotly", REPORT_DIR / "figures_plotly.py")
    out: dict[str, str] = {}
    named = {str(row["figure"]) for row in rows}
    published = {f"docs/img/{p.name}" for p in img_dir.glob("*.svg")}
    for stage in views.STAGES:
        for view_fn, paths in views.stage_views(stage, DATA_DIR, DATA_DIR):
            published.add(str(view_fn(*paths).layout.meta["trace_row"]))
    for row in rows:
        figure_file, _, view = str(row["figure"]).partition("::")
        exists = (ROOT / figure_file).is_file() and (not view or callable(getattr(views, view, None)))
        exists = exists and all((ROOT / str(name)).is_file() for name in row["data_files"])
        exists = exists and str(row["figure"]) in published
        out[f"traceability row {row['figure']}"] = MATCH if exists else DIFFERS
    for figure in sorted(published):
        out[f"traceability of {figure}"] = MATCH if figure in named else DIFFERS
    return out


def check_report(scratch: Path) -> str:
    """Build the report page into `<scratch>/site` and compare it with the committed snapshot."""
    module = load_module("build_report", REPORT_DIR / "build_report.py")
    index = Path(module.build(scratch / "site"))
    return compare_files(index, PAGE_SNAPSHOT, normalise_page)


def _guarded(step: Callable[[], str], label: str) -> str:
    """Run a step that returns one status; an exception is reported on stderr and counts as DIFFERS."""
    try:
        return step()
    except Exception as error:  # any failure to rebuild means the artefact is not reproduced
        print(f"{label}: failed with {type(error).__name__}: {error}", file=sys.stderr)
        return DIFFERS


def _remove_scratch(scratch: Path) -> None:
    """Remove the scratch folder; refuses any folder not named `reproduce`."""
    if scratch.name == "reproduce" and scratch.exists():
        shutil.rmtree(scratch)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the steps, print one line per artefact and return 0 when nothing differs, else 1."""
    parser = argparse.ArgumentParser(
        description="Rebuild the published artefacts into .scratch/reproduce and compare them with the committed ones.",
        epilog="The control step is slow: it re-runs every cell of the pre-registered grid (all signals and seeds).",
    )
    parser.add_argument(
        "--skip-control",
        action="store_true",
        help="skip the control v3 and exploratory re-runs (slow: they fit every cell of the grid and 300 seeds)",
    )
    parser.add_argument("--keep", action="store_true", help="keep the scratch folder .scratch/reproduce")
    parser.add_argument(
        "--bench-from-seeds", action="store_true", help="also re-run the whole ML bench (one to three nights)"
    )
    args = parser.parse_args(argv)

    scratch = SCRATCH
    _remove_scratch(scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    results: list[tuple[str, str]] = []
    try:
        if args.skip_control:
            results.append(("docs/data/detection_curve_v3.csv", SKIPPED))
            results.append((EXPLORATORY_LABEL, SKIPPED))
        else:
            results.append(("docs/data/detection_curve_v3.csv", _guarded(lambda: run_control(scratch), "control v3")))
            results.append((EXPLORATORY_LABEL, _guarded(lambda: check_exploratory(scratch), "exploratory")))
        try:
            figures = check_figures(scratch)
        except Exception as error:
            print(f"figures: failed with {type(error).__name__}: {error}", file=sys.stderr)
            figures = {"docs/img": DIFFERS}
        results.extend((f"docs/img/{name}", status) for name, status in figures.items())
        try:
            results.extend(check_traceability().items())
        except Exception as error:
            print(f"traceability: failed with {type(error).__name__}: {error}", file=sys.stderr)
            results.append(("traceability", DIFFERS))
        results.append(("report page", _guarded(lambda: check_report(scratch), "report")))
        bench = [check_bench, check_panel] + ([bench_from_seeds] if args.bench_from_seeds else [])
        for step in bench:
            try:
                results.extend(step(scratch).items())
            except Exception as error:
                print(f"bench: failed with {type(error).__name__}: {error}", file=sys.stderr)
                results.append(("bench tables and figures", DIFFERS))
        results.extend((f"docs/data/{name}", PRIVATE_SKIP) for name in private_data_files())
    finally:
        if not args.keep:
            _remove_scratch(scratch)
    for label, status in results:
        print(f"{status:8} {label}")
    reproduced = all(status != DIFFERS for _, status in results)
    print("RESULT: REPRODUCED" if reproduced else "RESULT: DIFFERS")
    return 0 if reproduced else 1


if __name__ == "__main__":
    raise SystemExit(main())
