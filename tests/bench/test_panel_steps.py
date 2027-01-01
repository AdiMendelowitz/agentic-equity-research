"""The command-line steps, resume, the frozen files and the sealed-price step on made-up prices."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

from aer.bench import protocol
from aer.demo.generate import synthetic_series
from aer.panel_bench import analysis, cells, harness, manifest, real

ROOT = Path(__file__).resolve().parents[2]
SEEDS = (6702, 6703)
ISSUE = "https://github.com/AdiMendelowitz/agentic-equity-research/issues/1"


def _copy_hashed(root: Path) -> None:
    for path in manifest.hashed_paths(ROOT):
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / path, root / path)


@pytest.fixture
def tool() -> ModuleType:
    spec = importlib.util.spec_from_file_location("panel_bench_tool", ROOT / "tools" / "panel_bench.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def tree(tmp_path: Path, tool: ModuleType) -> Path:
    _copy_hashed(tmp_path)
    assert tool.main(["manifest"], root=tmp_path) == 0
    return tmp_path


@pytest.fixture
def two_cells(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only the parent process reads these; a worker gets its cell and seed as arguments."""
    monkeypatch.setattr(cells, "CELLS", {k: cells.CELLS[k] for k in ("none", "switch-off")})
    monkeypatch.setattr(cells, "UNIVERSE_SEEDS", SEEDS[:1])
    monkeypatch.setattr(cells, "PILOT_SEED", SEEDS[1])
    monkeypatch.setattr(harness, "CONTRASTS", {"P1": ("none", "panel-v1", "up-rate")})
    monkeypatch.setattr(harness.first_bench, "throughput", lambda workers, size: 60.0 * workers)
    monkeypatch.setattr(harness.machine, "free_mb", lambda: 1e5)


def test_pilot_run_and_resume(
    tree: Path, tool: ModuleType, two_cells: None, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    size = protocol.Size(3, (790,), 856, 3, n_estimators=5, worker_counts=(1, 2))
    with pytest.raises(SystemExit, match="run pilot first"):
        tool.main(["run"], root=tree, size=size)
    capsys.readouterr()
    tool.main(["pilot"], root=tree, size=size)
    printed = capsys.readouterr().out
    assert "identical bytes" in printed and "projected hours" in printed
    assert "loss" not in printed  # a pilot shows spreads, never a result
    tool.main(["run"], root=tree, size=size)
    assert "2/2" in capsys.readouterr().out
    tool.main(["run"], root=tree, size=size)
    assert "finished: 2, to compute: 0" in capsys.readouterr().out

    ckpt = tree / ".scratch" / "panel-bench" / "ckpt"
    digest = manifest.digest(tree)
    tables = analysis.tables(ckpt, size, digest)
    assert len(tables["universes"]) == 2 * 8 and {r["period"] for r in tables["switch"]} == {"before"}
    assert {r["policy"] for r in tables["policies"]} == set(analysis.POLICIES)
    (ckpt / "none" / f"{SEEDS[0]}.parquet").write_bytes(b"cut off")
    with pytest.raises(SystemExit, match="1 of 2"):
        analysis.tables(ckpt, size, digest)

    with (tree / "uv.lock").open("ab") as handle:
        handle.write(b"#\n")
    with pytest.raises(SystemExit, match="does not match the current tree"):
        tool.main(["run"], root=tree, size=size)


def test_every_module_that_a_run_loads_is_hashed() -> None:
    code = (
        "import json, sys\n"
        "from aer.bench import protocol\n"
        "from aer.panel_bench import analysis, harness, manifest, real\n"
        "harness.compute('none', 6702, protocol.Size(2, (790,), 853, 2, n_estimators=2))\n"
        "print(json.dumps([m.__file__ for n, m in list(sys.modules.items()) if n == 'aer' or n.startswith('aer.')]))"
    )
    done = subprocess.run(  # noqa: S603  # this interpreter, fixed code
        [sys.executable, "-c", code], capture_output=True, text=True, encoding="utf-8", cwd=ROOT, check=True
    )
    loaded = {Path(f).resolve().relative_to(ROOT).as_posix() for f in json.loads(done.stdout.splitlines()[-1])}
    assert not loaded - set(manifest.hashed_paths(ROOT))


def test_every_hashed_path_has_an_lf_rule() -> None:
    rules = (ROOT / ".gitattributes").read_text(encoding="utf-8")
    for path in manifest.hashed_paths(ROOT):
        folder = next((f for f in manifest.PACKAGES if path.startswith(f"{f}/")), None)
        assert f"{folder}/*.py eol=lf\n" in rules if folder else f"{path} eol=lf\n" in rules, path


# --- the sealed-price step, on made-up prices ---

N = 900
CUT = 780  # the made-up sealed file starts here


def _history(jump: bool = False) -> pd.DataFrame:
    tables = []
    for i, ticker in enumerate(["SPY", "GOOG", "AAA", "BBB", "CCC", "DDD"]):
        prices = synthetic_series(ticker, N, 6710 + i, 0.0).prices.drop(columns="Stock Splits")
        if jump and ticker == "DDD":
            prices.loc[prices.index[800] :, ["Open", "High", "Low", "Close"]] *= 1.8
        table = prices.rename(columns=str.lower).assign(ticker=ticker, adj_close=prices["Close"])
        tables.append(table.rename_axis("date").reset_index())
    new = tables[-1].iloc[600:].assign(ticker="NEW")  # listed too late to have enough rows
    return pd.concat([*tables, new], ignore_index=True)


@pytest.fixture(scope="module")
def panel() -> real.Panel:
    return real.build(_history(jump=True))


def test_the_market_the_second_share_class_and_short_histories_are_left_out(panel: real.Panel) -> None:
    assert set(panel.frames) == {"AAA", "BBB", "CCC", "DDD"} and panel.refused == ["NEW"]
    assert real.eligible(panel, CUT) == ["AAA", "BBB", "CCC", "DDD"]


def test_a_ticker_leaves_at_a_jump_that_the_live_check_refuses(panel: real.Panel) -> None:
    assert panel.first_refusal == {"DDD": 800}
    frame = panel.frames["DDD"]
    assert frame.index[-1] == 799 and frame.loc[795:799, "label"].tolist() == [1.0] * 5
    assert "DDD" not in real.eligible(panel, 840)
    rows = real.compute(panel, CUT)
    assert rows["session"][rows["ticker"] == "DDD"].max() == 799


def test_incomplete_repeated_and_off_market_rows_are_left_out(capsys: pytest.CaptureFixture) -> None:
    history = _history()
    row = {t: history.index[history["ticker"] == t] for t in ("SPY", "AAA", "BBB", "CCC")}
    history.loc[row["AAA"][830], ["open", "close"]] = np.nan
    history.loc[row["BBB"][700], "volume"] = np.nan
    repeated = history.loc[[row["CCC"][820]]]
    broken = real.build(pd.concat([history.drop(row["SPY"][810]), repeated], ignore_index=True))
    assert "left out as repeated, incomplete or off the market's dates: 9" in capsys.readouterr().out
    assert broken.refused == ["NEW"] and not broken.first_refusal
    assert all((f.index >= 0).all() and f.index.is_unique for f in broken.frames.values())
    labels = broken.frames["AAA"]["label"]
    assert labels.loc[890] in (0.0, 1.0) and labels.loc[780:850].isna().sum() == 2  # no row five sessions later
    rows = real.compute(broken, CUT)
    assert len({len(v) for v in rows.values()}) == 1 and {"AAA", "BBB", "CCC", "DDD"} == set(rows["ticker"])


def test_a_halt_in_volume_ends_a_ticker_there_and_changes_nothing_before(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(real, "REAL_ARMS", ("up-rate", "blend-v1", "panel-v1"))
    halted = _history()
    halted.loc[halted.index[halted["ticker"] == "AAA"][810:816], "volume"] = 0
    broken = real.build(halted)
    assert broken.first_refusal == {"AAA": 813} and broken.frames["AAA"].index[-1] == 812
    before, after = real.compute(real.build(_history()), CUT), real.compute(broken, CUT)
    early = [r["prob"][r["session"] < 810] for r in (before, after)]
    assert np.array_equal(*early)


def test_a_ticker_that_the_released_model_cannot_fit_leaves_every_arm(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.setattr(real, "REAL_ARMS", ("up-rate", "blend-v1", "panel-v1"))
    made = real.build(_history())
    made.frames["BBB"].loc[: CUT - 5, "label"] = 1.0
    rows = real.compute(made, CUT)
    assert set(rows["ticker"]) == {"AAA", "CCC", "DDD"}
    assert "left out of every arm, blend-v1 cannot be fitted: BBB" in capsys.readouterr().out


def test_prices_after_a_session_change_no_earlier_prediction(panel: real.Panel, monkeypatch) -> None:
    monkeypatch.setattr(real, "REAL_ARMS", ("up-rate", "blend-v1", "panel-v1"))
    later = _history(jump=True)
    at = later.groupby("ticker").cumcount() >= 811
    later.loc[at & (later["ticker"] != "NEW"), ["open", "high", "low", "close", "adj_close"]] *= 1.07
    before, after = real.compute(panel, CUT), real.compute(real.build(later), CUT)
    early = before["session"] <= 810
    assert np.array_equal(before["prob"][early], after["prob"][early])


def test_the_sealed_step_needs_the_public_digest_and_opens_once(
    tree: Path, tool: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tree / "history"
    folder.mkdir()
    history = _history()
    first_sealed = history.loc[history["ticker"] == "SPY", "date"].iloc[CUT]
    files = []
    for name, part in (("a.csv", history["date"] < first_sealed), ("b.csv", history["date"] >= first_sealed)):
        history[part].to_csv(folder / name, index=False)
        files.append((name, hashlib.sha256((folder / name).read_bytes()).hexdigest()))
    run = real.run
    monkeypatch.setattr(real, "MIN_NAMES", 3)
    monkeypatch.setattr(real, "run", lambda f, w: run(f, 1, start=first_sealed, files=tuple(files)))
    monkeypatch.setattr(real, "EXPLORED", files[0])
    monkeypatch.setattr(real, "SEALED", files[1])
    states = {("none", 7000): "missing"}
    monkeypatch.setattr(harness, "scan", lambda root, size, digest: states)
    monkeypatch.setattr(harness, "workers_now", lambda measured: 1)
    monkeypatch.setattr(harness, "load_pilot", lambda folder, digest: {})
    answered = []
    monkeypatch.setattr(tool, "answers", answered.append)
    data = tree / ".scratch" / "panel-bench" / "results"
    data.mkdir(parents=True)
    step = ["sealed", "--history", str(folder), "--issue"]
    with pytest.raises(SystemExit, match="public issue"):
        tool.main([*step, "later"], root=tree)
    with pytest.raises(SystemExit, match="synthetic part first"):
        tool.main([*step, ISSUE], root=tree)
    (data / "panel_tests.csv").write_text("test\n", encoding="utf-8")
    opened = tree / ".scratch" / "panel-bench" / "sealed-opened.json"
    with pytest.raises(SystemExit, match="not complete"):
        tool.main([*step, ISSUE], root=tree)
    states["none", 7000] = "complete"
    whole_file = (folder / "b.csv").read_bytes()
    (folder / "b.csv").write_bytes(whole_file + b"x")
    with pytest.raises(SystemExit, match="not the frozen file"):
        tool.main([*step, ISSUE], root=tree)
    (folder / "b.csv").write_bytes(whole_file)
    assert not opened.exists()  # a refusal is not an opening

    # a crash that leaves no answer may be repaired, and only on request
    analysis.record(opened, digest="0" * 64, issue=ISSUE, at="then")
    with pytest.raises(SystemExit, match="another digest"):
        tool.main([*step, ISSUE], root=tree)
    tool.main([*step, ISSUE, "--repaired"], root=tree)
    assert answered == [data] and list(opened.parent.glob("sealed-repaired-*.json"))
    with pytest.raises(SystemExit, match="already has an answer"):
        tool.main([*step, ISSUE, "--repaired"], root=tree)
    opened.unlink()
    tool.main([*step, ISSUE], root=tree)
    assert answered == [data, data]

    blocks = pd.read_csv(data / "panel_real_blocks.csv")
    assert set(blocks["arm"]) == set(real.REAL_ARMS) and blocks["block"].max() == (N - 5 - CUT - 1) // real.BLOCK
    assert blocks.groupby("arm")["n"].sum().eq(4 * (N - 5 - CUT)).all()
    whole = pd.read_csv(data / "panel_real_summary.csv").set_index("arm")["log_loss"]
    for arm, part in blocks.groupby("arm"):
        assert np.average(part["log_loss"], weights=part["n"]) == pytest.approx(whole[arm])
    assert pd.read_csv(data / "panel_real_bands.csv").groupby("arm")["n"].sum().eq(4 * (N - 5 - CUT)).all()
    assert not {"open", "close", "ticker"} & set(blocks.columns)

    record = json.loads(opened.read_text(encoding="utf-8"))
    assert record["issue"] == ISSUE and record["digest"] == manifest.digest(tree)
    opened.write_text(json.dumps({**record, "digest": "0" * 64}), encoding="utf-8")
    with pytest.raises(SystemExit, match="another digest"):
        tool.main([*step, ISSUE], root=tree)


def test_a_price_file_that_is_not_the_frozen_one_is_refused(tmp_path: Path) -> None:
    (tmp_path / "x.csv").write_text("ticker,date\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="not the frozen file"):
        real.read(tmp_path / "x.csv", "0" * 64)
