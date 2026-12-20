from __future__ import annotations

import csv
import hashlib
import importlib.metadata as md
import importlib.util
import math
import os
import sqlite3
import sys
from datetime import date
from pathlib import Path
from statistics import NormalDist
from types import ModuleType, SimpleNamespace

import pandas as pd
import pytest

from aer.utils.trading_calendar import add_trading_days

ROOT = Path(__file__).resolve().parent.parent
ANCHOR = date(2025, 1, 2)
SOURCES = {
    "src/aer/evaluation/scoring.py": b"scoring bytes\n",
    "src/aer/evaluation/inference.py": b"inference bytes\n",
    "src/aer/utils/trading_calendar.py": b"calendar bytes\n",
}
DEV = [(10, True, False), (11, True, False), (12, False, True), (13, True, False)]
M9 = [(20, True, False), (21, False, True), (22, True, False)]
GATE = {20: (0.8, 0.2), 21: (0.3, 0.5), 22: (0.8, 0.2)}
DEV_GATE = {10: (0.7, None)}
PROB_ONLY = ("A", 10)  # a scored development row with a probability and no ml_direction


def _load() -> ModuleType:
    path = Path(os.environ.get("EVAL_RUN_PATH", ROOT / "tools" / "eval_run.py"))
    spec = importlib.util.spec_from_file_location("eval_run", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


er = _load()


def _s(i: int) -> date:
    return add_trading_days(ANCHOR, i)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _db(path: Path) -> None:
    boundary = er.BOUNDARY
    rows = []
    for fold, created, gate in ((DEV, boundary - 1000.0, DEV_GATE), (M9, boundary + 1000.0, GATE)):
        for i, _a, _b in fold:
            pa, pb = gate.get(i, (None, None))
            rows += [
                ("A", _s(i), _s(i + 5), "BUY", "RESOLVED", created, pa),
                ("B", _s(i), _s(i + 5), "SELL", "RESOLVED", created, pb),
            ]
    rows += [
        ("C", _s(10), _s(15), "HOLD", "RESOLVED", boundary - 1000.0, None),
        ("D", _s(13), None, "BUY", "PENDING", boundary - 1000.0, None),
    ]
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE agent_eval (ticker TEXT, brief_date TEXT, resolution_date TEXT, recommendation TEXT, "
        "resolution_status TEXT, created_at REAL, ml_prob_up_raw REAL, ml_direction TEXT, actual_direction TEXT)"
    )
    conn.executemany(
        "INSERT INTO agent_eval VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'GARBAGE')",
        [
            (
                t,
                b.isoformat(),
                r.isoformat() if r else None,
                rec,
                st,
                c,
                q,
                None if q is None or (t, b) == (PROB_ONLY[0], _s(PROB_ONLY[1])) else "UP" if q > 0.5 else "DOWN",
            )
            for t, b, r, rec, st, c, q in rows
        ],
    )
    conn.commit()
    conn.close()


def _prices(path: Path) -> None:
    close = {(t, i): 100.0 for t in ("A", "B", "C", "SPY") for i in range(31)}
    for fold in (DEV, M9):
        for i, a_up, b_up in fold:
            close[("A", i + 5)] = 101.0 if a_up else 99.0
            close[("B", i + 5)] = 101.0 if b_up else 99.0
    close[("SPY", 25)] = 102.0
    lines = ["ticker,date,adj_close"] + [f"{t},{_s(i).isoformat()},{c!r}" for (t, i), c in sorted(close.items())]
    path.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    root, freeze, runs = tmp_path / "repo", tmp_path / "freeze", tmp_path / "runs"
    for d in (root, freeze):
        d.mkdir()
    for rel, data in SOURCES.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(data)
    _db(freeze / "eval-frozen-20261212.db")
    _prices(freeze / "prices-20261212.csv")
    (freeze / "manifest-20261212.json").write_bytes(b'{"fixture": true}\n')
    h = {p.name: _sha(p.read_bytes()) for p in freeze.iterdir()}
    versions = {n: md.version(n) for n in ("numpy", "pandas", "pandas-market-calendars")}
    text = (
        f"- Frozen copy: eval-frozen-20261212.db, a read-only backup, sha256 {h['eval-frozen-20261212.db']}. "
        f"Freeze manifest manifest-20261212.json, sha256 {h['manifest-20261212.json']}, written by a script. "
        f"Prices: prices-20261212.csv, sha256 {h['prices-20261212.csv']}, 8,112 rows.\n"
        f"- Scoring code: src/aer/evaluation/scoring.py sha256 {_sha(SOURCES['src/aer/evaluation/scoring.py'])}, "
        f"src/aer/evaluation/inference.py sha256 {_sha(SOURCES['src/aer/evaluation/inference.py'])} and "
        f"src/aer/utils/trading_calendar.py sha256 {_sha(SOURCES['src/aer/utils/trading_calendar.py'])}, run with "
        f"numpy {versions['numpy']}, pandas {versions['pandas']} and pandas-market-calendars "
        f"{versions['pandas-market-calendars']} as resolved in that release's uv.lock.\n"
    )
    contract = tmp_path / "contract.md"
    contract.write_bytes(text.encode("utf-8"))
    stamps = iter(range(1, 100))
    stored = dict(SOURCES)
    opens: list[Path] = []
    real_open = er.open_store

    def counting_open(db: Path) -> sqlite3.Connection:
        opens.append(db)
        return real_open(db)

    for name, value in (
        ("ROOT", root),
        ("CONTRACT", contract),
        ("FREEZE_DIR", freeze),
        ("RUNS_DIR", runs),
        ("CONTRACT_SHA256", _sha(contract.read_bytes())),
    ):
        monkeypatch.setattr(er, name, value)
    monkeypatch.setattr(er, "git_show", lambda rel: stored[rel])
    monkeypatch.setattr(er, "git_head", lambda: "c0ffee")
    monkeypatch.setattr(er, "module_file", lambda rel: str((root / rel).resolve()))
    monkeypatch.setattr(er, "utc_stamp", lambda: f"20261219-0000{next(stamps):02d}")
    monkeypatch.setattr(er, "open_store", counting_open)
    return SimpleNamespace(
        root=root, freeze=freeze, runs=runs, contract=contract, stored=stored, opens=opens, versions=versions
    )


def _run(rerun: str | None = None) -> int:
    args = ["run", "--confirm", er.CONFIRM] + (["--rerun-reason", rerun] if rerun else [])
    return er.main(args)


def _outputs(env: SimpleNamespace) -> list[Path]:
    if not env.runs.exists():
        return []
    return sorted(p for p in env.runs.glob("eval-[0-9]*") if p.is_dir() and p.suffix != ".tmp")


def _table(folder: Path, name: str) -> list[dict[str, str]]:
    with (folder / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _wilson(rate: float, n: float) -> tuple[float, float]:
    z = 1.96
    centre = (rate + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(rate * (1 - rate) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def test_verify_passes_on_the_clean_fixture(env: SimpleNamespace) -> None:
    log = env.runs / "v.log"
    env.runs.mkdir()
    assert er.verify(log) == []
    text = log.read_text(encoding="utf-8")
    assert "runner sha256 " + er.sha256_bytes(Path(er.__file__).read_bytes()) in text
    assert "FAIL" not in text and "numpy==" in text and "python " in text
    assert "PASS frozen copy columns" in text and text.count("PASS imported src/") == 3
    assert "PASS imported src/aer/utils/trading_calendar.py" in text


def _flip_contract(env: SimpleNamespace) -> str:
    env.contract.write_bytes(env.contract.read_bytes() + b" ")
    return "contract sha256"


def _flip_db(env: SimpleNamespace) -> str:
    path = env.freeze / "eval-frozen-20261212.db"
    path.write_bytes(path.read_bytes() + b"\x00")
    return "frozen copy sha256"


def _flip_prices(env: SimpleNamespace) -> str:
    path = env.freeze / "prices-20261212.csv"
    path.write_bytes(path.read_bytes() + b"\n")
    return "prices file sha256"


def _flip_work(env: SimpleNamespace) -> str:
    path = env.root / "src/aer/evaluation/scoring.py"
    path.write_bytes(path.read_bytes() + b"# edit\n")
    return "working file src/aer/evaluation/scoring.py"


def _flip_stored(env: SimpleNamespace) -> str:
    env.stored["src/aer/evaluation/inference.py"] = b"other\n"
    return "git stored src/aer/evaluation/inference.py"


def _flip_version(env: SimpleNamespace) -> str:
    real = er.installed_version
    er.installed_version = lambda n: "0.0.0" if n == "pandas" else real(n)
    return "library pandas"


def _flip_module(env: SimpleNamespace) -> str:
    er.module_file = lambda rel: "/site-packages/elsewhere.py"
    return "imported src/aer/evaluation/inference.py"


@pytest.mark.parametrize(
    "flip", [_flip_contract, _flip_db, _flip_prices, _flip_work, _flip_stored, _flip_version, _flip_module]
)
def test_verify_fails_on_a_changed_input(env: SimpleNamespace, flip, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(er, "installed_version", er.installed_version)
    monkeypatch.setattr(er, "module_file", er.module_file)
    name = flip(env)
    env.runs.mkdir()
    failures = er.verify(env.runs / "v.log")
    assert failures and name in failures
    assert not env.opens


def test_run_without_the_confirm_string_opens_nothing(env: SimpleNamespace) -> None:
    for args in (["run"], ["run", "--confirm", "M9 READ: no"]):
        assert er.main(args) == 2
    assert not env.opens and not env.runs.exists()


def test_a_wrong_contract_digest_stops_before_any_open(env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(er, "CONTRACT_SHA256", "0" * 64)
    monkeypatch.setattr(er, "build_frame", lambda *a: pytest.fail("build_frame called"))
    assert _run() == 1
    assert not env.opens and not _outputs(env)
    assert not (env.runs / "eval-access.log").exists() and not (env.runs / "eval-run.lock").exists()


def test_a_changed_db_byte_stops_run_before_any_open(env: SimpleNamespace) -> None:
    _flip_db(env)
    assert _run() == 1
    assert not env.opens and not (env.runs / "eval-access.log").exists()


def test_an_exception_after_the_open_keeps_the_access_log_line(env: SimpleNamespace, monkeypatch) -> None:
    def boom(*args: object) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(er, "build_frame", boom)
    assert _run() == 1
    lines = (env.runs / "eval-access.log").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 and lines[0].endswith("\tM9\topened")
    assert not _outputs(env) and not (env.runs / "eval-run.lock").exists()


def test_outputs_are_written_read_only_with_matching_sums(env: SimpleNamespace, capsys) -> None:
    assert _run() == 0
    (folder,) = _outputs(env)
    files = sorted(p for p in folder.iterdir())
    assert {"SHA256SUMS", "eval_contract_rows.csv", "eval_baselines.csv", "eval_edge_bounds.csv"} <= {
        p.name for p in files
    }
    assert "eval_design_effect.csv" in {p.name for p in files}
    for p in files:
        assert not os.access(p, os.W_OK)
    sums = dict(line.split("  ")[::-1] for line in (folder / "SHA256SUMS").read_text(encoding="utf-8").splitlines())
    assert set(sums) == {p.name for p in files} - {"SHA256SUMS"}
    assert all(_sha((folder / n).read_bytes()) == h for n, h in sums.items())
    assert _sha((folder / "SHA256SUMS").read_bytes()) in capsys.readouterr().out
    assert not [p for p in env.runs.glob("*.tmp")]


def test_a_second_run_needs_a_reason(env: SimpleNamespace) -> None:
    assert _run() == 0
    assert _run() == 2
    assert len(env.opens) == 1 and len(_outputs(env)) == 1
    assert _run("verify log reviewed") == 0
    assert len(env.opens) == 2 and len(_outputs(env)) == 2
    log = (env.runs / "eval-access.log").read_text(encoding="utf-8")
    assert len(log.splitlines()) == 2 and "reason=verify log reviewed" in log


def test_two_concurrent_starts_yield_one_attempt(env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    real, nested = er.verify, []

    def verify_then_race(path: Path) -> list[str]:
        nested.append(_run())
        return real(path)

    monkeypatch.setattr(er, "verify", verify_then_race)
    assert _run() == 0
    assert nested == [2] and len(env.opens) == 1 and len(_outputs(env)) == 1


def test_an_exception_between_the_folds_leaves_no_output_folder(env: SimpleNamespace, monkeypatch) -> None:
    real, calls = er.score_with_sensitivity, []

    def second_fails(frame):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("second fold")
        return real(frame)

    monkeypatch.setattr(er, "score_with_sensitivity", second_fails)
    assert _run() == 1
    assert not _outputs(env) and not list(env.runs.glob("*.tmp"))
    assert (env.runs / "eval-access.log").exists()


def test_a_failed_write_leaves_no_output_folder(env: SimpleNamespace, monkeypatch) -> None:
    monkeypatch.setattr(er, "write_sums", lambda *a: (_ for _ in ()).throw(OSError("disk")))
    assert _run() == 1
    assert not _outputs(env) and not list(env.runs.glob("*.tmp"))


def test_fixture_outputs_equal_hand_values(env: SimpleNamespace) -> None:
    assert _run() == 0
    (folder,) = _outputs(env)
    ok = pytest.approx
    contract = {r["row"] + ":" + r["metric"]: r for r in _table(folder, "eval_contract_rows.csv")}
    # M9: scores [.5, .5, -.5, -.5, .5, .5], mean 1/6, s2 = (4/3) / 5; 4 of 6 calls right
    m9 = contract["1:date-centred PT score mean"]
    half = 1.96 * math.sqrt(4 / 15 / 6)
    assert (float(m9["n"]), float(m9["estimate"])) == (6.0, ok(1 / 6))
    assert float(m9["interval_low"]) == ok(1 / 6 - half) and float(m9["interval_high"]) == ok(1 / 6 + half)
    assert "not testable, k=1" in m9["method"] and m9["label"] == "primary"
    lo, hi = _wilson(4 / 6, 6)
    h = contract["2:hit rate"]
    assert (
        float(h["estimate"]) == ok(4 / 6) and float(h["interval_low"]) == ok(lo) and float(h["interval_high"]) == ok(hi)
    )
    assert float(contract["1d:within-date mean"]["estimate"]) == ok(1 / 6)
    assert float(contract["1d:between-date mean"]["estimate"]) == ok(0.0, abs=1e-12)
    r7 = contract["7:market-relative hit rate"]
    assert (float(r7["n"]), float(r7["estimate"])) == (6.0, 0.5) and "point estimate, runner" in r7["method"]
    r8 = contract["8:paired gain vs momentum"]
    assert (float(r8["n"]), float(r8["estimate"])) == (6.0, 0.0) and "point estimate, runner" in r8["method"]
    r8b = contract["8:paired gain vs past up-rate"]
    assert float(r8b["n"]) == 0.0 and r8b["estimate"] == ""
    assert contract["4:scored"]["n"] == "6" and contract["4:pending"]["n"] == "0"
    base = {r["baseline"]: (float(r["n_rows"]), float(r["n_correct"])) for r in _table(folder, "eval_baselines.csv")}
    assert base == {
        "call": (6.0, 4.0),
        "always_up": (6.0, 3.0),
        "always_down": (6.0, 3.0),
        "momentum": (6.0, 4.0),
        "base_rate": (0.0, 0.0),
        "same_rate_random": (6.0, 3.0),
        "class_matched_random": (6.0, 3.0),
    }
    edges = {(r["design_effect"], r["comparison"]): r for r in _table(folder, "eval_edge_bounds.csv")}
    e2 = edges[("2", "row 2 against 0.50")]
    lo2, hi2 = _wilson(4 / 6, 3)
    assert float(e2["interval_low"]) == ok(lo2) and float(e2["largest_edge_excluded"]) == ok(hi2 - 0.5)
    assert float(e2["power_at_0_55"]) == ok(NormalDist().cdf(0.05 / math.sqrt(0.25 / 3) - 1.645))
    e1 = edges[("1", "row 1 against 0")]
    assert float(e1["largest_edge_excluded"]) == ok(1 / 6 + half) and e1["power_at_0_55"] == ""
    # development: scores [.5 x 6, -.5 x 2], mean .25, s2 = 1.5 / 7; 6 of 8 right; one block so no design effect
    dev = {r["row"] + ":" + r["metric"]: r for r in _table(folder, "private_dev_contract_rows.csv")}
    d1 = dev["1:date-centred PT score mean"]
    dhalf = 1.96 * math.sqrt(1.5 / 7 / 8)
    assert float(d1["estimate"]) == ok(0.25) and float(d1["interval_high"]) == ok(0.25 + dhalf)
    assert float(dev["2:hit rate"]["estimate"]) == ok(0.75)
    assert float(dev["7:market-relative hit rate"]["estimate"]) == ok(0.75)
    assert float(dev["8:paired gain vs momentum"]["estimate"]) == ok(0.25)
    de = _table(folder, "eval_design_effect.csv")
    assert de == [{"design_effect_estimate": "", "interval_low": "", "interval_high": "", "n_blocks": "1"}]
    assert (
        dev["1:design effect"]["method"] == "not estimable, one block, k=1" and dev["1:design effect"]["estimate"] == ""
    )
    assert (m9de := contract["1:design effect"])["estimate"] == "" and m9de["method"] == "not estimable, one block, k=1"
    assert "A caller who predicts up more often in a rising market can pass this test" in h["method"]
    assert (contract["4:small_blocks"]["n"], contract["4:blocks_after_merging"]["n"]) == ("0", "1")
    cm, sr = contract["8d:class-matched random hit rate"], contract["8d:same-rate random hit rate"]
    assert float(cm["estimate"]) == ok(0.5) and "p a + (1 - p)(1 - a)" in cm["method"]
    assert float(sr["estimate"]) == ok(0.5) and "a^2 + (1 - a)^2" in sr["method"]
    # gate: calls A BUY, B SELL; probs 20 (.8, .2), 21 (.3, .5), 22 (.8, .2); confirms 4 of 4 right, opposes 0 of 1, abstains 0 of 1
    g9 = {k: contract[f"9:hit rate when gate {k}, minus call alone"] for k in ("confirms", "opposes", "abstains")}
    assert [float(g9[k]["n"]) for k in g9] == [4.0, 1.0, 1.0]
    assert [float(g9[k]["estimate"]) for k in g9] == [ok(1 / 3), ok(-2 / 3), ok(-2 / 3)]
    assert (
        "interval empty, k=1, fewer than 6 blocks" in g9["confirms"]["method"] and g9["confirms"]["interval_low"] == ""
    )
    assert "runner code" in g9["confirms"]["method"] and g9["confirms"]["label"] == "descriptive"
    assert "gate up at or above 0.6, down at or below 0.4 on ml_prob_up_raw" in g9["confirms"]["method"]
    assert "call alone 0.6666666667 over all 6 rows with a gate output" in g9["confirms"]["method"]
    assert float(contract["10:Brier score"]["estimate"]) == ok(1 / 12)
    assert float(contract["10:Brier skill against the base rate"]["estimate"]) == ok(2 / 3)
    assert float(contract["10:ROC-AUC"]["estimate"]) == ok(1.0)
    ll = (4 * math.log(1 / 0.8) + math.log(1 / 0.7) + math.log(2)) / 6
    assert float(contract["10:log loss"]["estimate"]) == ok(ll)
    assert (
        float(contract["10:reliability bin 8"]["n"]) == 2.0
        and float(contract["10:reliability bin 8"]["estimate"]) == 1.0
    )
    assert (
        float(contract["11:AUGRC"]["estimate"]),
        float(contract["11:AUGRC under random abstention"]["estimate"]),
    ) == (
        ok(1 / 12),
        ok(7 / 36),
    )
    assert float(contract["11:AUGRC gain over random abstention"]["estimate"]) == ok(1 / 9)
    gv = [(r["gate_state"], r["n_rows"], r["n_correct"]) for r in _table(folder, "eval_gate_value.csv")]
    assert gv == [("call_alone", "6", "4"), ("confirms", "4", "4"), ("opposes", "1", "0"), ("abstains", "1", "0")]
    rc = [(r["coverage_bin"], r["n_rows"], r["n_correct"]) for r in _table(folder, "eval_risk_coverage.csv")]
    assert rc == [
        (f"{t / 10:.1f}", str(k), str(c))
        for t, k, c in zip(range(1, 11), (1, 2, 2, 3, 3, 4, 5, 5, 6, 6), (1, 2, 2, 3, 3, 4, 4, 4, 4, 4))
    ]
    assert _table(folder, "eval_gate_value.csv")[0].keys() == {"gate_state", "n_rows", "n_correct"}
    assert _table(folder, "eval_risk_coverage.csv")[0].keys() == {"coverage_bin", "n_rows", "n_correct"}
    assert dev["9:gate value"]["n"] == "0" and "no scored row has a gate output" in dev["9:gate value"]["method"]
    skipped = (folder / "SKIPPED.txt").read_text(encoding="utf-8")
    assert all(t in skipped for t in ("row 3", "calls before eligibility", "date-level plot", "runner code"))
    assert "ml_direction selects the row 9 to 11 population" in skipped and "never scores" in skipped


def test_gate_direction_files_count_every_scored_row_before_the_selection(env: SimpleNamespace) -> None:
    assert _run() == 0
    (folder,) = _outputs(env)

    def rows(name: str) -> list[tuple[str, str, str]]:
        return [(r["ml_direction"], r["band"], r["n_rows"]) for r in _table(folder, name)]

    # development: 8 scored rows, A at session 10 has probability 0.7 and no direction, the rest have neither
    assert rows("private_dev_gate_direction.csv") == [("none", "missing", "7"), ("none", "up", "1")]
    assert rows("private_m9_gate_direction.csv") == [("DOWN", "between", "1"), ("DOWN", "down", "3"), ("UP", "up", "2")]
    assert not list(folder.glob("eval_*direction*"))


def test_no_csv_has_a_forbidden_column(env: SimpleNamespace) -> None:
    assert _run() == 0
    (folder,) = _outputs(env)
    names = sorted(folder.glob("*.csv"))
    assert len(names) >= 8
    for path in names:
        header = path.read_text(encoding="utf-8").splitlines()[0].split(",")
        assert not {"ticker", "week", "date", "symbol"} & {t for h in header for t in h.split("_")}, path.name


def test_the_store_query_never_names_an_outcome_column() -> None:
    for column in ("actual_direction", "actual_5d_return", "synth_correct", "ml_correct"):
        assert column not in er.STORE_SQL


def test_the_runner_reads_the_store_only_after_the_access_log_line(env: SimpleNamespace, monkeypatch) -> None:
    seen, real = [], er.read_store
    monkeypatch.setattr(
        er, "read_store", lambda db: (seen.append((env.runs / "eval-access.log").exists()), real(db))[1]
    )
    assert _run() == 0
    assert seen == [True]


def test_the_store_query_reads_the_gate_columns_and_no_outcome_column() -> None:
    assert "ml_direction" in er.STORE_SQL and "ml_prob_up_raw" in er.STORE_SQL


def test_the_schema_check_names_a_missing_column_and_reads_no_row(env: SimpleNamespace) -> None:
    db = env.freeze / "eval-frozen-20261212.db"
    assert er._missing_columns(db) == "none missing"
    conn = sqlite3.connect(db)
    conn.execute("ALTER TABLE agent_eval DROP COLUMN ml_prob_up_raw")
    conn.commit()
    conn.close()
    assert er._missing_columns(db) == "ml_prob_up_raw"
    assert not env.opens


def test_the_real_modules_load_from_the_bound_paths() -> None:
    for rel in er.MODULE_OF:
        assert Path(er.module_file(rel)) == (ROOT / rel).resolve()


@pytest.mark.parametrize(
    ("blocks", "estimate", "expected"),
    [
        (0, 2.0, (None, "not estimable, no blocks, k=0")),
        (1, 2.0, (None, "not estimable, one block, k=1")),
        (2, 2.0, (2.0, "CR0 clustered by 20-session block, k=2; unreliable, fewer than 6 blocks")),
        (5, 2.0, (2.0, "CR0 clustered by 20-session block, k=5; unreliable, fewer than 6 blocks")),
        (6, 2.0, (2.0, "CR0 clustered by 20-session block, k=6")),
    ],
)
def test_design_cell_boundaries(blocks: int, estimate: float, expected: tuple[float | None, str]) -> None:
    assert er._design_cell(blocks, estimate) == expected


def test_the_two_random_baselines_differ_when_call_and_outcome_shares_differ() -> None:
    d = SimpleNamespace(pred_up_share=0.75, actual_up_share=0.25, hit_rate=0.5, n_actual_up=1)
    assert er._random_rates(d) == pytest.approx((0.375, 0.625))
    frame = pd.DataFrame(
        {
            "pred_up": [True, True, True, False],
            "actual_up": [True, False, False, False],
            "bench_momentum_up": pd.array([True, False, pd.NA, True], dtype="boolean"),
            "bench_baserate_up": pd.array([pd.NA] * 4, dtype="boolean"),
        }
    )
    fold = SimpleNamespace(results={20: SimpleNamespace(descriptive=d, n_rows=4)}, frame=frame)
    base = {name: correct for name, _n, correct in er._baselines(fold)}
    assert base["class_matched_random"] == pytest.approx(1.5) and base["same_rate_random"] == pytest.approx(2.5)


def test_random_rows_pair_each_rate_with_its_own_name(env: SimpleNamespace, monkeypatch) -> None:
    monkeypatch.setattr(er, "_random_rates", lambda d: (0.1, 0.9))
    assert _run() == 0
    (folder,) = _outputs(env)
    rows = {r["metric"]: r for r in _table(folder, "eval_contract_rows.csv")}
    assert float(rows["class-matched random hit rate"]["estimate"]) == pytest.approx(0.1)
    assert float(rows["same-rate random hit rate"]["estimate"]) == pytest.approx(0.9)
    base = {r["baseline"]: float(r["n_correct"]) for r in _table(folder, "eval_baselines.csv")}
    assert base["class_matched_random"] == pytest.approx(0.6) and base["same_rate_random"] == pytest.approx(5.4)


def test_gate_states_use_the_thresholds_inclusively() -> None:
    probs = [0.6, 0.4, 0.59, 0.4, 0.6, 0.41, 0.5, 0.5]
    up = [True, True, True, False, False, False, True, True]
    frame = pd.DataFrame(
        {
            "ticker": list("ABCDEFGH"),
            "brief_date": [ANCHOR] * 8,
            "pred_up": up,
            "actual_up": [True] * 8,
        }
    )
    store = pd.DataFrame(
        {
            "ticker": list("ABCDEFGH"),
            "brief_date": [ANCHOR.isoformat()] * 8,
            "ml_direction": ["UP"] * 6 + [None, "UP"],
            "ml_prob_up_raw": [*probs[:7], float("nan")],
        }
    )
    g, tally = er.gate_frame(frame, store)
    assert list(g["ticker"]) == list("ABCDEF")
    assert list(g["state"]) == ["confirms", "opposes", "abstains", "confirms", "opposes", "abstains"]
    assert tally == [
        ("UP", "between", 2),
        ("UP", "down", 2),
        ("UP", "missing", 1),
        ("UP", "up", 2),
        ("none", "between", 1),
    ]


def test_gate_thresholds_equal_the_model_constants() -> None:
    from aer.ml.constants import ML_CONFIRM_THRESHOLD, ML_OPPOSE_THRESHOLD

    assert er.GATE_UP == ML_CONFIRM_THRESHOLD and er.GATE_DOWN == ML_OPPOSE_THRESHOLD


def test_interval_needs_six_blocks_and_brackets_the_estimate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(er, "BOOT_DRAWS", 200)
    g = pd.DataFrame({"x": [0.0, 1.0] * 12})
    block = pd.Series([i // 4 for i in range(24)]).to_numpy()
    low, high, how = er._interval(g, block, lambda d: float(d["x"].mean()))
    assert (
        low is not None
        and high is not None
        and low <= 0.5 <= high
        and "percentile block bootstrap" in how
        and "k=6" in how
    )
    five = pd.Series([min(i // 4, 4) for i in range(24)]).to_numpy()
    assert er._interval(g, five, lambda d: 0.0) == (None, None, "interval empty, k=5, fewer than 6 blocks")


def test_gate_rows_carry_an_interval_from_six_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(er, "BOOT_DRAWS", 40)
    dates = [_s(20 * b + j) for b in range(6) for j in range(5)]
    n = len(dates)
    prob = [0.8 if i % 3 else 0.2 for i in range(n)]
    g = pd.DataFrame(
        {
            "brief_date": dates,
            "pred_up": [i % 2 == 0 for i in range(n)],
            "actual_up": [i % 3 != 0 for i in range(n)],
            "prob": prob,
        }
    )
    g["state"] = ["confirms"] * n
    g["correct"] = g["pred_up"] == g["actual_up"]
    rows = {r[1]: r for r in er._gate_contract_rows(g)}
    brier = rows["Brier score"]
    assert (
        brier[4] is not None and brier[5] is not None and "percentile block bootstrap" in brier[6] and "k=6" in brier[6]
    )


def test_provenance_pins_its_field_list(env: SimpleNamespace) -> None:
    assert _run() == 0
    (folder,) = _outputs(env)
    lines = (folder / "private_provenance.txt").read_text(encoding="utf-8").splitlines()
    keys = [line.split(" ")[0] for line in lines]
    assert keys == [
        "utc_stamp",
        "rerun_reason",
        "contract_sha256",
        "runner_sha256",
        "commit",
        "boundary",
        "config",
        "config_sha256",
        "model_id_and_prompt_hash",
        "python",
        "eval-frozen-20261212.db_sha256",
        "manifest-20261212.json_sha256",
        "prices-20261212.csv_sha256",
        "src/aer/evaluation/scoring.py_sha256",
        "src/aer/evaluation/inference.py_sha256",
        "src/aer/utils/trading_calendar.py_sha256",
        "numpy",
        "pandas",
        "pandas-market-calendars",
    ]
    by_key = {line.split(" ")[0]: line.split(" ", 1)[1] for line in lines}
    assert by_key["commit"] == "c0ffee" and by_key["model_id_and_prompt_hash"] == "not recorded in the store"
    assert by_key["config_sha256"] == _sha(by_key["config"].encode("utf-8"))


def test_the_lock_refusal_names_the_manual_removal(env: SimpleNamespace, capsys) -> None:
    env.runs.mkdir()
    (env.runs / "eval-run.lock").write_bytes(b"")
    assert _run() == 2
    assert "delete it by hand" in capsys.readouterr().out and not env.opens
