from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import sqlite3
import sys
from datetime import date
from pathlib import Path
from types import ModuleType

import pandas as pd
import pytest

from aer.evaluation.eval_models import EVAL_SCHEMA
from aer.utils.trading_calendar import add_trading_days

ROOT = Path(__file__).resolve().parent.parent
BOUNDARY = "1793990160.521773"
ANCHOR = date(2025, 1, 2)


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("freeze_manifest", ROOT / "tools" / "freeze_manifest.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


fm = sys.modules.get("freeze_manifest") or _load()


def _s(i: int) -> date:
    return add_trading_days(ANCHOR, i)


def _db(path: Path) -> Path:
    b = float(BOUNDARY)
    dev, saturday = b - 1000.0, date(2025, 1, 4)
    rows: list[tuple[str, date, date | None, str, str, str | None, float]] = [
        ("A", _s(i), _s(i + 5), "BUY", "RESOLVED", "UP", dev) for i in range(44)
    ]
    rows += [
        ("A", _s(0), _s(5), "HOLD", "RESOLVED", "UP", dev),
        ("B", saturday, add_trading_days(saturday, 5), "BUY", "RESOLVED", "DOWN", dev),
        ("B", _s(3), _s(7), "HOLD", "RESOLVED", "UP", dev),
        ("C", _s(5), _s(10), "AVOID", "PENDING", None, dev),
        ("A", _s(50), _s(55), "BUY", "RESOLVED", "UP", b),
        ("B", _s(51), _s(56), "BUY", "RESOLVED", "DOWN", b + 1.0),
    ]
    conn = sqlite3.connect(path)
    conn.executescript(EVAL_SCHEMA)
    conn.executemany(
        "INSERT INTO agent_eval (ticker, brief_date, resolution_date, recommendation, resolution_status, "
        "actual_direction, conviction, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, 0.5, ?, ?)",
        [(t, d.isoformat(), r.isoformat() if r else None, rec, st, a, c, c) for t, d, r, rec, st, a, c in rows],
    )
    conn.commit()
    conn.close()
    return path


def _fake_fetch(calls: list[tuple[list[str], date, date]]) -> object:
    def fetch(tickers: list[str], start: date, end: date) -> pd.DataFrame:
        calls.append((tickers, start, end))
        days, d = [], start
        while d <= end:
            days.append(d)
            d = add_trading_days(d, 1)
        records = [(t, d, 100.0 + i) for t in tickers for i, d in enumerate(days) if (t, d) != ("A", ANCHOR)]
        return pd.DataFrame(records, columns=["ticker", "date", "adj_close"])

    return fetch


def _run(tmp_path: Path, expect: str | None = None) -> tuple[int, list[tuple[list[str], date, date]]]:
    db = _db(tmp_path / "frozen.db")
    calls: list[tuple[list[str], date, date]] = []
    argv = ["--db", str(db), "--expect-sha256", expect or hashlib.sha256(db.read_bytes()).hexdigest()]
    argv += ["--out-dir", str(tmp_path / "out"), "--boundary", BOUNDARY, "--anchor", ANCHOR.isoformat()]
    return fm.main(argv, fetch=_fake_fetch(calls)), calls


def _manifest(tmp_path: Path) -> dict[str, object]:
    return json.loads((tmp_path / "out" / "manifest-20261212.json").read_text(encoding="utf-8"))  # type: ignore[no-any-return]


def test_sha256_mismatch_stops_before_anything_is_read_or_written(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, calls = _run(tmp_path, expect="0" * 64)
    assert code == 1 and calls == []
    assert capsys.readouterr().out.startswith("STOP: sha256 differs")
    assert not (tmp_path / "out").exists()


def test_fold_counts_on_the_fixture(tmp_path: Path) -> None:
    assert _run(tmp_path)[0] == 0
    folds = _manifest(tmp_path)["folds"]
    assert isinstance(folds, dict)
    dev, m9 = folds["development"], folds["M9"]
    assert dev == {
        "rows": 48,
        "distinct_tickers": 3,
        "distinct_brief_dates": 45,
        "first_brief_date": "2025-01-02",
        "last_brief_date": _s(43).isoformat(),
        "brief_date_not_session": 1,
        "resolution_date_null": 0,
        "resolution_not_5_sessions": 1,
        "duplicate_ticker_sessions": {"groups": 1, "rows": 2},
        "recommendation": {"AVOID": 1, "BUY": 45, "HOLD": 2},
        "direction_class": {"abstention": 2, "down": 1, "up": 45},
        "resolution_status": {"PENDING": 1, "RESOLVED": 47},
        "actual_direction_not_null": 47,
        "called_resolved_rows": 45,
        "called_resolved_rows_outside_blocks": 1,
        "blocks": {
            "20": {"before_merge": 3, "after_merge": 2},
            "10": {"before_merge": 5, "after_merge": 5},
            "5": {"before_merge": 9, "after_merge": 9},
        },
    }
    # The row created exactly at the boundary belongs to M9.
    assert (m9["rows"], m9["distinct_tickers"], m9["duplicate_ticker_sessions"]) == (2, 2, {"groups": 0, "rows": 0})
    assert m9["blocks"] == {length: {"before_merge": 1, "after_merge": 1} for length in ("20", "10", "5")}


def test_prices_cover_the_window_and_missing_pairs_are_counted(tmp_path: Path) -> None:
    code, calls = _run(tmp_path)
    assert code == 0
    assert calls == [(["A", "B", "C", "SPY"], add_trading_days(ANCHOR, -10), _s(56))]
    prices = (tmp_path / "out" / "prices-20261212.csv").read_text(encoding="utf-8").splitlines()
    assert prices[0] == "ticker,date,adj_close" and prices[1:] == sorted(prices[1:])
    manifest = _manifest(tmp_path)
    assert manifest["prices_rows"] == len(prices) - 1
    assert manifest["pairs_without_close"] == 1
    prices_sha = hashlib.sha256((tmp_path / "out" / "prices-20261212.csv").read_bytes()).hexdigest()
    assert manifest["prices_sha256"] == prices_sha


def test_manifest_keys_and_last_line(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert _run(tmp_path)[0] == 0
    manifest = _manifest(tmp_path)
    assert set(manifest) == {
        "anchor",
        "boundary",
        "db_sha256",
        "folds",
        "pairs_without_close",
        "prices_range",
        "prices_rows",
        "prices_sha256",
        "prices_tickers",
        "script_md5",
        "utc_time",
    }
    assert (manifest["boundary"], manifest["anchor"]) == (BOUNDARY, "2025-01-02")
    script = (ROOT / "tools" / "freeze_manifest.py").read_bytes()
    assert manifest["script_md5"] == hashlib.md5(script, usedforsecurity=False).hexdigest()
    digest = hashlib.sha256((tmp_path / "out" / "manifest-20261212.json").read_bytes()).hexdigest()
    assert capsys.readouterr().out.splitlines()[-1] == f"FREEZE MANIFEST DONE {digest}"


def test_outcome_columns_appear_in_sql_only_as_not_null_flags() -> None:
    assert fm.SQL
    for sql in fm.SQL:
        for column in fm.OUTCOME_COLUMNS:
            assert re.findall(rf"\b{column}\b(?! IS NOT NULL\b)", sql) == []
        fm.check_outcome_guard(sql)
    with pytest.raises(ValueError, match="read by value"):
        fm.check_outcome_guard("SELECT actual_5d_return FROM agent_eval")
