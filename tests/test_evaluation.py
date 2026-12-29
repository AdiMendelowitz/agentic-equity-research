"""Evaluation scaffolding tests."""

import hashlib
import logging
import re
import sqlite3
import time
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

import pytest

_OLD_SCHEMA = """
CREATE TABLE agent_eval (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker              TEXT    NOT NULL,
    brief_date          TEXT    NOT NULL,
    recommendation      TEXT    NOT NULL,
    conviction          REAL    NOT NULL,
    ml_prediction_skipped INTEGER NOT NULL DEFAULT 0,
    resolution_date     TEXT,
    resolution_attempts INTEGER NOT NULL DEFAULT 0,
    resolution_status   TEXT    NOT NULL DEFAULT 'PENDING',
    created_at          REAL    NOT NULL,
    updated_at          REAL    NOT NULL
);
CREATE INDEX idx_eval_ticker_date ON agent_eval(ticker, brief_date);
"""


def _old_store(path: Path, rows: list[tuple[str, str]]) -> None:
    """A WAL store with the pre-run_id schema, so that opening it again leaves the file bytes alone."""
    conn = sqlite3.connect(str(path))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(_OLD_SCHEMA)
    conn.executemany(
        "INSERT INTO agent_eval (ticker, brief_date, recommendation, conviction, created_at, updated_at) "
        "VALUES (?,?,'BUY',0.7,1.0,1.0)",
        rows,
    )
    conn.commit()
    conn.close()


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest()


def _columns(path: Path) -> list[str]:
    conn = sqlite3.connect(str(path))
    try:
        return [r[1] for r in conn.execute("PRAGMA table_info(agent_eval)")]
    finally:
        conn.close()


def _has_unique_index(path: Path) -> bool:
    conn = sqlite3.connect(str(path))
    try:
        return any(r[2] == 1 for r in conn.execute("PRAGMA index_list(agent_eval)"))
    finally:
        conn.close()


def _index_names(path: Path) -> set[str]:
    conn = sqlite3.connect(str(path))
    try:
        return {r[1] for r in conn.execute("PRAGMA index_list(agent_eval)")}
    finally:
        conn.close()


class _ConnProxy:
    """Delegates to a real connection, but lets execute() intercept the run_id ALTER TABLE statement."""

    def __init__(self, conn: sqlite3.Connection, on_alter) -> None:
        self._conn = conn
        self._on_alter = on_alter

    def execute(self, sql, *args):
        if sql == "ALTER TABLE agent_eval ADD COLUMN run_id TEXT":
            return self._on_alter(self._conn, sql)
        return self._conn.execute(sql, *args)

    def commit(self) -> None:
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()


def _proxy_connect(monkeypatch, ws, on_alter) -> None:
    real_connect = ws._connect
    monkeypatch.setattr(ws, "_connect", lambda: _ConnProxy(real_connect(), on_alter))


def test_synth_correct_hold_is_none():
    from aer.evaluation.eval_models import compute_synth_correct

    assert compute_synth_correct("HOLD", "UP") is None
    assert compute_synth_correct("HOLD", "DOWN") is None


def test_synth_correct_buy_correct():
    from aer.evaluation.eval_models import compute_synth_correct

    assert compute_synth_correct("BUY", "UP") is True
    assert compute_synth_correct("BUY", "DOWN") is False


def test_synth_correct_avoid_is_bearish():
    from aer.evaluation.eval_models import compute_synth_correct

    assert compute_synth_correct("AVOID", "DOWN") is True
    assert compute_synth_correct("AVOID", "UP") is False


def test_synth_correct_sell_is_bearish():
    from aer.evaluation.eval_models import compute_synth_correct

    assert compute_synth_correct("SELL", "DOWN") is True
    assert compute_synth_correct("SELL", "UP") is False


def test_sources_valid_rejects_bare_strings():
    from aer.evaluation.process_checker import check_structural_quality
    from aer.models import AgentOutput, InvestmentBrief

    fundamental = AgentOutput(
        agent_name="fundamental",
        content="analysis",
        sources=["not-a-url", "also-not"],
        confidence=0.7,
    )
    brief = InvestmentBrief(
        ticker="AAPL",
        company_name="Apple",
        fundamental=fundamental,
    )
    quality = check_structural_quality(brief)
    assert quality["sources_appear_valid"] is False


def test_structural_quality_all_agents_none():
    from aer.evaluation.process_checker import check_structural_quality
    from aer.models import InvestmentBrief

    brief = InvestmentBrief(ticker="AAPL", company_name="Apple")
    quality = check_structural_quality(brief)
    assert isinstance(quality, dict)
    assert "ml_prediction_present" in quality
    assert "backtest_present" in quality
    assert quality["ml_prediction_present"] is False
    assert quality["backtest_present"] is False
    assert quality["agents_complete"] is False, "a brief with no agent output is not complete"
    assert "all_agents_agree_direction" not in quality


def test_record_brief_writes_pending_row(tmp_path, monkeypatch):
    import aer.evaluation.weekly_scorer as ws
    from aer.models import InvestmentBrief

    monkeypatch.setattr(ws, "_EVAL_DB_PATH", tmp_path / "eval.db")
    brief = InvestmentBrief(ticker="AAPL", company_name="Apple", recommendation="BUY", conviction=0.75)
    quality: dict = {}
    ws.record_brief_generated(brief, quality)
    conn = sqlite3.connect(str(tmp_path / "eval.db"))
    rows = conn.execute("SELECT resolution_status FROM agent_eval").fetchall()
    conn.close()
    assert len(rows) == 1
    assert rows[0][0] == "PENDING"


def test_same_brief_twice_on_one_day_keeps_the_first_row(tmp_path, monkeypatch):
    import aer.evaluation.weekly_scorer as ws
    from aer.models import InvestmentBrief

    monkeypatch.setattr(ws, "_EVAL_DB_PATH", tmp_path / "eval.db")
    ws.record_brief_generated(
        InvestmentBrief(ticker="AAPL", company_name="A", recommendation="BUY", conviction=0.9), {}
    )
    ws.record_brief_generated(
        InvestmentBrief(ticker="AAPL", company_name="A", recommendation="SELL", conviction=0.2), {}
    )
    conn = sqlite3.connect(str(tmp_path / "eval.db"))
    rows = conn.execute("SELECT recommendation, conviction FROM agent_eval").fetchall()
    conn.close()
    assert rows == [("BUY", 0.9)]


def test_skipped_rerun_is_logged_with_a_running_count(tmp_path, monkeypatch, caplog):
    import aer.evaluation.weekly_scorer as ws
    from aer.models import InvestmentBrief

    monkeypatch.setattr(ws, "_EVAL_DB_PATH", tmp_path / "eval.db")
    monkeypatch.setattr(ws, "_skipped_reruns", 0)
    brief = InvestmentBrief(ticker="AAPL", company_name="A", recommendation="BUY", conviction=0.9)
    ws.record_brief_generated(brief, {})
    with caplog.at_level(logging.WARNING, logger=ws.logger.name):
        ws.record_brief_generated(brief, {})
        ws.record_brief_generated(brief, {})
    skips = [r.getMessage() for r in caplog.records if "skipped" in r.getMessage()]
    assert len(skips) == 2
    assert "AAPL" in skips[0] and "1 skipped" in skips[0]
    assert "2 skipped" in skips[1]


def test_other_constraint_failure_still_raises(tmp_path, monkeypatch):
    import aer.evaluation.weekly_scorer as ws
    from aer.models import InvestmentBrief

    monkeypatch.setattr(ws, "_EVAL_DB_PATH", tmp_path / "eval.db")
    brief = InvestmentBrief.model_construct(ticker="AAPL", company_name="A", recommendation="BUY", conviction=None)
    with pytest.raises(sqlite3.IntegrityError):
        ws.record_brief_generated(brief, {})


def test_init_db_refuses_a_store_with_duplicates_and_leaves_it_unchanged(tmp_path, monkeypatch):
    import aer.evaluation.weekly_scorer as ws

    db = tmp_path / "eval.db"
    _old_store(db, [("AAPL", "2026-01-01"), ("AAPL", "2026-01-01"), ("GOOG", "2026-01-01")])
    monkeypatch.setattr(ws, "_EVAL_DB_PATH", db)
    before = _md5(db)
    with pytest.raises(ws.DuplicateTickerDayError, match="remove_duplicate_ticker_days"):
        ws._init_db()
    assert _md5(db) == before
    assert "run_id" not in _columns(db)
    assert not _has_unique_index(db)


def test_remove_duplicates_keeps_the_lowest_id_and_unblocks_init_db(tmp_path, monkeypatch):
    import aer.evaluation.weekly_scorer as ws

    db = tmp_path / "eval.db"
    _old_store(db, [("AAPL", "2026-01-01"), ("AAPL", "2026-01-01"), ("GOOG", "2026-01-01"), ("AAPL", "2026-01-01")])
    monkeypatch.setattr(ws, "_EVAL_DB_PATH", db)
    assert ws.remove_duplicate_ticker_days() == 2
    conn = sqlite3.connect(str(db))
    ids = [r[0] for r in conn.execute("SELECT id FROM agent_eval ORDER BY id")]
    conn.close()
    assert ids == [1, 3]
    ws._init_db()
    assert _has_unique_index(db)


def test_remove_duplicates_on_missing_store_or_table_returns_zero(tmp_path, monkeypatch):
    import aer.evaluation.weekly_scorer as ws

    missing = tmp_path / "sub" / "eval.db"
    monkeypatch.setattr(ws, "_EVAL_DB_PATH", missing)
    assert ws.remove_duplicate_ticker_days() == 0
    assert not missing.exists() and not missing.parent.exists()

    other = tmp_path / "other.db"
    conn = sqlite3.connect(str(other))
    conn.execute("CREATE TABLE unrelated (x INTEGER)")
    conn.commit()
    conn.close()
    monkeypatch.setattr(ws, "_EVAL_DB_PATH", other)
    assert ws.remove_duplicate_ticker_days() == 0


def test_old_schema_store_migrates_and_keeps_its_rows(tmp_path, monkeypatch):
    import aer.evaluation.weekly_scorer as ws

    db = tmp_path / "eval.db"
    _old_store(db, [("AAPL", "2026-01-01"), ("AAPL", "2026-01-02")])
    assert "run_id" not in _columns(db)
    monkeypatch.setattr(ws, "_EVAL_DB_PATH", db)
    ws._init_db()
    ws._init_db()
    assert "run_id" in _columns(db)
    assert {"idx_eval_ticker_date", "uq_eval_ticker_brief_date"} <= _index_names(db)
    conn = sqlite3.connect(str(db))
    assert conn.execute("SELECT COUNT(*) FROM agent_eval").fetchone()[0] == 2
    conn.close()


def test_concurrent_migration_duplicate_column_is_tolerated(tmp_path, monkeypatch):
    import aer.evaluation.weekly_scorer as ws

    db = tmp_path / "eval.db"
    _old_store(db, [("AAPL", "2026-01-01")])
    monkeypatch.setattr(ws, "_EVAL_DB_PATH", db)

    def alter_twice(conn, sql):
        conn.execute(sql)
        return conn.execute(sql)

    _proxy_connect(monkeypatch, ws, alter_twice)
    ws._init_db()
    assert "run_id" in _columns(db)
    assert {"idx_eval_ticker_date", "uq_eval_ticker_brief_date"} <= _index_names(db)


def test_migration_failure_other_than_duplicate_column_propagates(tmp_path, monkeypatch):
    import aer.evaluation.weekly_scorer as ws

    db = tmp_path / "eval.db"
    _old_store(db, [("AAPL", "2026-01-01")])
    monkeypatch.setattr(ws, "_EVAL_DB_PATH", db)

    def locked(conn, sql):
        raise sqlite3.OperationalError("database is locked")

    _proxy_connect(monkeypatch, ws, locked)
    with pytest.raises(sqlite3.OperationalError, match="database is locked"):
        ws._init_db()
    assert "run_id" not in _columns(db)


def test_half_migrated_store_with_duplicates_is_refused_without_an_index(tmp_path, monkeypatch):
    import aer.evaluation.weekly_scorer as ws

    db = tmp_path / "eval.db"
    _old_store(db, [("AAPL", "2026-01-01"), ("AAPL", "2026-01-01")])
    conn = sqlite3.connect(str(db))
    conn.execute("ALTER TABLE agent_eval ADD COLUMN run_id TEXT")
    conn.commit()
    conn.close()
    monkeypatch.setattr(ws, "_EVAL_DB_PATH", db)
    with pytest.raises(ws.DuplicateTickerDayError, match="1 ticker-day with more than one row"):
        ws._init_db()
    assert "uq_eval_ticker_brief_date" not in _index_names(db)


def test_inserts_in_one_process_share_a_non_empty_run_id(tmp_path, monkeypatch):
    import aer.evaluation.weekly_scorer as ws
    from aer.models import InvestmentBrief

    monkeypatch.setattr(ws, "_EVAL_DB_PATH", tmp_path / "eval.db")
    for ticker in ("AAPL", "GOOG"):
        ws.record_brief_generated(
            InvestmentBrief(ticker=ticker, company_name=ticker, recommendation="BUY", conviction=0.5), {}
        )
    conn = sqlite3.connect(str(tmp_path / "eval.db"))
    ids = {r[0] for r in conn.execute("SELECT run_id FROM agent_eval")}
    conn.close()
    assert ids == {ws._RUN_ID}
    assert re.fullmatch(r"[0-9a-f]{32}", ws._RUN_ID)


def test_resolve_increments_attempts_on_failure(tmp_path, monkeypatch):

    import aer.evaluation.weekly_scorer as ws
    from aer.models import InvestmentBrief

    monkeypatch.setattr(ws, "_EVAL_DB_PATH", tmp_path / "eval.db")
    brief = InvestmentBrief(ticker="FAIL", company_name="FailCo", recommendation="BUY", conviction=0.5)
    ws.record_brief_generated(brief, {})
    # Backdate resolution_date so the row is eligible for resolution
    conn = sqlite3.connect(str(tmp_path / "eval.db"))
    conn.execute("UPDATE agent_eval SET resolution_date=?", ("2026-10-01",))
    conn.commit()
    conn.close()
    with patch("aer.evaluation.weekly_scorer.yf.download", side_effect=ConnectionError("network error")):
        ws.resolve_pending_outcomes()
    conn = sqlite3.connect(str(tmp_path / "eval.db"))
    row = conn.execute("SELECT resolution_attempts, resolution_status FROM agent_eval").fetchone()
    conn.close()
    assert row[0] == 1
    assert row[1] == "PENDING"


def test_resolve_marks_unresolvable_at_max_attempts(tmp_path, monkeypatch):
    import aer.evaluation.weekly_scorer as ws
    from aer.ml.constants import MAX_RESOLUTION_ATTEMPTS
    from aer.models import InvestmentBrief

    monkeypatch.setattr(ws, "_EVAL_DB_PATH", tmp_path / "eval.db")
    brief = InvestmentBrief(ticker="FAIL", company_name="FailCo", recommendation="SELL", conviction=0.6)
    ws.record_brief_generated(brief, {})
    past_date = "2020-01-01"
    conn = sqlite3.connect(str(tmp_path / "eval.db"))
    # Set attempts to MAX-1 so the row is eligible (WHERE clause: resolution_attempts < MAX)
    # On the next failure attempt it will reach MAX and be marked UNRESOLVABLE
    conn.execute(
        "UPDATE agent_eval SET resolution_attempts=?, resolution_date=?",
        (MAX_RESOLUTION_ATTEMPTS - 1, past_date),
    )
    conn.commit()
    conn.close()
    with patch("aer.evaluation.weekly_scorer.yf.download", side_effect=ConnectionError("fail")):
        ws.resolve_pending_outcomes()
    conn = sqlite3.connect(str(tmp_path / "eval.db"))
    row = conn.execute("SELECT resolution_status FROM agent_eval").fetchone()
    conn.close()
    assert row[0] == "UNRESOLVABLE"


def test_rolling_metrics_none_below_threshold(tmp_path, monkeypatch):
    import aer.evaluation.weekly_scorer as ws

    monkeypatch.setattr(ws, "_EVAL_DB_PATH", tmp_path / "eval.db")
    ws._init_db()
    result = ws.compute_rolling_metrics()
    assert result is None


def test_rolling_metrics_per_ticker_not_pooled(tmp_path, monkeypatch):
    import aer.evaluation.weekly_scorer as ws

    monkeypatch.setattr(ws, "_EVAL_DB_PATH", tmp_path / "eval.db")
    ws._init_db()
    now = time.time()
    conn = sqlite3.connect(str(tmp_path / "eval.db"))
    for i in range(220):
        ticker = "AAPL" if i < 110 else "GOOG"
        conn.execute(
            "INSERT INTO agent_eval (ticker, brief_date, recommendation, conviction, resolution_status, "
            "synth_correct, ml_correct, resolution_attempts, created_at, updated_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?)",
            (ticker, (date(2026, 1, 1) + timedelta(days=i)).isoformat(), "BUY", 0.7, "RESOLVED", 1, 1, 0, now, now),
        )
    conn.commit()
    conn.close()
    result = ws.compute_rolling_metrics()
    assert result is not None
    assert "AAPL" in result and "GOOG" in result
    assert result["AAPL"]["unresolvable_fraction"] == 0.0


def test_rolling_metrics_count_unresolvable_rows(tmp_path, monkeypatch):
    import aer.evaluation.weekly_scorer as ws

    monkeypatch.setattr(ws, "_EVAL_DB_PATH", tmp_path / "eval.db")
    ws._init_db()
    now = time.time()
    conn = sqlite3.connect(str(tmp_path / "eval.db"))
    for i in range(120):
        status = "RESOLVED" if i < 100 else "UNRESOLVABLE"
        correct = 1 if status == "RESOLVED" else None
        conn.execute(
            "INSERT INTO agent_eval (ticker, brief_date, recommendation, conviction, resolution_status, "
            "synth_correct, ml_correct, resolution_attempts, created_at, updated_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?)",
            (
                "AAPL",
                (date(2026, 1, 1) + timedelta(days=i)).isoformat(),
                "BUY",
                0.7,
                status,
                correct,
                correct,
                0,
                now,
                now,
            ),
        )
    conn.commit()
    conn.close()
    result = ws.compute_rolling_metrics()
    assert result is not None
    assert result["AAPL"]["n"] == 100
    assert result["AAPL"]["unresolvable_fraction"] == 20 / 120


def test_review_flags_suppressed_before_baseline(tmp_path, monkeypatch):
    import aer.evaluation.weekly_scorer as ws

    monkeypatch.setattr(ws, "_EVAL_DB_PATH", tmp_path / "eval.db")
    ws._init_db()
    flags = ws.should_trigger_review()
    assert all(v is None for v in flags.values())


def test_combined_flag_is_reported_below_the_baseline(tmp_path, monkeypatch):
    import aer.evaluation.weekly_scorer as ws
    from aer.ml.constants import MIN_OOS_FOR_MEANINGFUL_ACCURACY

    monkeypatch.setattr(ws, "_EVAL_DB_PATH", tmp_path / "eval.db")
    ws._init_db()
    min_n = MIN_OOS_FOR_MEANINGFUL_ACCURACY
    now = time.time()
    conn = sqlite3.connect(str(tmp_path / "eval.db"))
    for i in range(min_n):
        conn.execute(
            "INSERT INTO agent_eval (ticker, brief_date, recommendation, conviction, resolution_status, "
            "synth_correct, ml_correct, resolution_attempts, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
            ("AAPL", (date(2024, 1, 1) + timedelta(days=i)).isoformat(), "BUY", 0.7, "RESOLVED", 0, 0, 0, now, now),
        )
    conn.commit()
    conn.close()
    flags = ws.should_trigger_review()
    assert flags["ml_below_floor_and_insufficient_data"] is True


def _seed_resolved(tmp_path, ticker: str, n: int, correct_every: int = 1) -> None:
    """Insert n resolved rows in which every correct_every-th ML and agent call is correct."""
    now = time.time()
    conn = sqlite3.connect(str(tmp_path / "eval.db"))
    for i in range(n):
        correct = int(i % correct_every == 0)
        conn.execute(
            "INSERT INTO agent_eval (ticker, brief_date, recommendation, conviction, resolution_status, "
            "synth_correct, ml_correct, resolution_attempts, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (
                ticker,
                (date(2024, 1, 1) + timedelta(days=i)).isoformat(),
                "BUY",
                0.7,
                "RESOLVED",
                correct,
                correct,
                0,
                now,
                now,
            ),
        )
    conn.commit()
    conn.close()


@pytest.mark.parametrize(("correct_every", "expected"), [(5, True), (2, False)])
def test_accuracy_floor_flag_is_a_level_and_is_not_named_as_drift(tmp_path, monkeypatch, correct_every, expected):
    from aer.ml.constants import MIN_OOS_FOR_MEANINGFUL_ACCURACY

    ws = _scorer(tmp_path, monkeypatch)
    ws._init_db()
    _seed_resolved(tmp_path, "AAPL", MIN_OOS_FOR_MEANINGFUL_ACCURACY, correct_every)
    flags = ws.should_trigger_review()
    assert flags["ml_accuracy_below_floor"] is expected
    assert not [key for key in flags if "drift" in key]


def test_accurate_models_with_one_ticker_short_of_rows_do_not_set_the_combined_flag(tmp_path, monkeypatch):
    from aer.ml.constants import MIN_OOS_FOR_DECISIONS

    ws = _scorer(tmp_path, monkeypatch)
    ws._init_db()
    _seed_resolved(tmp_path, "AAPL", MIN_OOS_FOR_DECISIONS)
    _seed_resolved(tmp_path, "GOOG", MIN_OOS_FOR_DECISIONS - 1)
    flags = ws.should_trigger_review()
    assert flags["insufficient_data"] is True
    assert flags["ml_below_floor_and_insufficient_data"] is False


@pytest.mark.parametrize("short_by", [1, 0])
def test_flags_are_not_evaluable_while_any_ticker_is_below_the_minimum(tmp_path, monkeypatch, short_by):
    from aer.ml.constants import MIN_OOS_FOR_MEANINGFUL_ACCURACY

    ws = _scorer(tmp_path, monkeypatch)
    ws._init_db()
    _seed_resolved(tmp_path, "AAPL", MIN_OOS_FOR_MEANINGFUL_ACCURACY + 1)
    _seed_resolved(tmp_path, "GOOG", MIN_OOS_FOR_MEANINGFUL_ACCURACY - short_by)
    flags = ws.should_trigger_review()
    assert len(flags) == 3
    if short_by:
        assert all(value is None for value in flags.values())
    else:
        assert all(isinstance(value, bool) for value in flags.values())


def test_trading_calendar_bday_consistency():
    from aer.utils.trading_calendar import add_trading_days

    start = date(2026, 5, 11)
    target = add_trading_days(start, 5)
    back = add_trading_days(target, -5)
    assert back == start


# ---------------------------------------------------------------------------
# Scorer guards: session keying, exact completed bars, finite closes, narrow exceptions
# ---------------------------------------------------------------------------


def _et(year: int, month: int, day: int, hour: int = 12):
    from datetime import datetime
    from zoneinfo import ZoneInfo

    return datetime(year, month, day, hour, tzinfo=ZoneInfo("America/New_York"))


@pytest.fixture(autouse=True)
def _friday_session_clock(monkeypatch):
    """Pin the scorer clock to a session day (Fri 2 Oct 2026, noon ET) so no test depends on the weekday it runs."""
    import aer.evaluation.weekly_scorer as ws

    monkeypatch.setattr(ws, "_now_et", lambda: _et(2026, 10, 2))


def _scorer(tmp_path, monkeypatch):
    import aer.evaluation.weekly_scorer as ws

    monkeypatch.setattr(ws, "_EVAL_DB_PATH", tmp_path / "eval.db")
    return ws


def _record(ws, recommendation: str = "BUY", ml_direction: str | None = None, ticker: str = "AAPL") -> None:
    from aer.models import InvestmentBrief, MLPrediction

    ml = MLPrediction(ticker=ticker, direction=ml_direction) if ml_direction else None
    ws.record_brief_generated(
        InvestmentBrief(
            ticker=ticker, company_name=ticker, recommendation=recommendation, conviction=0.6, ml_prediction=ml
        ),
        {},
    )


def _rows(tmp_path, columns: str = "brief_date, resolution_date, resolution_status, resolution_attempts"):
    conn = sqlite3.connect(str(tmp_path / "eval.db"))
    try:
        sql = f"SELECT {columns} FROM agent_eval ORDER BY id"  # noqa: S608 - column lists are literals in this file
        return conn.execute(sql).fetchall()
    finally:
        conn.close()


def test_old_schema_gains_the_contract_columns_once(tmp_path, monkeypatch):
    from aer.evaluation.eval_models import EVAL_SCHEMA
    from aer.models import InvestmentBrief, MLPrediction

    ws = _scorer(tmp_path, monkeypatch)
    conn = sqlite3.connect(str(tmp_path / "eval.db"))
    conn.executescript(EVAL_SCHEMA)
    assert "ml_prob_up" not in {r[1] for r in conn.execute("PRAGMA table_info(agent_eval)")}
    conn.close()
    ml = MLPrediction(
        ticker="AAPL",
        direction="UP",
        prob_up=0.59,
        prob_up_raw=0.42,
        predictor_version="blend-v1",
        cv_f1_macro=0.55,
        cv_f1_std=0.01,
        blend_cv_f1_mean=0.6,
        blend_cv_f1_std=0.02,
    )
    brief = InvestmentBrief(ticker="AAPL", company_name="AAPL", recommendation="BUY", conviction=0.6, ml_prediction=ml)
    ws.record_brief_generated(brief, {})
    ws._init_db()
    columns = "ml_direction, ml_prob_up, ml_prob_up_raw, ml_predictor_version"
    assert _rows(tmp_path, columns) == [("UP", 0.59, 0.42, "blend-v1")]
    columns = "ml_cv_f1_macro, ml_cv_f1_std, ml_blend_cv_f1_mean, ml_blend_cv_f1_std"
    assert _rows(tmp_path, columns) == [(0.55, 0.01, 0.6, 0.02)]


def _fake_download(closes: dict[str, float]):
    """A yf.download stand-in that returns the bars of `closes` from start (inclusive) to end (exclusive)."""
    import pandas as pd

    def _download(ticker, start, end, **kwargs):
        keep = {d: c for d, c in closes.items() if start <= date.fromisoformat(d) < end}
        return pd.DataFrame({"Close": list(keep.values())}, index=pd.DatetimeIndex(list(keep)))

    return _download


BRIEF_DAY = "2026-10-02"
RESOLUTION_DAY = "2026-10-09"


def _resolve_at(ws, now, closes):
    ws._now_et = lambda: now
    with patch("aer.evaluation.weekly_scorer.yf.download", side_effect=_fake_download(closes)) as download:
        resolved = ws.resolve_pending_outcomes()
    return resolved, download


@pytest.mark.parametrize("recommendation", ["BUY", "AVOID"])
def test_non_finite_close_is_retried_and_never_resolved(tmp_path, monkeypatch, recommendation):
    ws = _scorer(tmp_path, monkeypatch)
    _record(ws, recommendation)
    resolved, _ = _resolve_at(ws, _et(2026, 10, 12, 17), {BRIEF_DAY: 100.0, RESOLUTION_DAY: float("nan")})
    assert resolved == 0
    assert _rows(tmp_path, "resolution_status, resolution_attempts, actual_direction, synth_correct") == [
        ("PENDING", 1, None, None)
    ]


def test_non_finite_brief_close_is_retried_and_never_resolved(tmp_path, monkeypatch):
    ws = _scorer(tmp_path, monkeypatch)
    _record(ws, "SELL")
    resolved, _ = _resolve_at(ws, _et(2026, 10, 12, 17), {BRIEF_DAY: float("nan"), RESOLUTION_DAY: 90.0})
    assert resolved == 0
    assert _rows(tmp_path, "resolution_status, resolution_attempts, actual_direction") == [("PENDING", 1, None)]


def test_missing_resolution_date_bar_stays_pending_rather_than_resolving_on_a_later_bar(tmp_path, monkeypatch):
    ws = _scorer(tmp_path, monkeypatch)
    _record(ws)
    resolved, _ = _resolve_at(ws, _et(2026, 10, 14, 17), {BRIEF_DAY: 100.0, "2026-10-12": 110.0})
    assert resolved == 0
    assert _rows(tmp_path, "resolution_status, resolution_attempts, actual_5d_return") == [("PENDING", 1, None)]


def test_brief_bar_on_another_date_stays_pending(tmp_path, monkeypatch):
    ws = _scorer(tmp_path, monkeypatch)
    _record(ws)
    resolved, _ = _resolve_at(ws, _et(2026, 10, 12, 17), {"2026-10-05": 100.0, RESOLUTION_DAY: 110.0})
    assert resolved == 0
    assert _rows(tmp_path, "resolution_status, resolution_attempts") == [("PENDING", 1)]


def test_price_series_starting_one_day_late_keeps_the_row_pending_and_spends_an_attempt(tmp_path, monkeypatch):
    ws = _scorer(tmp_path, monkeypatch)
    _record(ws)
    assert _rows(tmp_path, "resolution_status, resolution_attempts") == [("PENDING", 0)]
    ws._now_et = lambda: _et(2026, 10, 14, 17)
    late = _fake_download({"2026-10-05": 100.0, "2026-10-12": 110.0})
    with patch("aer.evaluation.weekly_scorer.yf.download", side_effect=late):
        assert ws.resolve_pending_outcomes() == 0
    assert _rows(tmp_path, "resolution_status, resolution_attempts, actual_5d_return") == [("PENDING", 1, None)]


def test_resolution_date_before_the_close_is_not_eligible_and_after_it_is(tmp_path, monkeypatch):
    ws = _scorer(tmp_path, monkeypatch)
    _record(ws)
    closes = {BRIEF_DAY: 100.0, RESOLUTION_DAY: 110.0}
    resolved, download = _resolve_at(ws, _et(2026, 10, 9, 15), closes)
    assert resolved == 0
    download.assert_not_called()
    assert _rows(tmp_path, "resolution_status, resolution_attempts") == [("PENDING", 0)]
    resolved, _ = _resolve_at(ws, _et(2026, 10, 9, 16), closes)
    assert resolved == 1


@pytest.mark.parametrize("hour", [0, 9, 12, 15])
def test_no_attempt_and_no_download_at_any_hour_of_the_resolution_day_before_the_close(tmp_path, monkeypatch, hour):
    ws = _scorer(tmp_path, monkeypatch)
    _record(ws)
    closes = {BRIEF_DAY: 100.0, RESOLUTION_DAY: 110.0}
    resolved, download = _resolve_at(ws, _et(2026, 10, 9, hour), closes)
    assert resolved == 0
    download.assert_not_called()
    assert _rows(tmp_path, "resolution_status, resolution_attempts") == [("PENDING", 0)]
    resolved, _ = _resolve_at(ws, _et(2026, 10, 9, 17), closes)
    assert resolved == 1


def test_record_refuses_saturday_and_sunday_and_stores_nothing(tmp_path, monkeypatch, caplog):
    ws = _scorer(tmp_path, monkeypatch)
    for day in (3, 4):
        ws._now_et = lambda day=day: _et(2026, 10, day, 10)
        with caplog.at_level(logging.WARNING, logger=ws.logger.name):
            _record(ws)
    assert _rows(tmp_path) == []
    assert sum("not an NYSE session" in r.getMessage() for r in caplog.records) == 2


def test_record_refuses_an_exchange_holiday_and_the_label_skips_it(tmp_path, monkeypatch, caplog):
    ws = _scorer(tmp_path, monkeypatch)
    ws._now_et = lambda: _et(2026, 11, 26, 10)  # Thanksgiving, a Thursday
    with caplog.at_level(logging.WARNING, logger=ws.logger.name):
        _record(ws)
    assert _rows(tmp_path) == []
    assert sum("not an NYSE session" in r.getMessage() for r in caplog.records) == 1
    ws._now_et = lambda: _et(2026, 11, 23, 10)  # Monday before it: five sessions on is Tuesday 1 December
    _record(ws)
    assert _rows(tmp_path, "brief_date, resolution_date") == [("2026-11-23", "2026-12-01")]


def test_friday_evening_write_is_keyed_on_friday_even_when_utc_is_saturday(tmp_path, monkeypatch):
    ws = _scorer(tmp_path, monkeypatch)
    ws._now_et = lambda: _et(2026, 10, 2, 21)
    _record(ws)
    assert _rows(tmp_path, "brief_date, resolution_date") == [(BRIEF_DAY, RESOLUTION_DAY)]


@pytest.mark.parametrize(
    ("recommendation", "ml_direction", "brief_close", "resolution_close", "ret", "direction", "synth", "ml"),
    [
        ("BUY", "UP", 100.0, 110.0, 0.1, "UP", 1, 1),
        ("SELL", "UP", 100.0, 90.0, -0.1, "DOWN", 1, 0),
        ("AVOID", "DOWN", 100.0, 100.0, 0.0, "DOWN", 1, 1),
        ("BUY", "DOWN", 100.0, 100.0, 0.0, "DOWN", 0, 1),
    ],
)
def test_success_path_stores_return_direction_and_correctness(
    tmp_path, monkeypatch, recommendation, ml_direction, brief_close, resolution_close, ret, direction, synth, ml
):
    ws = _scorer(tmp_path, monkeypatch)
    _record(ws, recommendation, ml_direction)
    resolved, _ = _resolve_at(
        ws, _et(2026, 10, 12, 17), {BRIEF_DAY: brief_close, "2026-10-06": 999.0, RESOLUTION_DAY: resolution_close}
    )
    assert resolved == 1
    status, stored_ret, stored_dir, stored_synth, stored_ml = _rows(
        tmp_path, "resolution_status, actual_5d_return, actual_direction, synth_correct, ml_correct"
    )[0]
    assert status == "RESOLVED"
    assert stored_ret == pytest.approx(ret, abs=1e-12)
    assert (stored_dir, stored_synth, stored_ml) == (direction, synth, ml)


@pytest.mark.parametrize("error", [ConnectionError("down"), TimeoutError("slow")])
def test_fetch_errors_count_as_an_attempt(tmp_path, monkeypatch, error):
    ws = _scorer(tmp_path, monkeypatch)
    _record(ws)
    ws._now_et = lambda: _et(2026, 10, 12, 17)
    with patch("aer.evaluation.weekly_scorer.yf.download", side_effect=error):
        assert ws.resolve_pending_outcomes() == 0
    assert _rows(tmp_path, "resolution_status, resolution_attempts") == [("PENDING", 1)]


def test_programming_error_propagates_and_is_not_counted_as_an_attempt(tmp_path, monkeypatch):
    ws = _scorer(tmp_path, monkeypatch)
    _record(ws)
    ws._now_et = lambda: _et(2026, 10, 12, 17)
    with patch.object(ws, "_close_on", side_effect=TypeError("bug")), pytest.raises(TypeError):
        ws.resolve_pending_outcomes()
    assert _rows(tmp_path, "resolution_status, resolution_attempts") == [("PENDING", 0)]


def test_row_older_than_the_retry_window_becomes_unresolvable_on_its_next_failure(tmp_path, monkeypatch):
    from aer.ml.constants import RESOLUTION_RETRY_DAYS

    ws = _scorer(tmp_path, monkeypatch)
    _record(ws)
    ws._now_et = lambda: _et(2026, 10, 12, 17)
    stale = date(2026, 10, 12) - timedelta(days=RESOLUTION_RETRY_DAYS + 1)
    conn = sqlite3.connect(str(tmp_path / "eval.db"))
    conn.execute("UPDATE agent_eval SET resolution_date=?", (stale.isoformat(),))
    conn.commit()
    conn.close()
    with patch("aer.evaluation.weekly_scorer.yf.download", side_effect=ConnectionError("down")):
        ws.resolve_pending_outcomes()
    assert _rows(tmp_path, "resolution_status, resolution_attempts") == [("UNRESOLVABLE", 1)]


def test_unexpected_error_on_one_row_is_logged_counted_and_later_rows_still_resolve(tmp_path, monkeypatch, caplog):
    ws = _scorer(tmp_path, monkeypatch)
    _record(ws, ticker="AAPL")
    _record(ws, ticker="MSFT")
    ws._now_et = lambda: _et(2026, 10, 12, 17)
    closes = {date.fromisoformat(BRIEF_DAY): 100.0, date.fromisoformat(RESOLUTION_DAY): 110.0}

    def close_on(ticker, day):
        if ticker == "AAPL":
            raise TypeError("bug")
        return closes[day]

    with patch.object(ws, "_close_on", side_effect=close_on), pytest.raises(TypeError, match="bug"):
        with caplog.at_level(logging.ERROR, logger=ws.logger.name):
            ws.resolve_pending_outcomes()
    assert _rows(tmp_path, "ticker, resolution_status, resolution_attempts") == [
        ("AAPL", "PENDING", 0),
        ("MSFT", "RESOLVED", 0),
    ]
    assert any("1 rows raised an unexpected error" in r.getMessage() for r in caplog.records)
