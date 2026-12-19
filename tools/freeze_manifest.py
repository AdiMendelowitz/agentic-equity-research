"""Count-only manifest of a frozen copy of the evaluation store, with the adjusted closes the scorer will need.

Every path comes from the command line. The copy is checked against --expect-sha256 before it is opened, then opened
read-only and immutable. Outcome columns are read only as IS NOT NULL flags, never by value.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sqlite3
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd

from aer.evaluation.scoring import ScoringConfig, assign_blocks, merge_small_blocks
from aer.utils.trading_calendar import add_trading_days, is_trading_day

STAMP = "20261212"
BLOCK_LENGTHS = (20, 10, 5)
RESOLUTION_SESSIONS = 5
PRICE_LEAD_SESSIONS = 10
BENCHMARK = "SPY"
DIRECTION = {"BUY": "up", "SELL": "down", "AVOID": "down", "HOLD": "abstention"}
OUTCOME_COLUMNS = ("actual_direction", "actual_5d_return", "synth_correct", "ml_correct")
ROWS_SQL = (
    "SELECT ticker, brief_date, resolution_date, recommendation, resolution_status, created_at, "
    "actual_direction IS NOT NULL FROM agent_eval"
)
SQL = (ROWS_SQL,)

Fetch = Callable[[list[str], date, date], pd.DataFrame]


def check_outcome_guard(sql: str) -> None:
    """Refuse SQL that names an outcome column in any form other than `<column> IS NOT NULL`."""
    for column in OUTCOME_COLUMNS:
        if re.search(rf"\b{column}\b(?! IS NOT NULL\b)", sql):
            raise ValueError(f"outcome column {column} is read by value")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_rows(db: Path) -> list[tuple[str, str, str | None, str, str, float, int]]:
    for sql in SQL:
        check_outcome_guard(sql)
    conn = sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro&immutable=1", uri=True)
    try:
        return list(conn.execute(ROWS_SQL))
    finally:
        conn.close()


def _day(text: str) -> date:
    return date.fromisoformat(text[:10])


def fold_of(created_at: float, boundary: float) -> str:
    return "development" if created_at < boundary else "M9"


def block_counts(brief_dates: list[date], anchor: date) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for length in BLOCK_LENGTHS:
        if not brief_dates:
            out[str(length)] = {"before_merge": 0, "after_merge": 0}
            continue
        config = ScoringConfig(block_length_sessions=length, block_anchor=anchor)
        blocks = assign_blocks(brief_dates, config)
        merged, _ = merge_small_blocks(blocks)
        out[str(length)] = {"before_merge": len(set(blocks.tolist())), "after_merge": len(set(merged.tolist()))}
    return out


def fold_counts(rows: Sequence[tuple[str, str, str | None, str, str, float, int]], anchor: date) -> dict[str, object]:
    briefs = [_day(r[1]) for r in rows]
    pairs = Counter((r[0], b) for r, b in zip(rows, briefs, strict=True))
    duplicates = [n for n in pairs.values() if n > 1]
    wrong_resolution = sum(
        1
        for r, b in zip(rows, briefs, strict=True)
        if r[2] is not None and _day(r[2]) != add_trading_days(b, RESOLUTION_SESSIONS)
    )
    called = [
        b
        for r, b in zip(rows, briefs, strict=True)
        if DIRECTION.get(r[3]) in ("up", "down") and r[6] and is_trading_day(b) and b >= anchor
    ]
    eligible = sum(1 for r in rows if DIRECTION.get(r[3]) in ("up", "down") and r[6])
    return {
        "rows": len(rows),
        "distinct_tickers": len({r[0] for r in rows}),
        "distinct_brief_dates": len(set(briefs)),
        "first_brief_date": min(briefs).isoformat() if briefs else None,
        "last_brief_date": max(briefs).isoformat() if briefs else None,
        "brief_date_not_session": sum(1 for b in briefs if not is_trading_day(b)),
        "resolution_date_null": sum(1 for r in rows if r[2] is None),
        "resolution_not_5_sessions": wrong_resolution,
        "duplicate_ticker_sessions": {"groups": len(duplicates), "rows": sum(duplicates)},
        "recommendation": dict(sorted(Counter(r[3] for r in rows).items())),
        "direction_class": dict(sorted(Counter(DIRECTION.get(r[3], "other") for r in rows).items())),
        "resolution_status": dict(sorted(Counter(r[4] for r in rows).items())),
        "actual_direction_not_null": sum(1 for r in rows if r[6]),
        "called_resolved_rows": eligible,
        "called_resolved_rows_outside_blocks": eligible - len(called),
        "blocks": block_counts(called, anchor),
    }


def fetch_closes(tickers: list[str], start: date, end: date) -> pd.DataFrame:
    """Daily adjusted closes from start to end inclusive, from the source and adjustment weekly_scorer._close_on uses."""
    import yfinance as yf

    hist = yf.download(tickers, start=start, end=add_trading_days(end, 1), progress=False, auto_adjust=True)
    close = hist["Close"]
    if isinstance(close, pd.Series):
        close = close.to_frame(tickers[0])
    long = close.rename_axis(index="date", columns="ticker").stack().rename("adj_close").reset_index()
    long["date"] = pd.to_datetime(long["date"]).dt.date
    return long[["ticker", "date", "adj_close"]]


def write_prices(frame: pd.DataFrame, path: Path) -> int:
    frame = frame[frame["adj_close"].map(lambda v: math.isfinite(float(v)))]
    frame = frame.sort_values(["ticker", "date"]).reset_index(drop=True)
    lines = ["ticker,date,adj_close"] + [
        f"{t},{d.isoformat()},{float(c)!r}" for t, d, c in frame.itertuples(index=False)
    ]
    path.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    return len(frame)


def missing_pairs(rows: Sequence[tuple[str, str, str | None, str, str, float, int]], prices: Path) -> int:
    have = {(t, d) for t, d in pd.read_csv(prices, dtype=str)[["ticker", "date"]].itertuples(index=False)}
    needed: set[tuple[str, str]] = set()
    for r in rows:
        for day in (r[1], r[2]):
            if day is not None and is_trading_day(_day(day)):
                needed |= {(r[0], day[:10]), (BENCHMARK, day[:10])}
    return len(needed - have)


def main(argv: Sequence[str] | None = None, fetch: Fetch = fetch_closes) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--expect-sha256", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--boundary", required=True)
    parser.add_argument("--anchor", required=True)
    args = parser.parse_args(argv)

    db_sha = sha256_file(args.db)
    if db_sha != args.expect_sha256.lower():
        print(f"STOP: sha256 differs, {db_sha}")
        return 1
    boundary, anchor = float(args.boundary), date.fromisoformat(args.anchor)
    rows = read_rows(args.db)
    folds = {name: [r for r in rows if fold_of(r[5], boundary) == name] for name in ("development", "M9")}
    counts = {name: fold_counts(part, anchor) for name, part in folds.items()}
    for name, c in counts.items():
        print(name, json.dumps(c, sort_keys=True))

    briefs = [_day(r[1]) for r in rows]
    resolutions = [_day(r[2]) for r in rows if r[2] is not None]
    if not briefs or not resolutions:
        print("STOP: no brief or no resolution date in the store")
        return 1
    tickers = sorted({r[0] for r in rows} | {BENCHMARK})
    start, end = add_trading_days(min(briefs), -PRICE_LEAD_SESSIONS), max(resolutions)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    prices = args.out_dir / f"prices-{STAMP}.csv"
    price_rows = write_prices(fetch(tickers, start, end), prices)
    prices_sha = sha256_file(prices)
    missing = missing_pairs(rows, prices)
    print(f"prices {prices.name} sha256 {prices_sha} rows {price_rows}")
    print(f"ticker-date pairs without a close {missing}")

    manifest = {
        "db_sha256": db_sha,
        "prices_sha256": prices_sha,
        "prices_rows": price_rows,
        "prices_range": [start.isoformat(), end.isoformat()],
        "prices_tickers": len(tickers),
        "pairs_without_close": missing,
        "folds": counts,
        "boundary": args.boundary,
        "anchor": args.anchor,
        "script_md5": hashlib.md5(Path(__file__).read_bytes(), usedforsecurity=False).hexdigest(),
        "utc_time": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    out = args.out_dir / f"manifest-{STAMP}.json"
    out.write_bytes((json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    manifest_sha = sha256_file(out)
    print(f"manifest {out.name} sha256 {manifest_sha}")
    print(f"FREEZE MANIFEST DONE {manifest_sha}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
