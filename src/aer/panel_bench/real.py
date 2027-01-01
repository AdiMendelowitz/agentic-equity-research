"""The sealed real-price test of the design, section 5.

The file of 2015 to 2022 was explored. The file of 2023 to April 2026 is opened here for the first time, once the
digest is public. Only sums over blocks of 20 sessions leave this module; no price row is written.
"""

import hashlib
import itertools
import math
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from aer.bench import harness as first_bench
from aer.data.integrity import PriceIntegrityError
from aer.ml import models
from aer.ml.constants import MAX_DAILY_RETURN_PCT, MIN_TRAINING_BARS, PREDICTION_HORIZON_DAYS
from aer.ml.features import label_series
from aer.ml.panel import CLIP_PROB, panel_features
from aer.panel_bench import arms

EXPLORED = ("history-explore-2015-2022.csv.gz", "e3cbf251a29e50c1ed937b04f23e4acdd710b11da423b7e7127437a29e29a89d")
SEALED = ("history-SEALED-2023-202604.csv.gz", "65bc127c3d8d9ac344ae95bf784f81d5fa5702b5c7b42a8ecdc4b9496a41a8d2")
MARKET = "SPY"
LEFT_OUT = (MARKET, "GOOG")  # the market itself, and the second Alphabet share class
SEALED_START = pd.Timestamp("2023-01-01")
CADENCE = 60
BLOCK = 20
MIN_NAMES = 20  # a rank correlation across fewer names is left out
RELEASED_WINDOW = 556  # feature rows in the three years of prices that the live path downloads
REAL_ARMS = tuple(a for a in arms.ARMS if a != "panel-reweighted")
BINS = (0.0, 0.05, 0.2, 0.35, 0.5, 0.65, 0.8, 0.95, 1.0)
_COLUMNS = {"open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume", "adj_close": "Adjusted"}


class Panel(NamedTuple):
    dates: pd.DatetimeIndex  # session number -> date
    frames: dict[str, pd.DataFrame]  # features and label by session number
    first_refusal: dict[str, int]  # first session that the live data check refuses; the ticker leaves there
    refused: list[str]
    reversal: pd.DataFrame  # per session: rank correlation of rel_5 with the next return, and market volatility


def read(path: Path, sha256: str) -> pd.DataFrame:
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise SystemExit(f"refused: {path.name} is not the frozen file")
    return pd.read_csv(path, parse_dates=["date"])


def verify(folder: Path) -> None:
    """Compare the sha256 of both frozen files. Reads bytes, never a price."""
    for name, sha256 in (EXPLORED, SEALED):
        path = folder / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
            raise SystemExit(f"refused: {name} is missing or is not the frozen file")


def usable_rows(history: pd.DataFrame) -> pd.DataFrame:
    """Drop repeated rows, rows with a missing value and rows on a date without a row of the market."""
    rows = history.drop_duplicates(["ticker", "date"]).dropna()
    return rows[rows["date"].isin(rows.loc[rows["ticker"] == MARKET, "date"])]


def first_refused_row(prices: pd.DataFrame) -> int | None:
    """The first row at which the live data check would refuse the series: a jump, or a fourth zero-volume session."""
    jump = prices["Close"].pct_change().abs().to_numpy() * 100 > MAX_DAILY_RETURN_PCT
    halted = (prices["Volume"] == 0).rolling(4).sum().to_numpy() == 4
    found = np.flatnonzero(jump | halted)
    return int(found[0]) if len(found) else None


def build(history: pd.DataFrame) -> Panel:
    """Features on the whole series. Each uses its own row and earlier ones only."""
    rows = usable_rows(history)
    if len(rows) < len(history):
        print(f"price rows left out as repeated, incomplete or off the market's dates: {len(history) - len(rows)}")
    tables = {str(t): p.set_index("date").sort_index() for t, p in rows.groupby("ticker")}
    dates = pd.DatetimeIndex(tables[MARKET].index)
    market = np.log(tables[MARKET]["adj_close"]).diff()
    frames, first_refusal, refused, past, ahead = {}, {}, [], {}, {}
    for ticker, table in tables.items():
        if ticker in LEFT_OUT:
            continue
        prices = table.rename(columns=_COLUMNS)[list(_COLUMNS.values())]
        stop = first_refused_row(prices)
        # The features stop before the refused row and the ticker leaves there. The labels come from the whole
        # series, so the sessions just before it are still scored.
        usable = prices.iloc[:stop]
        try:
            features = panel_features(ticker, usable, market)
        except (PriceIntegrityError, ValueError):  # too short for the live data check
            refused.append(ticker)
            continue
        features["label"] = label_series(prices).reindex(features.index)
        if stop is not None:
            first_refusal[ticker] = int(dates.searchsorted(prices.index[stop]))
        adjusted = np.log(prices["Adjusted"])
        past[ticker] = adjusted.diff().sub(market.reindex(prices.index)).rolling(5).sum().reindex(dates)
        ahead[ticker] = (adjusted.shift(-PREDICTION_HORIZON_DAYS) - adjusted).reindex(dates)
        features.index = dates.get_indexer(features.index)
        frames[ticker] = features
    before, after = pd.DataFrame(past), pd.DataFrame(ahead)
    both = before.notna() & after.notna()
    rank = before.where(both).rank(axis=1).corrwith(after.where(both).rank(axis=1), axis=1)
    reversal = pd.DataFrame(
        {"rank_correlation": rank.to_numpy(), "volatility": market.rolling(20).std().to_numpy()},
        index=np.arange(len(dates)),
    )
    reversal.loc[both.sum(axis=1).to_numpy() < MIN_NAMES, "rank_correlation"] = np.nan
    return Panel(dates, frames, first_refusal, refused, reversal)


def eligible(panel: Panel, origin: int) -> list[str]:
    """Enough labelled rows in the last three years. A ticker that left before the origin has no row to score."""
    last = origin - PREDICTION_HORIZON_DAYS
    return [
        ticker
        for ticker, frame in panel.frames.items()
        if panel.first_refusal.get(ticker, origin + 1) > origin
        and len(frame.loc[last - RELEASED_WINDOW + 1 : last].dropna(subset=["label"])) >= MIN_TRAINING_BARS
    ]


def origins(panel: Panel, start: pd.Timestamp) -> list[int]:
    first = int(panel.dates.searchsorted(start))
    return list(range(first, len(panel.dates) - PREDICTION_HORIZON_DAYS, CADENCE))


def released_fits(frame: pd.DataFrame, last: int) -> bool:
    """False where the released model cannot be fitted, for example when a fold holds one class of label."""
    try:
        return models.fit_ensemble(arms.labelled(frame, last), deterministic=True) is not None
    except ValueError:
        return False


def compute(panel: Panel, origin: int) -> dict[str, np.ndarray]:
    last = origin - PREDICTION_HORIZON_DAYS
    names = eligible(panel, origin)
    train = {t: panel.frames[t] for t in names}
    recent = {t: f.loc[last - RELEASED_WINDOW + 1 :] for t, f in train.items()}
    score = {t: f.loc[origin : origin + CADENCE - 1].dropna(subset=["label"]) for t, f in train.items()}
    unfit = [t for t, f in score.items() if len(f) and not released_fits(recent[t], last)]
    if unfit:
        print(f"session {origin}: left out of every arm, blend-v1 cannot be fitted: {', '.join(unfit)}", flush=True)
    score = {t: f for t, f in score.items() if len(f) and t not in unfit}
    parts = []
    for arm in REAL_ARMS:
        rows = {t: (recent if arm == "blend-v1" else train)[t] for t in score}
        parts.append(arms.rows_of(arm, origin, score, arms.PREDICTORS[arm](rows, score, last)))
    return arms.join(parts)


def _losses(rows: pd.DataFrame) -> pd.Series:
    p = rows["prob"].clip(CLIP_PROB, 1 - CLIP_PROB)
    return pd.Series(np.where(rows["label"] == 1, -np.log(p), -np.log1p(-p)), index=rows.index)


def aggregate(rows: pd.DataFrame, panel: Panel, start: pd.Timestamp) -> dict[str, list[dict]]:
    """Per block and arm, per probability band and arm, per arm, and the described reversal."""
    first = int(panel.dates.searchsorted(start))
    rows = rows.assign(loss=_losses(rows), block=(rows["session"] - first) // BLOCK)
    blocks: list[dict] = []
    for (number, arm), part in rows.groupby(["block", "arm"], sort=True):
        block = int(str(number))
        blocks.append(
            {
                "block": block,
                "first_date": panel.dates[first + block * BLOCK].date().isoformat(),
                "arm": arm,
                "n": len(part),
                "log_loss": float(part["loss"].mean()),
                "up_rate": float(part["label"].mean()),
            }
        )
    bands: list[dict] = []
    for arm, part in rows.groupby("arm", sort=True):
        for low, high in itertools.pairwise(BINS):
            inside = part[(part["prob"] > low) & (part["prob"] <= high)]
            if len(inside):
                mean, rate = float(inside["prob"].mean()), float(inside["label"].mean())
                bands.append(
                    {"arm": arm, "low": low, "high": high, "n": len(inside), "mean_prob": mean, "up_rate": rate}
                )
    summary = [
        {
            "arm": arm,
            "n": len(part),
            "tickers": part["ticker"].nunique(),
            "log_loss": float(part["loss"].mean()),
            "brier": float(((part["prob"] - part["label"]) ** 2).mean()),
            "auc": float(roc_auc_score(part["label"], part["prob"])),
            "train_loss": float(part.groupby("origin")["train_loss"].first().mean()),
            "valid_loss": float(part.groupby("origin")["valid_loss"].first().mean()),
        }
        for arm, part in rows.groupby("arm", sort=True)
    ]
    before = panel.reversal.loc[: first - 1, "volatility"]
    rough = panel.reversal.loc[first:].dropna()
    rough = rough[rough["volatility"] > before.median()]["rank_correlation"]
    means = rough.groupby((rough.index.to_numpy() - first) // BLOCK).mean()
    reversal = [{"block": int(b), "rank_correlation": float(v)} for b, v in means.items()]
    reversal = reversal or [{"block": 0, "rank_correlation": math.nan}]
    return {"real_blocks": blocks, "real_bands": bands, "real_summary": summary, "real_reversal": reversal}


Files = tuple[tuple[str, str], ...]
_PANEL: dict[tuple[str, Files], Panel] = {}


def load(folder: Path, files: Files) -> Panel:
    return build(pd.concat([read(folder / name, sha256) for name, sha256 in files], ignore_index=True))


def _task(origin: int, folder: str, files: Files) -> dict[str, np.ndarray]:
    if (folder, files) not in _PANEL:
        _PANEL[folder, files] = load(Path(folder), files)
    return compute(_PANEL[folder, files], origin)


def run(
    folder: Path, workers: int, start: pd.Timestamp = SEALED_START, files: Files = (EXPLORED, SEALED)
) -> dict[str, list[dict]]:
    panel = load(folder, files)
    todo = origins(panel, start)
    print(f"sessions: {len(panel.dates)}, names: {len(panel.frames)}, refits: {len(todo)}", flush=True)
    print(f"refused by the data check: {', '.join(panel.refused) or 'none'}")
    print(f"left where the live data check refuses: {', '.join(sorted(panel.first_refusal)) or 'none'}", flush=True)
    parts = []
    with first_bench.pool(workers) as executor:
        for part in first_bench.run_tasks([(o, str(folder), files) for o in todo], executor, _task):
            parts.append(part)
            print(f"refit {len(parts)}/{len(todo)}", flush=True)
    rows = pd.DataFrame(arms.join(parts))
    rows = rows.sort_values(["arm", "ticker", "session"], kind="stable", ignore_index=True)
    return aggregate(rows, panel, start)
