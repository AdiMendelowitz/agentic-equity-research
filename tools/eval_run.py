"""Runner for the M8 and M9 reads under notes/prereg/eval-contract-v1.md.

`verify` opens no row. `run --confirm "M9 READ: yes"` verifies, logs the open, then scores both folds in one
invocation with the bound entry points. The digest of the contract file is a constant here and never an argument.
Rows 7 and 8 point estimates are computed here when the bound entry point returns none, and are labelled so.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata as md
import io
import os
import platform
import re
import shutil
import sqlite3
import stat
import subprocess
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from aer.evaluation.inference import pesaran_timmermann
from aer.evaluation.scoring import (
    FOLDS,
    STORE_COLUMNS,
    Bound,
    Descriptives,
    ScoreResult,
    ScoringConfig,
    assign_blocks,
    bound_template,
    build_frame,
    merge_small_blocks,
    score_with_sensitivity,
)

ROOT = Path(__file__).resolve().parent.parent
CONTRACT_SHA256 = "763f3f3b0c501cb8c5f97cd7d8f954fea287b751994ffefb0e2139c547855576"
CONTRACT = ROOT / "notes" / "prereg" / "eval-contract-v1.md"
FREEZE_DIR = ROOT / "notes" / "freeze"
RUNS_DIR = ROOT / "notes" / "runs"
STAMP = "20261212"
DB_NAME, MANIFEST_NAME, PRICES_NAME = f"eval-frozen-{STAMP}.db", f"manifest-{STAMP}.json", f"prices-{STAMP}.csv"
BOUNDARY = 1793990160.521773
CONFIRM = "M9 READ: yes"
SCORING_FILES = (
    "src/aer/evaluation/scoring.py",
    "src/aer/evaluation/inference.py",
    "src/aer/utils/trading_calendar.py",
)
LIBRARIES = ("numpy", "pandas", "pandas-market-calendars")
GATE_COLUMNS = ("ml_direction", "ml_prob_up_raw")
STORE_NEEDED = (*STORE_COLUMNS, *GATE_COLUMNS)
STORE_SQL = f"SELECT {', '.join(STORE_NEEDED)} FROM agent_eval"  # noqa: S608 (constant column names)
MODULE_OF = {
    "src/aer/evaluation/scoring.py": "aer.evaluation.scoring",
    "src/aer/evaluation/inference.py": "aer.evaluation.inference",
    "src/aer/utils/trading_calendar.py": "aer.utils.trading_calendar",
}
GATE_UP, GATE_DOWN, MIN_BOOT_BLOCKS = 0.60, 0.40, 6
RUNNER_LABEL = "point estimate, runner"
SKIPPED = (
    "Not computed by this runner:\n"
    "- contract row 3 (macro-F1 across CV folds): it needs no M9 row and is not read here.\n"
    "- row 4 lines for calls before eligibility, resolved, and the unresolvable split into the attempt cap and the "
    "30-day rule: the scoring frame holds scored rows only and the 30-day rule needs columns outside the read.\n"
    "- the date-level plot of the row 1 score (row 2d, private): not produced.\n"
    "Rows 9, 10 and 11 are computed by runner code from the same single read, not by a bound entry point, and "
    "carry the label descriptive. Their interval is empty below 6 blocks.\n"
    "ml_direction selects the row 9 to 11 population (rows with a non-null ml_direction and a finite "
    "ml_prob_up_raw) and never scores; private_*_gate_direction.csv counts the scored rows by ml_direction and "
    "probability band before that selection.\n"
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def utc_stamp() -> str:
    return datetime.now(UTC).strftime("%Y%m%d-%H%M%S")


def installed_version(name: str) -> str:
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return "not installed"


def _git(*args: str) -> bytes:
    argv = ["git", *args]  # noqa: S607 (fixed read-only argv from git_show and git_head)
    done = subprocess.run(argv, cwd=ROOT, capture_output=True, check=False)  # noqa: S603 (same fixed argv)
    if done.returncode != 0:
        raise OSError(f"git {' '.join(args)} exit {done.returncode}")
    return done.stdout


def git_show(rel: str) -> bytes:
    return _git("show", f"HEAD:{rel}")


def git_head() -> str:
    return _git("rev-parse", "HEAD").decode("utf-8").strip()


def module_file(rel: str) -> str:
    return str(Path(sys.modules[MODULE_OF[rel]].__file__ or "").resolve())


def store_columns(db: Path) -> list[str]:
    conn = sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro&immutable=1", uri=True)
    try:
        return [row[1] for row in conn.execute("PRAGMA table_info(agent_eval)")]
    finally:
        conn.close()


def open_store(db: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro&immutable=1", uri=True)


def read_store(db: Path) -> pd.DataFrame:
    conn = open_store(db)
    try:
        return pd.read_sql_query(STORE_SQL, conn)
    finally:
        conn.close()


class Log:
    def __init__(self, path: Path) -> None:
        self.path, self.failures = path, []

    def line(self, text: str) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(text + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def check(self, name: str, expected: object, actual: Callable[[], object]) -> None:
        try:
            got = actual()
        except (OSError, ValueError, sqlite3.Error) as exc:
            got = f"unreadable: {exc}"
        ok = expected == got
        self.line(f"{'PASS' if ok else 'FAIL'} {name} expected {expected} actual {got}")
        if not ok:
            self.failures.append(name)


def _field(pattern: str, text: str) -> str:
    found = re.search(pattern, text)
    return found.group(1) if found else "not found in the contract text"


def _missing_columns(db: Path) -> str:
    have = set(store_columns(db))
    return ", ".join(c for c in STORE_NEEDED if c not in have) or "none missing"


def verify(log_path: Path) -> list[str]:
    """Run the contract's run-time checks in order; returns the names of the failed checks."""
    log = Log(log_path)
    log.line(f"runner sha256 {sha256_bytes(Path(__file__).read_bytes())}")
    data = CONTRACT.read_bytes()
    log.check("contract sha256", CONTRACT_SHA256, lambda: sha256_bytes(data))
    if log.failures:
        log.line("VERIFY FAIL")
        return log.failures
    text = data.decode("utf-8")
    hexa = r"sha256 ([0-9a-f]{64})"
    for label, name in (("frozen copy", DB_NAME), ("manifest", MANIFEST_NAME), ("prices file", PRICES_NAME)):
        pattern = re.escape(name) + r"[^\n]*?" + hexa
        log.check(f"{label} sha256", _field(pattern, text), lambda name=name: sha256_file(FREEZE_DIR / name))
    log.check("frozen copy columns", "none missing", lambda: _missing_columns(FREEZE_DIR / DB_NAME))
    for rel in SCORING_FILES:
        expected = _field(re.escape(rel) + r" " + hexa, text)
        log.check(f"imported {rel}", str((ROOT / rel).resolve()), lambda rel=rel: module_file(rel))
        log.check(f"git stored {rel}", expected, lambda rel=rel: sha256_bytes(git_show(rel)))
        log.check(f"working file {rel}", expected, lambda rel=rel: sha256_file(ROOT / rel))
    bound = _field(r"numpy (\d+(?:\.\d+)*), pandas", text), _field(r"pandas (\d+(?:\.\d+)*) and pandas-market", text)
    bound += (_field(r"pandas-market-calendars (\d+(?:\.\d+)*) as resolved", text),)
    for name, expected in zip(LIBRARIES, bound, strict=True):
        log.check(f"library {name}", expected, lambda name=name: installed_version(name))
    log.line(f"python {platform.python_version()} {platform.python_implementation()}")
    for dist in sorted(md.distributions(), key=lambda d: (d.metadata["Name"] or "").lower()):
        log.line(f"dist {dist.metadata['Name']}=={dist.version}")
    log.line("VERIFY FAIL" if log.failures else "VERIFY PASS")
    return log.failures


@dataclass
class Fold:
    frame: pd.DataFrame
    counts: dict[str, int]
    results: dict[int, ScoreResult]
    bounds: tuple[Bound, ...]
    gate: pd.DataFrame | None = None
    direction_counts: Sequence[tuple[str, str, int]] = ()


def _f(value: object) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return ""
    return format(value, ".10g") if isinstance(value, float) else str(value)


def _csv(header: Sequence[str], rows: Sequence[Sequence[object]]) -> bytes:
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(header)
    writer.writerows([[_f(v) for v in row] for row in rows])
    return out.getvalue().encode("utf-8")


def _market(frame: pd.DataFrame) -> tuple[int, float | None, int]:
    diff = (frame["ticker_return"] - frame["spy_return"]).to_numpy(dtype=float)
    present = np.isfinite(diff)
    keep = present & (diff != 0.0)
    hit = (frame["pred_up"].to_numpy() == (diff > 0.0))[keep]
    return int(keep.sum()), float(hit.mean()) if keep.any() else None, int((present & (diff == 0.0)).sum())


def _bench(frame: pd.DataFrame, name: str) -> tuple[int, int, np.ndarray]:
    column = frame[name].astype("boolean")
    present = column.notna().to_numpy()
    bench_ok = column.fillna(False).to_numpy(dtype=bool) == frame["actual_up"].to_numpy()
    gain = (frame["pred_up"].to_numpy() == frame["actual_up"].to_numpy()).astype(float) - bench_ok.astype(float)
    return int(present.sum()), int(bench_ok[present].sum()), gain[present]


def _design_cell(blocks: int, estimate: float | None) -> tuple[float | None, str]:
    base = f"CR0 clustered by 20-session block, k={blocks}"
    if blocks < 2:
        return None, f"not estimable, {'one block' if blocks == 1 else 'no blocks'}, k={blocks}"
    return estimate, base + ("; unreliable, fewer than 6 blocks" if blocks < ScoringConfig().min_blocks else "")


def _random_rates(d: Descriptives) -> tuple[float, float]:
    """Class-matched random p a + (1 - p)(1 - a) as published; same-rate random a^2 + (1 - a)^2."""
    p, a = d.pred_up_share, d.actual_up_share
    return p * a + (1 - p) * (1 - a), a * a + (1 - a) ** 2


def _contract_rows(f: Fold) -> list[tuple[object, ...]]:
    p, d1, frame = f.results[20], f.bounds[0], f.frame
    d = p.descriptive
    pt = p.pt
    row1 = f"bound template D=1; {pt.status}, k={pt.k}"
    if pt.p_value is not None:
        row1 = f"sign-flip over {pt.k} blocks, statistic {_f(pt.statistic)}, p {_f(pt.p_value)}"
    rows: list[tuple[object, ...]] = [
        ("1", "date-centred PT score mean", p.n_rows, d1.row1_mean, d1.row1_lower, d1.row1_upper, row1, "primary"),
        (
            "2",
            "hit rate",
            p.n_rows,
            d1.hit_rate,
            d1.hit_lower,
            d1.hit_upper,
            f"bound template D=1, Wilson assuming independent calls; {p.hit.status}, k={p.hit.k}; {p.hit_caveat}",
            "exploratory",
        ),
        ("1d", "within-date mean", p.n_rows, d.within_date_pt_mean, None, None, "descriptive", "descriptive"),
        ("1d", "between-date mean", p.n_rows, d.between_date_pt_mean, None, None, "descriptive", "descriptive"),
        ("1d", "fold-wide mean", p.n_rows, d.fold_wide_pt_mean, None, None, "descriptive", "descriptive"),
        ("1d", "attenuation factor", p.n_rows, d.attenuation_factor, None, None, "descriptive", "descriptive"),
        ("1d", "dates scoring zero", d.zero_score_date_count, None, None, None, "count", "descriptive"),
        ("1d", "rows scoring zero", d.zero_score_row_count, None, None, None, "count", "descriptive"),
        ("2d", "chance hit rate", p.n_rows, d.chance_hit_rate, None, None, "descriptive", "descriptive"),
        ("2d", "pooled MCC", p.n_rows, d.pooled_mcc, None, None, "descriptive", "descriptive"),
        (
            "2d",
            "pooled balanced accuracy",
            p.n_rows,
            d.pooled_balanced_accuracy,
            None,
            None,
            "descriptive",
            "descriptive",
        ),
        ("2d", "always-up hit rate", p.n_rows, d.always_up_hit_rate, None, None, "descriptive", "descriptive"),
        ("2d", "always-down hit rate", p.n_rows, d.always_down_hit_rate, None, None, "descriptive", "descriptive"),
        ("2d", "calls up", d.n_pred_up, d.pred_up_share, None, None, "count and share", "descriptive"),
        ("2d", "outcomes up", d.n_actual_up, d.actual_up_share, None, None, "count and share", "descriptive"),
        (
            "6",
            "Pesaran-Timmermann statistic",
            p.n_rows,
            pesaran_timmermann(frame["pred_up"], frame["actual_up"]),
            None,
            None,
            "asymptotic statistic, no p-value",
            "descriptive",
        ),
    ]
    n7, est7, zero7 = _market(frame)
    m = p.market_hit
    if m is not None and m.estimate is not None:
        est7, method7 = m.estimate, f"section 2, k={m.k}"
    else:
        method7 = f"{RUNNER_LABEL}; not testable, k={m.k if m else 0}; zero differences excluded {zero7}"
    rows.append(("7", "market-relative hit rate", n7, est7, None, None, method7, "exploratory"))
    for metric, name, res in (
        ("paired gain vs momentum", "bench_momentum_up", p.momentum),
        ("paired gain vs past up-rate", "bench_baserate_up", p.base_rate),
    ):
        n8, _, gain = _bench(frame, name)
        est = float(gain.mean()) if n8 else None
        method = f"{RUNNER_LABEL}; not testable, k={res.k if res else 0}"
        if res is not None and res.estimate is not None:
            est, method = res.estimate, f"section 2, k={res.k}, p_holm {_f(res.p_holm)}"
        rows.append(("8", metric, n8, est, None, None, method, "secondary"))
    estimate, method = _design_cell(p.blocks, p.design_effect)
    rows.append(("1", "design effect", p.blocks, estimate, None, None, method, "descriptive"))
    same_text = "a caller whose up-rate equals the outcome up-rate a: expected hit rate a^2 + (1 - a)^2"
    class_text = "expected hit rate p a + (1 - p)(1 - a), p the call up-share, a the outcome up-share"
    class_rate, same_rate = _random_rates(d)
    rows += [
        ("8d", "class-matched random hit rate", p.n_rows, class_rate, None, None, class_text, "descriptive"),
        ("8d", "same-rate random hit rate", p.n_rows, same_rate, None, None, same_text, "descriptive"),
    ]
    rows += [("4", key, value, None, None, None, "count", "descriptive") for key, value in f.counts.items()]
    rows += [
        ("4", "small_blocks", p.small_blocks, None, None, None, "count", "descriptive"),
        ("4", "blocks_after_merging", p.blocks, None, None, None, "count", "descriptive"),
    ]
    if f.gate is not None:
        rows += _gate_contract_rows(f.gate)
    return rows


BOOT_DRAWS = ScoringConfig().n_boot
GATE_STATES = ("confirms", "opposes", "abstains")


def _band(q: float) -> str:
    if not np.isfinite(q):
        return "missing"
    return "up" if q >= GATE_UP else "down" if q <= GATE_DOWN else "between"


def gate_frame(frame: pd.DataFrame, store: pd.DataFrame) -> tuple[pd.DataFrame, list[tuple[str, str, int]]]:
    """Scored rows that carry a gate output, with the gate state against the call (rows 9 to 11), and the count
    of every scored row by ml_direction and probability band taken before that selection."""
    keys = store.loc[:, ["ticker", "brief_date", *GATE_COLUMNS]].itertuples(index=False)
    lookup = {(str(t), pd.Timestamp(b).date()): (d, q) for t, b, d, q in keys}
    found = [lookup[(t, b)] for t, b in zip(frame["ticker"], frame["brief_date"], strict=True)]
    g = frame.assign(direction=[x[0] for x in found], prob=pd.to_numeric([x[1] for x in found], errors="coerce"))
    labels = ["none" if pd.isna(d) else str(d) for d in g["direction"]]
    bands = [_band(q) for q in g["prob"].to_numpy(dtype=float)]
    tally = sorted((d, b, n) for (d, b), n in Counter(zip(labels, bands, strict=True)).items())
    g = g[g["direction"].notna() & np.isfinite(g["prob"].to_numpy(dtype=float))].reset_index(drop=True)
    up, down, call_up = g["prob"] >= GATE_UP, g["prob"] <= GATE_DOWN, g["pred_up"]
    confirms, opposes = (call_up & up) | (~call_up & down), (call_up & down) | (~call_up & up)
    g["state"] = np.where(confirms, "confirms", np.where(opposes, "opposes", "abstains"))
    g["correct"] = g["pred_up"] == g["actual_up"]
    return g, tally


def _hit(g: pd.DataFrame) -> float | None:
    return float(g["correct"].mean()) if len(g) else None


def _brier(g: pd.DataFrame) -> float | None:
    return float(((g["prob"] - g["actual_up"]) ** 2).mean()) if len(g) else None


def _log_loss(g: pd.DataFrame) -> float | None:
    q = g["prob"].clip(1e-15, 1 - 1e-15).to_numpy(dtype=float)
    y = g["actual_up"].to_numpy(dtype=float)
    return float(-(y * np.log(q) + (1 - y) * np.log(1 - q)).mean()) if len(g) else None


def _brier_skill(g: pd.DataFrame) -> float | None:
    a = float(g["actual_up"].mean()) if len(g) else 0.0
    base, own = a * (1 - a), _brier(g)
    return None if base == 0.0 or own is None else 1 - own / base


def _auc(g: pd.DataFrame) -> float | None:
    y = g["actual_up"].to_numpy(dtype=bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return None
    ranks = g["prob"].rank().to_numpy(dtype=float)
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _augrc(g: pd.DataFrame) -> tuple[float, float] | None:
    """Area under the generalised risk-coverage curve and its expectation under random abstention."""
    if not len(g):
        return None
    order = np.argsort(-np.abs(g["prob"].to_numpy(dtype=float) - 0.5), kind="stable")
    err = (~g["correct"].to_numpy(dtype=bool)[order]).astype(float)
    n = err.size
    return float((np.cumsum(err) / n).mean()), float(err.mean() * (n + 1) / (2 * n))


def _augrc_gain(g: pd.DataFrame) -> float | None:
    pair = _augrc(g)
    return None if pair is None else pair[1] - pair[0]


def _interval(
    g: pd.DataFrame, block: np.ndarray, stat: Callable[[pd.DataFrame], float | None]
) -> tuple[float | None, float | None, str]:
    ids = np.unique(block)
    if ids.size < MIN_BOOT_BLOCKS:
        return None, None, f"interval empty, k={ids.size}, fewer than {MIN_BOOT_BLOCKS} blocks"
    rng = np.random.default_rng(ScoringConfig().seed)
    groups = [np.flatnonzero(block == i) for i in ids]
    draws = []
    for _ in range(BOOT_DRAWS):
        pick = rng.integers(0, len(groups), len(groups))
        value = stat(g.iloc[np.concatenate([groups[i] for i in pick])])
        if value is not None:
            draws.append(value)
    if not draws:
        return None, None, f"interval empty, k={ids.size}, no defined draw"
    low, high = np.percentile(draws, [2.5, 97.5])
    return float(low), float(high), f"percentile block bootstrap {len(draws)} draws, k={ids.size}"


def _state_gain(state: str) -> Callable[[pd.DataFrame], float | None]:
    def gain(g: pd.DataFrame) -> float | None:
        part, call = _hit(g[g["state"] == state]), _hit(g)
        return None if part is None or call is None else part - call

    return gain


def _gate_contract_rows(g: pd.DataFrame) -> list[tuple[object, ...]]:
    if g.empty:
        none = "runner code; no scored row has a gate output"
        return [
            (r, m, 0, None, None, None, none, "descriptive")
            for r, m in (("9", "gate value"), ("10", "gate predictions"), ("11", "risk-coverage"))
        ]
    block = merge_small_blocks(assign_blocks(g["brief_date"], ScoringConfig()))[0]
    out: list[tuple[object, ...]] = []

    def add(row: str, metric: str, n: int, stat: Callable[[pd.DataFrame], float | None], note: str) -> None:
        low, high, how = _interval(g, block, stat)
        out.append((row, metric, n, stat(g), low, high, f"runner code; {note}; {how}", "descriptive"))

    thresholds = (
        f"gate up at or above {GATE_UP}, down at or below {GATE_DOWN} on ml_prob_up_raw; "
        f"call alone {_f(_hit(g))} over all {len(g)} rows with a gate output"
    )
    for state in GATE_STATES:
        add(
            "9",
            f"hit rate when gate {state}, minus call alone",
            int((g["state"] == state).sum()),
            _state_gain(state),
            thresholds,
        )
    n = len(g)
    add("10", "Brier score", n, _brier, "forecast ml_prob_up_raw of an up outcome")
    add("10", "log loss", n, _log_loss, "probabilities clipped at 1e-15")
    add("10", "Brier skill against the base rate", n, _brier_skill, "base-rate forecast is the fold's up-share")
    add("10", "ROC-AUC", n, _auc, "rank statistic, ties at mean rank")
    for k in range(10):
        top = (g["prob"] < (k + 1) / 10) if k < 9 else (g["prob"] <= 1.0)
        part = g[(g["prob"] >= k / 10) & top]
        if len(part):
            note = f"runner code; observed up-rate, forecasts from {k / 10:.1f}, mean forecast {_f(float(part['prob'].mean()))}"
            out.append(
                (
                    "10",
                    f"reliability bin {k}",
                    len(part),
                    float(part["actual_up"].mean()),
                    None,
                    None,
                    note,
                    "descriptive",
                )
            )
    observed, random = _augrc(g) or (None, None)
    note = "runner code; confidence |ml_prob_up_raw - 0.5|, risk is call error"
    out.append(("11", "AUGRC", n, observed, None, None, note, "descriptive"))
    out.append(
        (
            "11",
            "AUGRC under random abstention",
            n,
            random,
            None,
            None,
            "runner code; error rate x (n + 1) / (2 n)",
            "descriptive",
        )
    )
    add("11", "AUGRC gain over random abstention", n, _augrc_gain, "random minus observed, above zero is better")
    return out


def _gate_value(g: pd.DataFrame) -> bytes:
    rows = [("call_alone", len(g), int(g["correct"].sum()))]
    rows += [(s, int((g["state"] == s).sum()), int(g["correct"][g["state"] == s].sum())) for s in GATE_STATES]
    return _csv(("gate_state", "n_rows", "n_correct"), rows)


def _risk_coverage(g: pd.DataFrame) -> bytes:
    rows: list[tuple[object, ...]] = []
    if len(g):
        order = np.argsort(-np.abs(g["prob"].to_numpy(dtype=float) - 0.5), kind="stable")
        ok = g["correct"].to_numpy(dtype=bool)[order]
        for tenth in range(1, 11):
            k = -(-len(g) * tenth // 10)
            rows.append((f"{tenth / 10:.1f}", k, int(ok[:k].sum())))
    return _csv(("coverage_bin", "n_rows", "n_correct"), rows)


CONTRACT_HEADER = ("row", "metric", "n", "estimate", "interval_low", "interval_high", "method", "label")


def _baselines(f: Fold) -> list[tuple[object, ...]]:
    d, n = f.results[20].descriptive, f.results[20].n_rows
    hits = round(d.hit_rate * n)
    out: list[tuple[object, ...]] = [
        ("call", n, hits),
        ("always_up", n, d.n_actual_up),
        ("always_down", n, n - d.n_actual_up),
    ]
    for label, name in (("momentum", "bench_momentum_up"), ("base_rate", "bench_baserate_up")):
        count, correct, _ = _bench(f.frame, name)
        out.append((label, count, correct))
    class_rate, same_rate = _random_rates(d)
    out += [("same_rate_random", n, n * same_rate), ("class_matched_random", n, n * class_rate)]
    return out


def _edges(f: Fold) -> list[tuple[object, ...]]:
    out: list[tuple[object, ...]] = []
    for b in f.bounds:
        out.append((b.design_effect, "row 1 against 0", b.row1_mean, b.row1_lower, b.row1_upper, b.row1_upper, None))
        out.append(
            (b.design_effect, "row 2 against 0.50", b.hit_rate, b.hit_lower, b.hit_upper, b.hit_upper - 0.5, b.power)
        )
    return out


EDGE_HEADER = (
    "design_effect",
    "comparison",
    "estimate",
    "interval_low",
    "interval_high",
    "largest_edge_excluded",
    "power_at_0_55",
)


def _design_effect(f: Fold) -> bytes:
    p = f.results[20]
    return _csv(
        ("design_effect_estimate", "interval_low", "interval_high", "n_blocks"),
        [(_design_cell(p.blocks, p.design_effect)[0], None, None, p.blocks)],
    )


def _sensitivity(f: Fold) -> bytes:
    rows = [
        (
            L,
            r.blocks,
            r.small_blocks,
            r.pt.status,
            r.pt.estimate,
            r.pt.p_value,
            r.hit.status,
            r.hit.estimate,
            r.hit.p_value,
            r.ci_status,
            r.ci_lower,
            r.ci_upper,
            r.design_effect,
        )
        for L, r in sorted(f.results.items(), reverse=True)
    ]
    header = (
        "block_length",
        "blocks",
        "small_blocks",
        "row1_status",
        "row1_estimate",
        "row1_p",
        "row2_status",
        "row2_estimate",
        "row2_p",
        "ci_status",
        "ci_lower",
        "ci_upper",
        "design_effect",
    )
    return _csv(header, rows)


def tables(folds: dict[str, Fold]) -> dict[str, bytes]:
    """File name to bytes: the M9 fold's public files, the development design effect, and private files."""
    out: dict[str, bytes] = {}
    m9, dev = folds["m9"], folds["development"]
    out["eval_contract_rows.csv"] = _csv(CONTRACT_HEADER, _contract_rows(m9))
    out["eval_baselines.csv"] = _csv(("baseline", "n_rows", "n_correct"), _baselines(m9))
    out["eval_edge_bounds.csv"] = _csv(EDGE_HEADER, _edges(m9))
    out["eval_design_effect.csv"] = _design_effect(dev)
    for prefix, fold in (("eval_", m9), ("private_dev_", dev)):
        if fold.gate is not None:
            out[f"{prefix}gate_value.csv"] = _gate_value(fold.gate)
            out[f"{prefix}risk_coverage.csv"] = _risk_coverage(fold.gate)
    out["private_dev_contract_rows.csv"] = _csv(CONTRACT_HEADER, _contract_rows(dev))
    out["private_dev_baselines.csv"] = _csv(("baseline", "n_rows", "n_correct"), _baselines(dev))
    out["private_dev_edge_bounds.csv"] = _csv(EDGE_HEADER, _edges(dev))
    out["private_m9_design_effect.csv"] = _design_effect(m9)
    for name, fold in (("dev", dev), ("m9", m9)):
        out[f"private_{name}_gate_direction.csv"] = _csv(("ml_direction", "band", "n_rows"), fold.direction_counts)
        out[f"private_{name}_sensitivity.csv"] = _sensitivity(fold)
        loo = fold.results[20].descriptive.leave_one_block_out
        out[f"private_{name}_leave_one_block_out.csv"] = _csv(("block_position", "estimate"), list(enumerate(loo)))
    out["SKIPPED.txt"] = SKIPPED.encode("utf-8")
    return out


def provenance(stamp: str, reason: str | None) -> bytes:
    pairs = [
        ("utc_stamp", stamp),
        ("rerun_reason", reason or "none"),
        ("contract_sha256", CONTRACT_SHA256),
        ("runner_sha256", sha256_bytes(Path(__file__).read_bytes())),
        ("commit", git_head()),
        ("boundary", repr(BOUNDARY)),
        ("config", repr(ScoringConfig())),
        ("config_sha256", sha256_bytes(repr(ScoringConfig()).encode("utf-8"))),
        ("model_id_and_prompt_hash", "not recorded in the store"),
        ("python", platform.python_version()),
        *((f"{name}_sha256", sha256_file(FREEZE_DIR / name)) for name in (DB_NAME, MANIFEST_NAME, PRICES_NAME)),
        *((f"{rel}_sha256", sha256_file(ROOT / rel)) for rel in SCORING_FILES),
        *((name, installed_version(name)) for name in LIBRARIES),
    ]
    return "".join(f"{k} {v}\n" for k, v in pairs).encode("utf-8")


def write_sums(folder: Path) -> str:
    names = sorted(p.name for p in folder.iterdir())
    body = "".join(f"{sha256_file(folder / n)}  {n}\n" for n in names).encode("utf-8")
    (folder / "SHA256SUMS").write_bytes(body)
    return sha256_bytes(body)


def _force_remove(function: Callable[[str], object], path: str, _exc: BaseException) -> None:
    os.chmod(path, stat.S_IWRITE)
    function(path)


def _execute(stamp: str, reason: str | None) -> int:
    final, tmp = RUNS_DIR / f"eval-{stamp}", RUNS_DIR / f"eval-{stamp}.tmp"
    store = read_store(FREEZE_DIR / DB_NAME)
    prices = pd.read_csv(FREEZE_DIR / PRICES_NAME)
    folds: dict[str, Fold] = {}
    for name in FOLDS:
        frame, counts = build_frame(store, prices, BOUNDARY, name)
        gate, direction_counts = gate_frame(frame, store)
        folds[name] = Fold(frame, counts, score_with_sensitivity(frame), bound_template(frame), gate, direction_counts)
    files = tables(folds)
    files["private_provenance.txt"] = provenance(stamp, reason)
    tmp.mkdir()
    try:
        for name, data in files.items():
            (tmp / name).write_bytes(data)
        digest = write_sums(tmp)
        for path in tmp.iterdir():
            path.chmod(stat.S_IREAD)
        tmp.rename(final)
    except BaseException:
        shutil.rmtree(tmp, onexc=_force_remove)
        raise
    print(f"OUTPUT {final}")
    print(f"SHA256SUMS sha256 {digest}")
    return 0


def run(confirm: str | None, reason: str | None) -> int:
    if confirm != CONFIRM:
        print(f'REFUSED: pass --confirm "{CONFIRM}"')
        return 2
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    try:
        os.close(os.open(RUNS_DIR / "eval-run.lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError:
        print(
            "REFUSED: another run holds notes/runs/eval-run.lock; after a hard kill with no run alive, delete it by hand"
        )
        return 2
    try:
        access = RUNS_DIR / "eval-access.log"
        if access.exists() and "\topened" in access.read_text(encoding="utf-8") and not reason:
            print("REFUSED: the M9 fold was opened before; give --rerun-reason and both logs are kept")
            return 2
        stamp = utc_stamp()
        failures = verify(RUNS_DIR / f"eval-verify-{stamp}.log")
        if failures:
            print("STOP, no row opened. Failed: " + "; ".join(failures))
            return 1
        line = f"{datetime.now(UTC).isoformat(timespec='seconds')}\tM9\topened"
        if reason:
            line += "\treason=" + " ".join(reason.split())
        with access.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        return _execute(stamp, reason)
    finally:
        (RUNS_DIR / "eval-run.lock").unlink(missing_ok=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="verb", required=True)
    sub.add_parser("verify")
    runner = sub.add_parser("run")
    runner.add_argument("--confirm")
    runner.add_argument("--rerun-reason")
    args = parser.parse_args(argv)
    try:
        if args.verb == "verify":
            RUNS_DIR.mkdir(parents=True, exist_ok=True)
            failures = verify(RUNS_DIR / f"eval-verify-{utc_stamp()}.log")
            print("VERIFY FAIL: " + "; ".join(failures) if failures else "VERIFY PASS")
            return 1 if failures else 0
        return run(args.confirm, args.rerun_reason)
    except Exception as exc:
        print(f"FAIL {type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
