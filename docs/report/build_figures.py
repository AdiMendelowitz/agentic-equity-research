"""Regenerate the report figures from the aggregates in docs/data as deterministic SVG files."""

from __future__ import annotations

import argparse
import csv
import functools
import hashlib
import html
import io
import json
import math
import re
import statistics
import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import NoReturn, TypeVar

import matplotlib
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyBboxPatch, Patch
from matplotlib.ticker import FuncFormatter
from scipy.stats import t as student_t
from sklearn.model_selection import TimeSeriesSplit

T = TypeVar("T")

matplotlib.use("Agg")
# The settings every figure is drawn and saved under. They are applied only inside _themed, so importing or running
# this module leaves matplotlib's global settings as they were; the bench figures, drawn later in the same process by
# docs/report/reproduce.py, depend on that.
_RC: dict[str, object] = dict(
    {
        "svg.hashsalt": "build_figures-v1",
        "svg.fonttype": "none",
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    }
)

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "docs" / "data"
DEFAULT_OUT = ROOT / "docs" / "img"
sys.path.insert(0, str(ROOT / "src"))

from aer.demo.prereg_v3 import ALPHA, DELTA, SIGNALS  # noqa: E402
from aer.ml.constants import (  # noqa: E402
    CV_F1_MEAN_MINIMUM,
    CV_TEST_SIZE_BARS,
    MIN_TRAINING_BARS,
    N_CV_SPLITS,
    PURGE_GAP_BARS,
)
from aer.ml.models import _split_cv_holdout  # noqa: E402

# Colour roles for the two GitHub themes. "blue" is cyan (deterministic steps, training rows), "orange" is violet
# (agents, validation folds), "purple" is emerald (the ML gate, the strongest signal) and "green" is amber (the paid
# route, the holdout block); "pink" is the LLM synthesis step, "ruby" is misses and "No" only, "grey" is every
# baseline, "dark" and "vermillion" are the ink, and "gap" is the neutral purge gap. "card", "edge", "band" and "on"
# are the figure ground, its border, the pre-registered margin and the label colour on a fill.
PALETTES = {
    "light": {
        "blue": "#2E6F8E",
        "orange": "#6A4BA8",
        "purple": "#1F7258",
        "green": "#93602A",
        "pink": "#9B3F73",
        "ruby": "#9A3346",
        "vermillion": "#1F242B",
        "grey": "#5D6673",
        "dark": "#1F242B",
        "muted": "#4B5B6B",
        "card": "#F6F7F8",
        "edge": "#E3E6EA",
        "band": "#E6E4EE",
        "on": "#FAFAF7",
        "gap": "#D9DCE1",
    },
    "dark": {
        "blue": "#5FB0C9",
        "orange": "#a894d8",
        "purple": "#5BB894",
        "green": "#D1A15C",
        "pink": "#D483AE",
        "ruby": "#D57585",
        "vermillion": "#E3E7EC",
        "grey": "#9AA3AE",
        "dark": "#E3E7EC",
        "muted": "#9AA4B1",
        "card": "#161B22",
        "edge": "#2A313B",
        "band": "#252C40",
        "on": "#10141F",
        "gap": "#444C56",
    },
}
PALETTE = dict(PALETTES["light"])
DARK_SUFFIX = ".dark.svg"


def _themed(build: Callable[..., T]) -> Callable[..., T]:
    """Run `build` with the module's settings in force, restoring matplotlib's global settings afterwards."""

    @functools.wraps(build)
    def run(*args: object, **kwargs: object) -> T:
        with matplotlib.rc_context(_RC):
            return build(*args, **kwargs)

    return run


def apply_theme(name: str) -> None:
    """Switch the palette and the matplotlib text, axis and background colours; the dark theme is transparent."""
    PALETTE.update(PALETTES[name])
    ink, muted = PALETTE["dark"], PALETTE["grey"]
    ground = "none" if name == "dark" else "#FFFFFF"
    _RC.update(
        {
            "text.color": ink,
            "axes.labelcolor": ink,
            "axes.titlecolor": ink,
            "axes.edgecolor": muted,
            "xtick.color": muted,
            "ytick.color": muted,
            "xtick.labelcolor": ink,
            "ytick.labelcolor": ink,
            "grid.color": muted,
            "legend.labelcolor": ink,
            "figure.facecolor": ground,
            "axes.facecolor": ground,
            "savefig.facecolor": ground,
            "savefig.edgecolor": "none",
        }
    )


def dark_name(name: str) -> str:
    return name.removesuffix(".svg") + DARK_SUFFIX


apply_theme("light")
MIN_N = 10
Z95 = 1.959963984540054
FOOTER = "Whole-sample aggregates; no ticker, week or date dimension is published."

HEADERS: dict[str, tuple[str, ...]] = {
    "eval_calibration.csv": ("conviction_bin", "n_resolved", "n_correct"),
    "eval_recommendation.csv": ("recommendation", "n_rows", "n_resolved", "n_synth_correct"),
    "eval_ml_gate.csv": ("cv_f1_bin", "n_rows", "n_skipped", "n_ml_resolved", "n_ml_correct"),
    "eval_backtest_sharpe.csv": ("sharpe_bin", "n_rows"),
    "run_history.csv": ("run_date", "outcome", "exit_code"),
    "detection_curve.csv": (
        "signal",
        "seed",
        "gate_predicted",
        "gate_reason",
        "cv_f1_mean",
        "cv_f1_std",
        "model_balanced_accuracy",
        "oracle_balanced_accuracy",
        "majority_accuracy",
        "label_base_rate",
        "n_oos",
    ),
    "detection_curve_v3.csv": (
        "signal",
        "seed",
        "gate_passed",
        "model_used",
        "cv_f1_mean",
        "cv_f1_std",
        "model_balanced_accuracy",
        "oracle_balanced_accuracy",
        "holdout_brier_ensemble",
        "majority_accuracy",
        "label_base_rate",
        "n_oos",
    ),
}
LLM_KEYS = ("provider", "model", "calls", "in_tokens", "out_tokens")


class FigureDataError(ValueError):
    """A data file is missing or does not have the shape the figures assume."""


def fail(message: str) -> NoReturn:
    raise FigureDataError(f"build_figures: {message}")


def read_rows(name: str) -> list[dict[str, str]]:
    path = DATA_DIR / name
    if not path.is_file():
        fail(f"missing data file {path.relative_to(ROOT).as_posix()}")
    reader = csv.DictReader(path.read_text(encoding="utf-8").splitlines())
    header = tuple(reader.fieldnames or ())
    if header != HEADERS[name]:
        fail(f"unexpected header in {name}: expected {','.join(HEADERS[name])}, found {','.join(header)}")
    return list(reader)


def read_llm_models() -> tuple[int, list[dict[str, object]]]:
    path = DATA_DIR / "llm_usage.jsonl"
    if not path.is_file():
        fail(f"missing data file {path.relative_to(ROOT).as_posix()}")
    runs = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    models: list[dict[str, object]] = []
    for run in runs:
        for entry in run.get("by_model", []):
            missing = [key for key in LLM_KEYS if key not in entry]
            if missing:
                fail(f"llm_usage.jsonl entry lacks keys {','.join(missing)}")
            models.append(entry)
    return len(runs), models


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    if n <= 0 or not 0 <= k <= n:
        raise ValueError(f"need 0 <= k <= n and n > 0, got k={k}, n={n}")
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def bin_midpoint(label: str) -> float | None:
    match = re.fullmatch(r"\s*(-?\d+(?:\.\d+)?)\s*[-:]\s*(-?\d+(?:\.\d+)?)\s*", label)
    return (float(match.group(1)) + float(match.group(2))) / 2 if match else None


def bin_key(label: str) -> float:
    mid = bin_midpoint(label)
    return mid if mid is not None else float(label)


def ordered_bins(labels: list[str]) -> list[str]:
    if len(set(labels)) != len(labels):
        fail(f"duplicate bin label in {','.join(labels)}")
    try:
        return sorted(labels, key=bin_key)
    except ValueError:
        fail(f"unparseable bin label in {','.join(labels)}")


def sorted_by_bin(rows: list[dict[str, str]], column: str) -> list[dict[str, str]]:
    lookup = {r[column]: r for r in rows}
    return [lookup[label] for label in ordered_bins([r[column] for r in rows])]


def sharpe_rows() -> list[dict[str, str]]:
    return sorted_by_bin(read_rows("eval_backtest_sharpe.csv"), "sharpe_bin")


def sharpe_bin_order() -> list[str]:
    return [r["sharpe_bin"] for r in sharpe_rows()]


def add_footer(fig: Figure, extra: str | None = None) -> None:
    fig.text(0.01, 0.012, FOOTER, fontsize=9, color=PALETTE["dark"])
    if extra:
        fig.text(0.01, 0.04, extra, fontsize=9, color=PALETTE["dark"])


def add_legend(fig: Figure, handles: list[Artist], ncol: int = 2, y: float = 0.045) -> None:
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, y), ncol=ncol, fontsize=9, frameon=False)


def rate_handles() -> list[Line2D]:
    return [
        Line2D([], [], marker="o", color=PALETTE["blue"], linestyle="none", label=f"n >= {MIN_N}"),
        Line2D(
            [],
            [],
            marker="o",
            color=PALETTE["grey"],
            markerfacecolor="none",
            linestyle="none",
            label=f"n < {MIN_N} (hollow, grey: interpret with caution)",
        ),
    ]


def count_handle() -> Patch:
    return Patch(
        facecolor="none", edgecolor=PALETTE["grey"], linewidth=1.4, label=f"fewer than {MIN_N} rows in the bin"
    )


def draw_rates(ax: Axes, xs: list[float], ks: list[int], ns: list[int]) -> None:
    for x, k, n in zip(xs, ks, ns, strict=True):
        if n == 0:
            continue
        lo, hi = wilson(k, n)
        p = k / n
        colour = PALETTE["grey"] if n < MIN_N else PALETTE["blue"]
        ax.errorbar(x, p, yerr=[[p - lo], [hi - p]], fmt="none", ecolor=colour, elinewidth=1.4, capsize=4)
        ax.scatter(
            [x],
            [p],
            s=60,
            facecolors="none" if n < MIN_N else colour,
            edgecolors=colour,
            linewidths=1.6,
            zorder=3,
        )
        ax.annotate(f"n={n}", (x, hi), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=9)


def reference_line(ax: Axes) -> Line2D:
    (line,) = ax.plot([], [], color=PALETTE["dark"], linestyle="--", linewidth=1, label="0.5 reference")
    ax.axhline(0.5, color=PALETTE["dark"], linestyle="--", linewidth=1)
    return line


@_themed
def fig_recommendation() -> Figure:
    rows = sorted(read_rows("eval_recommendation.csv"), key=lambda r: r["recommendation"])
    labels = [r["recommendation"] for r in rows]
    ns = [int(r["n_resolved"]) for r in rows]
    ks = [int(r["n_synth_correct"]) for r in rows]
    xs = [float(i) for i in range(len(labels))]
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    handles = [reference_line(ax)]
    ax.set_xticks(xs, labels)
    draw_rates(ax, xs, ks, ns)
    for x, n_rows, n in zip(xs, (int(r["n_rows"]) for r in rows), ns, strict=True):
        if n == 0:
            ax.text(x, 0.05, f"no resolved rows\n(n_rows={n_rows})", ha="center", fontsize=9, color=PALETTE["grey"])
    ax.set_ylim(0, 1.12)
    ax.set_xlabel("Recommendation")
    ax.set_ylabel("Hit rate (resolved rows)")
    ax.set_title(f"Hit rate by recommendation with 95% Wilson intervals (n={sum(ns)} resolved)", fontsize=11)
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    add_legend(fig, handles + rate_handles())
    add_footer(fig)
    return fig


@_themed
def fig_ml_gate() -> Figure:
    rows = sorted_by_bin(read_rows("eval_ml_gate.csv"), "cv_f1_bin")
    labels = [r["cv_f1_bin"] for r in rows]
    n_rows = [int(r["n_rows"]) for r in rows]
    skipped = [int(r["n_skipped"]) for r in rows]
    n_ml = [int(r["n_ml_resolved"]) for r in rows]
    k_ml = [int(r["n_ml_correct"]) for r in rows]
    xs = [float(i) for i in range(len(labels))]
    fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(7.2, 6))
    for x, s, n in zip(xs, skipped, n_rows, strict=True):
        small = n < MIN_N
        colour = PALETTE["grey"] if small else PALETTE["orange"]
        top.bar(x, s / n, width=0.6, facecolor="none" if small else colour, edgecolor=colour, linewidth=1.4)
        top.annotate(f"n={n}", (x, s / n), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=9)
    top.set_ylim(0, 1.12)
    top.set_ylabel("Share abstained")
    top.set_title("(a) Rows on which the gate abstained", loc="left", fontsize=10)
    handles = [reference_line(bottom)]
    draw_rates(bottom, xs, k_ml, n_ml)
    bottom.set_xticks(xs, labels)
    bottom.set_ylim(0, 1.12)
    bottom.set_xlabel("Cross-validated F1 bin (as labelled in the data)")
    bottom.set_ylabel("Accuracy")
    bottom.set_title("(b) Accuracy where the gate predicted, 95% Wilson intervals", loc="left", fontsize=10)
    n_predicted = sum(n - s for n, s in zip(n_rows, skipped, strict=True))
    fig.suptitle(
        f"ML gate by cross-validated F1 bin ({sum(n_rows):,} rows, {n_predicted} predictions, {sum(n_ml)} resolved)",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0.17, 1, 0.97))
    add_legend(fig, handles + rate_handles() + [count_handle()])
    add_footer(fig)
    return fig


@_themed
def fig_sharpe() -> Figure:
    rows = sharpe_rows()
    labels = [r["sharpe_bin"] for r in rows]
    ns = [int(r["n_rows"]) for r in rows]
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    for i, n in enumerate(ns):
        small = n < MIN_N
        colour = PALETTE["grey"] if small else PALETTE["blue"]
        ax.bar(i, n, width=0.6, facecolor="none" if small else colour, edgecolor=colour, linewidth=1.4)
        ax.annotate(f"n={n}", (i, n), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=9)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_ylim(0, max(ns) * 1.12)
    ax.set_xlabel("Sharpe-ratio bin (as labelled in the data)")
    ax.set_ylabel("Rows (count)")
    ax.set_title(f"Rows per backtest Sharpe-ratio bin (n={sum(ns)} rows)", fontsize=11)
    fig.tight_layout(rect=(0, 0.15, 1, 1))
    add_legend(fig, [count_handle()], ncol=1, y=0.075)
    add_footer(fig, "Counts of rows per bin only; no trading result is implied.")
    return fig


@_themed
def fig_runs() -> Figure:
    rows = sorted(read_rows("run_history.csv"), key=lambda r: r["run_date"])
    dates = [date.fromisoformat(r["run_date"]) for r in rows]
    states = [
        0 if r["outcome"] == "complete" and r["exit_code"].strip() == "0" else 1 if r["outcome"] == "complete" else 2
        for r in rows
    ]
    spec = (
        (2, "complete, exit code 0", PALETTE["blue"], "o"),
        # square, not diamond: a rotated marker path prints -0 or 0 depending on the platform maths library
        (1, "complete, non-zero exit code", PALETTE["ruby"], "s"),
        (0, "no end line logged", PALETTE["vermillion"], "X"),
    )
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    for y, name, colour, marker in spec:
        state = 2 - y
        xs = [d for d, st in zip(dates, states, strict=True) if st == state]
        ax.scatter(xs, [y] * len(xs), s=60, color=colour, marker=marker, label=f"{name} (n={len(xs)})")
    ax.set_yticks([2, 1, 0], [name for _, name, _, _ in spec])
    ax.set_ylim(-0.6, 2.6)
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b %Y"))
    ax.tick_params(axis="x", rotation=45)
    plt.setp(ax.get_xticklabels(), ha="right")
    ax.set_xlabel("Scheduled run date (day)")
    ax.set_ylabel("Run outcome")
    n_ok = states.count(0)
    ax.set_title(
        f"Scheduled runs: {n_ok} of {len(rows)} ({100 * n_ok / len(rows):.0f}%) completed with exit code 0", fontsize=11
    )
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    handles, _ = ax.get_legend_handles_labels()
    add_legend(fig, list(handles), ncol=3, y=0.01)
    return fig


@_themed
def fig_llm() -> Figure:
    n_runs, entries = read_llm_models()
    totals: dict[str, list[int]] = {}
    for e in entries:
        key = f"{e['provider']}: {e['model']}"
        acc = totals.setdefault(key, [0, 0, 0])
        acc[0] += int(str(e["calls"]))
        acc[1] += int(str(e["in_tokens"]))
        acc[2] += int(str(e["out_tokens"]))
    names = sorted(totals, key=lambda k: (-totals[k][0], k))
    ys = list(range(len(names)))[::-1]
    fig, (left, right) = plt.subplots(1, 2, sharey=True, figsize=(9.4, 3.9))
    left.barh(ys, [totals[k][0] for k in names], color=PALETTE["blue"])
    right.barh(ys, [totals[k][1] for k in names], color=PALETTE["orange"], label="input tokens")
    right.barh(
        ys,
        [totals[k][2] for k in names],
        left=[totals[k][1] for k in names],
        color=PALETTE["purple"],
        label="output tokens",
    )
    for y, k in zip(ys, names, strict=True):
        left.annotate(
            f"{totals[k][0]:,}", (totals[k][0], y), xytext=(4, 0), textcoords="offset points", va="center", fontsize=9
        )
        end = totals[k][1] + totals[k][2]
        right.annotate(f"{end:,}", (end, y), xytext=(4, 0), textcoords="offset points", va="center", fontsize=9)
    left.set_yticks(ys, names)
    thousands = FuncFormatter(lambda v, _: f"{v:,.0f}")
    millions = FuncFormatter(lambda v, _: f"{v / 1e6:.0f}M")
    for ax, label, fmt in ((left, "Model calls (count)", thousands), (right, "Tokens (millions)", millions)):
        ax.xaxis.set_major_formatter(fmt)
        ax.set_xlabel(label)
        ax.margins(x=0.3)
    left.set_ylabel("Provider and model")
    left.set_title("(a) Calls", loc="left", fontsize=10)
    right.set_title("(b) Tokens", loc="left", fontsize=10)
    fig.suptitle(f"LLM usage by provider and model, summed over {n_runs} logged runs", fontsize=11)
    fig.tight_layout(rect=(0, 0.14, 1, 0.97))
    handles, _ = right.get_legend_handles_labels()
    add_legend(fig, list(handles), ncol=2, y=0.045)
    fig.text(0.01, 0.012, "Grouping: provider and model; counts as logged per run.", fontsize=9, color=PALETTE["dark"])
    return fig


@_themed
def fig_detection() -> Figure:
    rows = read_rows("detection_curve.csv")
    signals = sorted({float(r["signal"]) for r in rows})
    seeds = len({r["seed"] for r in rows})
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    # A constant majority-class prediction has balanced accuracy 0.50, so the 0.5 line is that baseline; the raw
    # majority accuracy in the data is a different metric and is not drawn on this axis.
    reference = reference_line(ax)
    reference.set_label("0.50, chance and majority-class balanced accuracy")
    handles = [reference]
    oracle_means: list[float] = []
    for x in signals:
        group = [r for r in rows if float(r["signal"]) == x]
        accs = [float(r["model_balanced_accuracy"]) for r in group if r["model_balanced_accuracy"]]
        oracle = [float(r["oracle_balanced_accuracy"]) for r in group if r["oracle_balanced_accuracy"]]
        predicted = sum(1 for r in group if r["gate_predicted"] == "True")
        mean = sum(accs) / len(accs) if accs else math.nan
        sd = math.sqrt(sum((a - mean) ** 2 for a in accs) / (len(accs) - 1)) if len(accs) > 1 else 0.0
        half = Z95 * sd / math.sqrt(len(accs)) if accs else 0.0
        oracle_means.append(sum(oracle) / len(oracle) if oracle else math.nan)
        ax.errorbar(x, mean, yerr=half, fmt="o", color=PALETTE["blue"], capsize=4, elinewidth=1.4, zorder=3)
        ax.annotate(
            f"gate predicted {predicted}/{len(group)}",
            (x, 0.39),
            ha="center",
            va="bottom",
            fontsize=9,
            color=PALETTE["dark"],
        )
    rho2 = [18 * s * s / (5 + 21 * s * s + 2 * math.sqrt(10) * s) for s in signals]
    ceiling = [0.5 + math.asin(math.sqrt(v)) / math.pi for v in rho2]
    (oracle_line,) = ax.plot(
        signals, oracle_means, color=PALETTE["vermillion"], linewidth=1.4, linestyle="-.", label="oracle"
    )
    (ceiling_line,) = ax.plot(
        signals, ceiling, color=PALETTE["orange"], linewidth=1.4, linestyle=":", label="analytic ceiling"
    )
    ax.set_ylim(0.38, 0.85)
    ax.set_xlim(signals[0] - 0.09, signals[-1] + 0.09)
    ax.set_xlabel("Injected signal strength")
    ax.set_ylabel("Balanced accuracy (out of sample)")
    ax.set_title(
        f"Control v2 signal detection, 95% normal interval ({seeds} seeds, {len(rows)} cells)",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    mean_handle = Line2D(
        [], [], marker="o", color=PALETTE["blue"], linestyle="none", label="model, 95% normal interval (1.96)"
    )
    add_legend(fig, handles + [oracle_line, ceiling_line, mean_handle], ncol=2)
    note = "Synthetic data with a known injected signal; no market data."
    fig.text(0.01, 0.012, note, fontsize=9, color=PALETTE["dark"])
    return fig


def rule_baselines() -> tuple[int, int, int, int]:
    """Correct pipeline calls, correct always-down calls, correct always-up calls and resolved calls.

    The scorer counts a BUY as correct when the five-day move is up and a SELL or AVOID as correct when it is down,
    so the down moves are the incorrect BUY calls plus the correct SELL and AVOID calls.
    """
    rows = {r["recommendation"]: r for r in read_rows("eval_recommendation.csv")}
    if set(rows) != {"BUY", "SELL", "AVOID", "HOLD"}:
        fail(f"unexpected recommendations in eval_recommendation.csv: {','.join(sorted(rows))}")
    if int(rows["HOLD"]["n_resolved"]):
        fail("HOLD rows are resolved; the rule baselines assume none are")
    resolved = sum(int(r["n_resolved"]) for r in rows.values())
    correct = sum(int(r["n_synth_correct"]) for r in rows.values())
    buy = rows["BUY"]
    down = int(buy["n_resolved"]) - int(buy["n_synth_correct"])
    down += sum(int(rows[k]["n_synth_correct"]) for k in ("SELL", "AVOID"))
    return correct, down, resolved - down, resolved


@dataclass(frozen=True)
class V3Point:
    signal: float
    values: tuple[float, ...]
    mean: float
    lower: float
    upper: float
    oracle: float
    gate_passed: int
    seeds: int


def v3_points() -> list[V3Point]:
    """Per-signal summary of control version 3, with the pre-registered t interval.

    The interval is mean +/- t(1 - ALPHA, n - 1) * sd / sqrt(n): at zero signal it is the equivalence interval, and
    at the other signals its lower end is the one-sided bound of the superiority test.
    """
    rows = read_rows("detection_curve_v3.csv")
    points: list[V3Point] = []
    for signal in SIGNALS:
        group = [r for r in rows if math.isclose(float(r["signal"]), signal)]
        values = tuple(float(r["model_balanced_accuracy"]) for r in group if r["model_balanced_accuracy"])
        oracle = [float(r["oracle_balanced_accuracy"]) for r in group if r["oracle_balanced_accuracy"]]
        if len(values) < 2 or not oracle:
            fail(f"detection_curve_v3.csv holds fewer than two scored seeds at signal {signal}")
        mean = statistics.fmean(values)
        half = float(student_t.ppf(1 - ALPHA, len(values) - 1)) * statistics.stdev(values) / math.sqrt(len(values))
        points.append(
            V3Point(
                signal=signal,
                values=values,
                mean=mean,
                lower=mean - half,
                upper=mean + half,
                oracle=statistics.fmean(oracle),
                gate_passed=sum(1 for r in group if r["gate_passed"] == "True"),
                seeds=len(group),
            )
        )
    return points


SIGNAL_ROLES = ("grey", "blue", "purple")


def signal_colours(count: int) -> list[str]:
    """Seed colour by strength: grey for no signal, cyan for the middle strength, emerald for the strongest."""
    return [PALETTE[SIGNAL_ROLES[min(i, len(SIGNAL_ROLES) - 1)]] for i in range(count)]


def draw_v3(ax: Axes, points: list[V3Point], compact: bool) -> list[Artist]:
    band = ax.axhspan(0.5 - DELTA, 0.5 + DELTA, color=PALETTE["band"], linewidth=0, zorder=0)
    band.set_label(f"pre-registered margin, {0.5 - DELTA:.2f} to {0.5 + DELTA:.2f}")
    reference = reference_line(ax)
    reference.set_label("0.50, chance balanced accuracy")
    xs = [p.signal for p in points]
    for p, colour in zip(points, signal_colours(len(points)), strict=True):
        # Deterministic horizontal spread for the per-seed points; no random jitter, so the build stays byte-identical.
        spread = [p.signal + ((i % 11) - 5) * 0.012 for i in range(len(p.values))]
        ax.scatter(spread, p.values, s=9 if compact else 24, color=colour, alpha=0.5, linewidths=0)
        ax.errorbar(
            p.signal,
            p.mean,
            yerr=[[p.mean - p.lower], [p.upper - p.mean]],
            fmt="o",
            color=colour,
            markersize=7 if compact else 10,
            markeredgecolor=PALETTE["card"],
            markeredgewidth=1.5,
            capsize=5,
            elinewidth=2.2,
            zorder=4,
        )
        if not compact:
            ax.annotate(
                f"{p.mean:.3f}",
                (p.signal, p.upper),
                xytext=(16, 2),
                textcoords="offset points",
                fontsize=13,
                fontweight="bold",
                color=colour,
            )
            ax.annotate(
                f"gate passed {p.gate_passed} of {p.seeds}",
                (p.signal, 0.392),
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
                color=PALETTE["on"],
                bbox={"boxstyle": "round,pad=0.35", "fc": colour, "ec": "none"},
            )
    (oracle_line,) = ax.plot(
        xs,
        [p.oracle for p in points],
        color=PALETTE["dark"],
        linewidth=2,
        linestyle=(0, (5, 3)),
        marker="D",
        markersize=6,
    )
    oracle_line.set_label("oracle on the true conditional mean")
    seeds = Line2D([], [], marker="o", color=PALETTE["grey"], alpha=0.6, linestyle="none", label="one seed")
    mean = Line2D(
        [],
        [],
        marker="o",
        color=PALETTE["blue"],
        linestyle="none",
        label=f"model mean, {100 * (1 - 2 * ALPHA):.0f}% t interval",
    )
    ax.set_xticks(xs, ["no signal" if x == 0 else f"signal {x:.1f}" for x in xs])
    ax.set_xlim(xs[0] - 0.12, xs[-1] + 0.14)
    ax.set_ylim(0.38, 0.8)
    return [mean, seeds, oracle_line, band, reference]


def card_ground(fig: Figure, eyebrow: str | None = None) -> None:
    """The outlined card behind a figure, with an optional sentence-case eyebrow over an ink rule."""
    ground = fig.add_axes((0, 0, 1, 1), zorder=-10)
    ground.axis("off")
    ground.set_xlim(0, 1)
    ground.set_ylim(0, 1)
    ground.add_patch(
        FancyBboxPatch(
            (0.003, 0.004),
            0.994,
            0.992,
            boxstyle="round,pad=0,rounding_size=0.006",
            facecolor=PALETTE["card"],
            edgecolor=PALETTE["edge"],
            linewidth=1,
        )
    )
    if eyebrow:
        height = fig.get_size_inches()[1]
        ground.plot([0.035, 0.965], [1 - 0.5 / height] * 2, color=PALETTE["dark"], linewidth=2.2)
        fig.text(0.035, 1 - 0.2 / height, eyebrow, fontsize=11, fontweight="bold", color=PALETTE["dark"], va="top")


@_themed
def fig_detection_v3() -> Figure:
    points = v3_points()
    fig = plt.figure(figsize=(9.4, 5.6))
    card_ground(fig, f"Control v3, {points[0].seeds} seeds per strength, every seed scored")
    ax = fig.add_axes((0.09, 0.2, 0.87, 0.67))
    ax.set_facecolor("none")
    handles = draw_v3(ax, points, compact=False)
    ax.set_ylabel("Balanced accuracy (out of sample)", color=PALETTE["muted"])
    add_legend(fig, handles, ncol=3, y=0.045)
    note = "Synthetic data with a known injected signal; no market data."
    fig.text(0.035, 0.012, note, fontsize=9, color=PALETTE["muted"])
    return fig


def cv_layout(n_rows: int) -> tuple[list[tuple[range, range]], range, range]:
    """Training and validation rows of each fold, the CV block and the holdout block, from the code's own splitter."""
    cv_slice, holdout_slice = _split_cv_holdout(n_rows)
    tscv = TimeSeriesSplit(n_splits=N_CV_SPLITS, gap=PURGE_GAP_BARS, test_size=CV_TEST_SIZE_BARS)
    folds = [
        (range(int(train[0]), int(train[-1]) + 1), range(int(test[0]), int(test[-1]) + 1))
        for train, test in tscv.split(np.arange(cv_slice.stop))
    ]
    return folds, range(0, cv_slice.stop), range(holdout_slice.start, n_rows)


@_themed
def fig_cv_geometry() -> Figure:
    n_rows = MIN_TRAINING_BARS
    folds, cv_block, holdout = cv_layout(n_rows)
    colours = {"train": PALETTE["blue"], "gap": PALETTE["gap"], "valid": PALETTE["orange"], "holdout": PALETTE["green"]}
    fig, ax = plt.subplots(figsize=(8.4, 3.9))
    labels: list[tuple[int, str]] = []
    for i, (train, valid) in enumerate(folds):
        y = len(folds) - i
        ax.broken_barh([(train.start, len(train))], (y - 0.32, 0.64), color=colours["train"])
        ax.broken_barh([(train.stop, valid.start - train.stop)], (y - 0.32, 0.64), color=colours["gap"])
        ax.broken_barh([(valid.start, len(valid))], (y - 0.32, 0.64), color=colours["valid"])
        labels.append((y, f"fold {i + 1}"))
    ax.broken_barh([(cv_block.start, len(cv_block))], (-0.32, 0.64), color=colours["train"], alpha=0.55)
    ax.broken_barh([(cv_block.stop, holdout.start - cv_block.stop)], (-0.32, 0.64), color=colours["gap"])
    ax.broken_barh([(holdout.start, len(holdout))], (-0.32, 0.64), color=colours["holdout"])
    labels.append((0, "final fit"))
    ax.set_yticks([y for y, _ in labels], [name for _, name in labels])
    ax.set_xlim(0, n_rows)
    ax.set_ylim(-0.8, len(folds) + 0.8)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Labelled row, in time order")
    ax.set_title(
        f"Purged time-series cross-validation at the minimum of {n_rows} labelled rows, drawn from the code",
        fontsize=10,
    )
    handles = [
        Patch(color=colours["train"], label="training rows"),
        Patch(color=colours["gap"], label=f"purge gap, {PURGE_GAP_BARS} rows dropped"),
        Patch(color=colours["valid"], label=f"validation fold, {CV_TEST_SIZE_BARS} rows"),
        Patch(color=colours["holdout"], label=f"holdout block, {len(holdout)} rows, scored only"),
    ]
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    add_legend(fig, list(handles), ncol=2, y=0.03)
    return fig


@_themed
def fig_hero() -> Figure:
    correct, down, up, resolved = rule_baselines()
    n_runs, entries = read_llm_models()
    paid = sum(int(str(e["calls"])) for e in entries if e["provider"] == "anthropic")
    free = sum(int(str(e["calls"])) for e in entries if e["provider"] != "anthropic")
    widths = {"width_ratios": (1.15, 1.3, 0.9)}
    fig, (left, middle, right) = plt.subplots(1, 3, figsize=(12.4, 4.2), gridspec_kw=widths)

    rules = [
        ("pipeline calls", correct, PALETTE["orange"]),
        ("always down", down, PALETTE["grey"]),
        ("always up", up, PALETTE["grey"]),
    ]
    for y, (name, k, colour) in zip((2, 1, 0), rules, strict=True):
        p = k / resolved
        lo, hi = wilson(k, resolved)
        left.errorbar(p, y, xerr=[[p - lo], [hi - p]], fmt="o", color=colour, capsize=4)
        left.annotate(f"{k}/{resolved}", (hi, y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9)
    left.axvline(0.5, color=PALETTE["dark"], linestyle="--", linewidth=1)
    left.set_yticks([2, 1, 0], [name for name, _, _ in rules])
    left.set_xlim(0.38, 0.68)
    left.set_ylim(-0.6, 2.6)
    left.set_xlabel("Share correct, 95% Wilson interval")
    left.set_title("(a) Recorded calls, one per ticker-day", loc="left", fontsize=10)

    v3_handles = draw_v3(middle, v3_points(), compact=True)
    middle.legend(handles=[v3_handles[0], v3_handles[3]], loc="upper left", fontsize=8, frameon=False)
    middle.set_xlabel("Injected signal strength")
    middle.set_ylabel("Balanced accuracy")
    middle.set_title("(b) Pre-registered control, known signal", loc="left", fontsize=10)

    total = free + paid
    right.barh([1, 0], [free, paid], color=[PALETTE["purple"], PALETTE["green"]], height=0.55)
    for y, n in ((1, free), (0, paid)):
        right.annotate(
            f"{n:,} ({100 * n / total:.0f}%)",
            (n, y),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
        )
    right.set_yticks([1, 0], ["free providers", "paid fallback"])
    right.set_xlim(0, free * 1.45)
    right.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    right.set_xlabel("Model calls (count)")
    right.set_title(f"(c) Routing, {n_runs} logged runs", loc="left", fontsize=10)

    fig.tight_layout(rect=(0, 0.06, 1, 1))
    note = (
        "Calls scored on the direction of the five-day move. "
        "The control uses synthetic prices with an injected signal."
    )
    fig.text(0.01, 0.012, note, fontsize=9, color=PALETTE["dark"])
    return fig


ROLE_KEYS = {
    "cyan": "blue",
    "violet": "orange",
    "emerald": "purple",
    "amber": "green",
    "pink": "pink",
    "ruby": "ruby",
    "grey": "grey",
    "ink": "dark",
}
PAID_PROVIDER = "anthropic"
FREE_PROVIDERS = (("nvidia_nim", "NVIDIA NIM"), ("groq", "Groq"))


def role(name: str) -> str:
    return PALETTE[ROLE_KEYS[name]]


def provider_calls() -> dict[str, int]:
    _, entries = read_llm_models()
    calls: dict[str, int] = {}
    for e in entries:
        calls[str(e["provider"])] = calls.get(str(e["provider"]), 0) + int(str(e["calls"]))
    return calls


def routing_counts() -> tuple[int, int, int, int, int]:
    """Calls filled by the first free venue, the second, a local model, the paid fallback, and all calls."""
    calls = provider_calls()
    first, second = (calls.get(key, 0) for key, _ in FREE_PROVIDERS)
    paid = calls.get(PAID_PROVIDER, 0)
    known = {key for key, _ in FREE_PROVIDERS} | {PAID_PROVIDER}
    local = sum(n for key, n in calls.items() if key not in known)
    return first, second, local, paid, first + second + local + paid


def brier_skill() -> tuple[float, int]:
    """The ML gate's Brier skill against the base rate and its row count, from eval_contract_rows.csv."""
    path = DATA_DIR / "eval_contract_rows.csv"
    if not path.is_file():
        fail(f"missing data file {path.relative_to(ROOT).as_posix()}")
    for r in csv.DictReader(path.read_text(encoding="utf-8").splitlines()):
        if r["metric"] == "Brier skill against the base rate":
            return float(r["estimate"]), int(r["n"])
    fail("eval_contract_rows.csv has no Brier skill row")


def _badge(ax: Axes, x: float, y: float, text: str, colour: str) -> None:
    ax.text(
        x,
        y,
        text,
        ha="center",
        va="center",
        fontsize=11,
        fontweight="bold",
        color=colour,
        transform=ax.transAxes,
        bbox={"boxstyle": "circle,pad=0.3", "fc": "none", "ec": colour, "lw": 1.8},
    )


def _pill(ax: Axes, x: float, y: float, w: float, h: float, text: str, colour: str) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=0.02",
            fc="none",
            ec=colour,
            lw=1.8,
            transform=ax.transAxes,
            clip_on=False,
        )
    )
    ax.text(
        x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=10.5, fontweight="bold", color=colour,
        transform=ax.transAxes,
    )  # fmt: skip


def _style(ax: Axes, grid: str = "x") -> None:
    ax.set_facecolor("none")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(PALETTE["gap"])
    ax.tick_params(colors=PALETTE["muted"], labelsize=10)
    ax.grid(axis=grid, color=PALETTE["gap"], linewidth=0.8, alpha=1)
    ax.set_axisbelow(True)


def _share_bars(ax: Axes, items: list[tuple[str, int, str]], n: int) -> None:
    for y, (label, k, colour) in enumerate(reversed(items)):
        lo, hi = wilson(k, n)
        ax.barh(y, k / n - 0.30, left=0.30, height=0.56, color=colour)
        ax.plot((lo, hi), (y, y), color=PALETTE["dark"], linewidth=1.5)
        for end in (lo, hi):
            ax.plot((end, end), (y - 0.17, y + 0.17), color=PALETTE["dark"], linewidth=1.5)
        ax.text(0.307, y, label, va="center", fontsize=10.5, color=PALETTE["on"], fontweight="bold")
        ax.text(hi + 0.008, y, f"{k} of {n}", va="center", fontsize=10.5, color=PALETTE["dark"], fontweight="bold")
    ax.axvline(0.5, color=PALETTE["dark"], linestyle=(0, (4, 3)), linewidth=1.2)
    ax.set_xlim(0.30, 0.76)
    ax.set_ylim(-0.55, len(items) - 0.45)
    ax.set_yticks([])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))


@_themed
def fig_answer() -> Figure:
    points = v3_points()
    correct, down, up, resolved = rule_baselines()
    counts = baseline_counts()
    oos_n = counts["call"][1]
    skill, gate_n = brier_skill()
    first, second, _, paid, total = routing_counts()
    n_runs, _ = read_llm_models()
    violet, grey, ruby, emerald, amber = role("violet"), role("grey"), role("ruby"), role("emerald"), role("amber")
    rows = [
        ("Can the harness find a signal that exists?", f"Pre-registered control, {points[0].seeds} seeds per strength", "Yes", emerald),
        ("Do recorded calls beat simple rules?", f"Development sample, {resolved} resolved calls", "No", ruby),
        ("Does that hold out of sample?", f"One exploratory block, {oos_n} rows", "No", ruby),
        ("Does the ML gate add value?", f"{gate_n} out-of-sample rows", "Not shown", amber),
        ("Do five agents beat one model?", "Nothing yet", "Not tested", grey),
    ]  # fmt: skip
    fig = plt.figure(figsize=(9.8, 10))
    card_ground(fig)
    heights = [1.5, 1.2, 1.45, 1.15, 1.05, 1.05]
    grid = fig.add_gridspec(
        len(heights), 2, width_ratios=[1.0, 1.2], height_ratios=heights, hspace=0.62, wspace=0.16,
        left=0.03, right=0.965, top=0.975, bottom=0.05,
    )  # fmt: skip
    for i, (question, evidence, word, colour) in enumerate(rows):
        side = fig.add_subplot(grid[i, 0])
        side.axis("off")
        side.set_xlim(0, 1)
        side.set_ylim(0, 1)
        _badge(side, 0.045, 0.86, str(i + 1), colour)
        side.text(0.1, 0.92, question, fontsize=11, fontweight="bold", va="top", color=PALETTE["dark"])
        side.text(0.1, 0.62 if i < 3 else 0.7, evidence, fontsize=10, color=PALETTE["muted"], va="top")
        _pill(side, 0.1, 0.0, 0.3, 0.3 if i in (0, 2) else (0.36 if i == 1 else 0.33), word, colour)
    ax = fig.add_subplot(grid[0, 1])
    _style(ax, "y")
    xs = [p.signal for p in points]
    ax.axhspan(0.5 - DELTA, 0.5 + DELTA, color=PALETTE["band"], zorder=0)
    ax.plot(xs, [p.oracle for p in points], color=role("cyan"), lw=2.2, ls=(0, (5, 3)), marker="D", ms=6)
    ax.text(xs[-1] - 0.08, points[-1].oracle + 0.005, "best possible", color=role("cyan"), fontsize=10, ha="right",
            va="bottom", fontweight="bold")  # fmt: skip
    for p in points:
        ax.errorbar(p.signal, p.mean, yerr=[[p.mean - p.lower], [p.upper - p.mean]], fmt="o", color=emerald, ms=10,
                    capsize=5, lw=2.4)  # fmt: skip
        # raised clear of the dashed best-possible line, which passes just right of the no-signal point
        ax.text(p.signal + 0.035, p.mean + 0.065, f"{p.mean:.3f}", color=emerald, fontsize=11.5, fontweight="bold",
                va="center")  # fmt: skip
    ax.axhline(0.5, color=PALETTE["dark"], ls=(0, (4, 3)), lw=1.2)
    ax.set_xticks(xs, ["no signal" if x == 0 else f"signal {x:.1f}" for x in xs])
    ax.set_xlim(-0.08, xs[-1] + 0.12)
    ax.set_ylim(0.45, 0.76)
    ax.set_title(
        "balanced accuracy; the band is the pre-registered margin", loc="left", fontsize=10, color=PALETTE["muted"]
    )
    ax = fig.add_subplot(grid[1, 1])
    _style(ax)
    _share_bars(
        ax, [("pipeline calls", correct, violet), ("always down", down, grey), ("always up", up, grey)], resolved
    )
    ax = fig.add_subplot(grid[2, 1])
    _style(ax)
    _share_bars(
        ax,
        [
            ("pipeline calls", counts["call"][0], violet),
            ("always down", counts["always_down"][0], grey),
            ("base rate", counts["base_rate"][0], grey),
            ("momentum", counts["momentum"][0], grey),
        ],
        oos_n,
    )
    ax.set_xlabel(
        "share right, with a 95% interval; the dashed line is a coin flip", color=PALETTE["muted"], fontsize=9.5
    )
    ax = fig.add_subplot(grid[3, 1])
    _style(ax)
    ax.barh(0, skill, color=amber, height=0.62)
    ax.axvline(0, color=PALETTE["dark"], lw=1.5)
    ax.text(
        skill + 0.03, 0, f"Brier skill {skill:.2f}", va="center", fontsize=10.5, fontweight="bold", color=PALETTE["on"]
    )
    ax.text(0.05, 0, "0 means no better\nthan the base rate", va="center", fontsize=9.5, color=PALETTE["muted"])
    ax.set_xlim(-1.3, 0.8)
    ax.set_yticks([])
    ax.set_ylim(-0.6, 0.6)
    ax = fig.add_subplot(grid[4, 1])
    ax.axis("off")
    ax.text(0.02, 0.5, "Roadmap item 2, not scheduled", fontsize=11, color=grey, va="center", style="italic")
    ax = fig.add_subplot(grid[5, :])
    _style(ax)
    left = 0
    for label, n, colour in (
        ("free: NVIDIA NIM", first, emerald),
        ("free: Groq", second, role("cyan")),
        ("paid fallback", paid, amber),
    ):
        ax.barh(0, n, left=left, color=colour, height=0.62)
        ax.text(left + n / 2, 0, f"{label}\n{n:,} ({100 * n / total:.0f}%)", ha="center", va="center", fontsize=10.5,
                fontweight="bold", color=PALETTE["on"])  # fmt: skip
        left += n
    ax.set_xlim(0, total)
    ax.set_yticks([])
    ax.set_ylim(-0.5, 0.5)
    ax.set_title(f"What it cost: {total:,} model calls over {n_runs} logged runs", loc="left", fontsize=11, fontweight="bold",
                 color=PALETTE["dark"])  # fmt: skip
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    return fig


@_themed
def fig_routing() -> Figure:
    first, second, local, paid, total = routing_counts()
    n_runs, entries = read_llm_models()
    unmetered = sum(int(str(e.get("calls_without_usage", 0))) for e in entries)
    metered = "none without usage" if unmetered == 0 else f"{unmetered:,} without usage"
    fig = plt.figure(figsize=(9.4, 3.6))
    card_ground(fig, "Routed like orders, cheapest venue first")
    ax = fig.add_axes((0, 0, 1, 1))
    ax.axis("off")
    ax.set_xlim(0, 9.4)
    ax.set_ylim(0, 3.6)
    stops = [
        ("Model call", 0.8, PALETTE["dark"], None),
        ("NVIDIA NIM\nfree", 2.6, role("emerald"), first),
        ("Groq\nfree", 4.5, role("cyan"), second),
        ("Local model", 6.4, role("grey"), local),
        ("Anthropic\npaid", 8.3, role("amber"), paid),
    ]
    top, bottom = 2.05, 0.8
    for (_, x, _, _), (_, x2, colour2, _) in zip(stops, stops[1:], strict=False):
        ax.plot([x, x2], [top, top], color=colour2, lw=6, solid_capstyle="round", zorder=1)
    ax.plot([2.6, 8.3], [bottom, bottom], color=PALETTE["dark"], lw=6, solid_capstyle="round", zorder=1)
    for label, x, colour, n in stops:
        ax.add_patch(Circle((x, top), 0.17, fc=PALETTE["card"], ec=colour, lw=3.2, zorder=3))
        ax.text(x, top + 0.3, label, ha="center", va="bottom", fontsize=10.5, fontweight="bold", color=PALETTE["dark"])
        if n is not None:
            ax.plot([x, x], [top - 0.17, bottom], color=colour, lw=3, zorder=1)
            ax.add_patch(Circle((x, bottom), 0.11, fc=colour, ec="none", zorder=3))
            body = f"{n:,}\n({100 * n / total:.0f}%)" if n else "none\nlogged"
            ax.text(x + 0.12, (top + bottom) / 2, body, fontsize=10.5, fontweight="bold", color=colour, va="center")
    ax.text(2.6, bottom - 0.3, f"Filled and metered: {total:,} calls over {n_runs} runs, {metered}", fontsize=10.5,
            fontweight="bold", color=PALETTE["dark"], va="top")  # fmt: skip
    return fig


BANNER_NAME = "banner.svg"
BANNER_NAMES = {"light": BANNER_NAME, "dark": dark_name(BANNER_NAME)}
BANNER_FONT = "'Helvetica Neue', Helvetica, Arial, Inter, sans-serif"
BANNER_GROUND = {"light": "#FFFFFF", "dark": "#0D1117"}
BANNER_SUBTITLE = "Five LLM agents and an abstaining ML second opinion, scored against a pre-registered contract"


def baseline_counts() -> dict[str, tuple[int, int]]:
    """Correct rows and eligible rows per baseline in the out-of-sample fold, from eval_baselines.csv."""
    path = DATA_DIR / "eval_baselines.csv"
    if not path.is_file():
        fail(f"missing data file {path.relative_to(ROOT).as_posix()}")
    rows = csv.DictReader(path.read_text(encoding="utf-8").splitlines())
    return {r["baseline"]: (round(float(r["n_correct"])), int(r["n_rows"])) for r in rows}


def usage_totals() -> tuple[int, int, int, int]:
    """Free calls, all calls, paid tokens and all tokens over the logged runs; the paid provider is anthropic."""
    _, entries = read_llm_models()
    calls = [(e["provider"], int(str(e["calls"]))) for e in entries]
    tokens = [(e["provider"], int(str(e["in_tokens"])) + int(str(e["out_tokens"]))) for e in entries]
    free = sum(n for provider, n in calls if provider != PAID_PROVIDER)
    paid_tokens = sum(n for provider, n in tokens if provider == PAID_PROVIDER)
    return free, sum(n for _, n in calls), paid_tokens, sum(n for _, n in tokens)


def banner_quotes() -> dict[str, str]:
    """Every figure the banner shows, formatted from docs/data; the keys name the figure."""
    points = v3_points()
    control = {f"control_{p.signal:g}": f"{p.mean:.3f}" for p in points}
    top = max(points, key=lambda p: p.signal)
    zero = min(points, key=lambda p: abs(p.signal))
    counts = baseline_counts()
    oos, oos_n = counts["call"]
    down, _ = counts["always_down"]
    free, calls, _, _ = usage_totals()
    return {
        **control,
        "control_top": f"{top.mean:.3f}",
        "top_signal": f"{top.signal:g}",
        "chance": "0.50",
        "oos_right": f"{oos}",
        "down_right": f"{down}",
        "oos_n": f"{oos_n}",
        "calls": f"{calls:,}",
        "free_pct": f"{100 * free / calls:.0f}%",
        "zero_pass": f"{zero.gate_passed}",
        "zero_seeds": f"{zero.seeds}",
    }


@_themed
def fig_banner(theme: str) -> str:
    """The README banner for one theme as plain SVG text: a centred title, the metro pipeline and four outlined cards."""
    colours = PALETTES[theme]
    ink, muted, card, edge = colours["dark"], colours["muted"], colours["card"], colours["edge"]
    ground = BANNER_GROUND[theme]
    q = banner_quotes()
    cards = (
        (q["control_top"], f"control at signal {q['top_signal']}", f"chance is {q['chance']}", colours["purple"]),
        (f"{q['oos_right']} of {q['oos_n']}", "out-of-sample calls right", f"always down: {q['down_right']}", colours["ruby"]),
        (q["free_pct"], "model calls on free venues", f"{q['calls']} calls logged", colours["blue"]),
        (f"{q['zero_pass']} of {q['zero_seeds']}", "gate passes with no signal", "the gate abstains", colours["orange"]),
    )  # fmt: skip
    label = (
        f"Agentic Equity Research. {BANNER_SUBTITLE}. Pipeline: indicators, five agents, synthesis, ML gate, brief. "
        + " ".join(f"{value} {head}, {sub}." for value, head, sub, _ in cards)
    )
    parts: list[str] = []

    def text(x: float, y: float, size: float, fill: str, body: str, weight: int = 400) -> None:
        parts.append(
            f'<text x="{x:g}" y="{y:g}" font-size="{size:g}" fill="{fill}" font-family="{BANNER_FONT}" '
            f'text-anchor="middle" font-weight="{weight}">{html.escape(body)}</text>'
        )

    parts.append(f'<rect x="3" y="3" width="994" height="434" rx="6" fill="{card}" stroke="{edge}" stroke-width="1"/>')
    text(500, 74, 40, ink, "Agentic Equity Research", 700)
    text(500, 118, 16, muted, BANNER_SUBTITLE)
    width, line_y = 420, 214
    xs = [290 + width * f for f in (0, 0.16, 0.5, 0.75, 1.0)]
    for i in range(5):
        dy = (i - 2) * 16
        opacity = 1 - abs(2 - i) * 0.12
        points = f"{xs[0]:g},{line_y} {xs[1]:g},{line_y + dy} {xs[2] - 23:g},{line_y + dy} {xs[2]:g},{line_y}"
        parts.append(
            f'<polyline points="{points}" fill="none" stroke="{colours["orange"]}" stroke-width="3" '
            f'stroke-linecap="round" stroke-linejoin="round" opacity="{opacity:.2f}"/>'
        )
    parts.append(f'<line x1="{xs[2]:g}" y1="{line_y}" x2="{xs[4]:g}" y2="{line_y}" stroke="{ink}" stroke-width="3"/>')
    stations = (
        (xs[0], "Indicators", colours["blue"]),
        (xs[2], "Synthesis", colours["pink"]),
        (xs[3], "ML gate", colours["purple"]),
        (xs[4], "Brief", ink),
    )
    for x, name, colour in stations:
        parts.append(f'<circle cx="{x:g}" cy="{line_y}" r="8" fill="{card}" stroke="{colour}" stroke-width="3"/>')
        text(x, line_y + 56, 13, colour, name, 700)  # below the lowest agent lane, which ends at line_y + 32
    text((xs[1] + xs[2]) / 2, line_y - 50, 13, colours["orange"], "five agents", 700)
    for i, (value, head, sub, colour) in enumerate(cards):
        x = 35 + i * 235
        parts.append(
            f'<rect x="{x}" y="290" width="215" height="120" rx="7" fill="{ground}" stroke="{colour}" stroke-width="1.6"/>'
        )
        text(x + 107.5, 334, 30, colour, value, 700)
        text(x + 107.5, 366, 13, ink, head, 700)
        text(x + 107.5, 390, 12, muted, sub)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="440" viewBox="0 0 1000 440" role="img" '
        f'aria-label="{html.escape(label, quote=True)}"><title>Agentic Equity Research</title>'
        f'<rect width="1000" height="440" fill="{ground}"/>' + "".join(parts) + "</svg>\n"
    )


CONTRACT_FILE = ROOT / "docs" / "prereg" / "eval-contract-v1.md"
NOT_LONG = ("SELL", "AVOID")


def note_line(fig: Figure, text: str) -> None:
    """The last line of an exploratory chart: its status, its sample and what its intervals assume."""
    fig.text(0.035, 0.14 / fig.get_size_inches()[1], f"Exploratory. {text}", fontsize=8.5, color=PALETTE["muted"])


def panel_title(fig: Figure, x: float, heading: str, sub: str) -> None:
    height = fig.get_size_inches()[1]
    fig.text(x, 1 - 0.2 / height, heading, fontsize=11, fontweight="bold", color=PALETTE["dark"], va="top")
    fig.text(x, 1 - 0.45 / height, sub, fontsize=9.5, color=PALETTE["muted"], va="top")


def panel(fig: Figure, rect: tuple[float, float, float, float], grid: str | None = None) -> Axes:
    ax = fig.add_axes(rect)
    _style(ax, grid or "x")
    if grid is None:
        ax.grid(False)
    ax.tick_params(length=0, labelcolor=PALETTE["dark"])
    return ax


def interval_dot(ax: Axes, mid: float, low: float, high: float, y: float, colour: str) -> None:
    ax.plot((low, high), (y, y), color=colour, linewidth=2, solid_capstyle="round", zorder=2)
    ax.scatter([mid], [y], s=95, color=colour, edgecolors=PALETTE["card"], linewidths=1.5, zorder=3)


def percent(value: float, _: object = None) -> str:
    return f"{100 * value:.0f}%"


def t_interval(values: list[float], alpha: float = 0.05) -> tuple[float, float, float]:
    mean = statistics.fmean(values)
    half = float(student_t.ppf(1 - alpha / 2, len(values) - 1)) * statistics.stdev(values) / math.sqrt(len(values))
    return mean, mean - half, mean + half


def contract_rows() -> dict[str, tuple[float | None, int]]:
    """Estimate (None when the cell is empty) and n per metric name of eval_contract_rows.csv."""
    path = DATA_DIR / "eval_contract_rows.csv"
    if not path.is_file():
        fail(f"missing data file {path.relative_to(ROOT).as_posix()}")
    rows = csv.DictReader(path.read_text(encoding="utf-8").splitlines())
    return {r["metric"]: (float(r["estimate"]) if r["estimate"] else None, int(r["n"])) for r in rows}


def contract_value(rows: dict[str, tuple[float | None, int]], metric: str) -> float:
    if metric not in rows:
        fail(f"eval_contract_rows.csv has no row '{metric}'")
    value = rows[metric][0]
    if value is None:
        fail(f"eval_contract_rows.csv has no estimate for '{metric}'")
    return value


@dataclass(frozen=True)
class DirectionCounts:
    """Price rises and calls, after a BUY and after a SELL or AVOID, in one sample."""

    buy_rose: int
    buys: int
    other_rose: int
    others: int


def development_direction() -> DirectionCounts:
    rows = {r["recommendation"]: r for r in read_rows("eval_recommendation.csv")}
    resolved = {k: int(rows[k]["n_resolved"]) for k in ("BUY", *NOT_LONG)}
    correct = {k: int(rows[k]["n_synth_correct"]) for k in ("BUY", *NOT_LONG)}
    return DirectionCounts(
        buy_rose=correct["BUY"],
        buys=resolved["BUY"],
        other_rose=sum(resolved[k] - correct[k] for k in NOT_LONG),
        others=sum(resolved[k] for k in NOT_LONG),
    )


def block_direction() -> DirectionCounts:
    """The later block's two-by-two table, solved from its published margins and hit rate.

    With h hits, u up calls and r rises among n rows, h = both + (n - u - r + both), so both = (h - n + u + r) / 2.
    """
    rows = contract_rows()
    hits = round(contract_value(rows, "hit rate") * rows["hit rate"][1])
    n, ups, rises = rows["hit rate"][1], rows["calls up"][1], rows["outcomes up"][1]
    both, odd = divmod(hits - n + ups + rises, 2)
    if odd or not 0 <= both <= min(ups, rises):
        fail("the hit rate, calls up and outcomes up of eval_contract_rows.csv do not fit one table")
    return DirectionCounts(buy_rose=both, buys=ups, other_rose=rises - both, others=n - ups)


@_themed
def fig_calls_direction() -> Figure:
    development, block = development_direction(), block_direction()
    fig = plt.figure(figsize=(9.8, 4.3))
    card_ground(fig)
    note_line(fig, "Bars are 95% intervals that assume independent calls, so they are too narrow. No test is claimed.")
    panel_title(
        fig, 0.035, "How often the price rose after each call", "a useful caller puts violet to the right of grey"
    )
    left = panel(fig, (0.205, 0.19, 0.325, 0.61), "x")
    samples = (
        (development, "Development sample", 2.0),
        (block, "Later block", 0.0),
    )
    for counts, name, base in samples:
        total = counts.buys + counts.others
        left.text(-0.17, base + 2.02, f"{name}, {total} calls", fontsize=9, color=PALETTE["muted"], clip_on=False)
        pairs = (
            (base + 1.35, counts.buy_rose, counts.buys, "after “buy”", role("violet")),
            (base + 0.65, counts.other_rose, counts.others, "after “sell” or “avoid”", role("grey")),
        )
        for y, k, n, label, colour in pairs:
            low, high = wilson(k, n)
            interval_dot(left, k / n, low, high, y, colour)
            left.text(k / n, y + 0.17, f"{percent(k / n)} ({k} of {n})", ha="center", fontsize=9.5, fontweight="bold")
            left.text(0.075, y, label, ha="right", va="center", fontsize=9.5, clip_on=False)
    left.set_xlim(0.1, 0.62)
    left.set_ylim(0.2, 4.2)
    left.set_yticks([])
    left.set_xticks([0.2, 0.3, 0.4, 0.5, 0.6])
    left.xaxis.set_major_formatter(FuncFormatter(percent))

    panel_title(fig, 0.6, "Where the later block lost", "score 0 is no skill, above 0 is skill")
    right = panel(fig, (0.745, 0.19, 0.22, 0.61), "x")
    rows = contract_rows()
    parts = (
        (3.2, "within-date mean", "picking names\non the same day", role("grey")),
        (2.2, "between-date mean", "picking which\ndays to say up", role("ruby")),
        (1.1, "fold-wide mean", "both together", role("grey")),
    )
    for y, metric, label, colour in parts:
        value = contract_value(rows, metric)
        right.barh(y, value, 0.42, color=colour)
        right.text(-0.082, y, label, ha="right", va="center", fontsize=9.5, clip_on=False)
        right.text(max(value, 0) + 0.003, y, f"{value:+.3f}", va="center", fontsize=9.5, fontweight="bold")
    right.axvline(0, color=PALETTE["dark"], linewidth=1.4)
    right.set_xlim(-0.078, 0.038)
    right.set_ylim(0.5, 3.8)
    right.set_yticks([])
    right.set_xticks([-0.06, -0.03, 0, 0.03])
    return fig


@_themed
def fig_calibration() -> Figure:
    rows = sorted_by_bin(read_rows("eval_calibration.csv"), "conviction_bin")
    bins = [(bin_key(r["conviction_bin"]), int(r["n_resolved"]), int(r["n_correct"])) for r in rows]
    shown = [b for b in bins if b[1] >= MIN_N]
    left_out = [b for b in bins if b[1] < MIN_N]
    total = sum(n for _, n, _ in bins)
    crowded = sorted(shown, key=lambda b: -b[1])[:2]
    fig = plt.figure(figsize=(9.8, 4.1))
    card_ground(fig)
    note_line(
        fig,
        f"95% intervals assume independent calls. Conviction is a self-rating, not a stated probability. "
        f"{sum(n for _, n, _ in left_out)} calls at {max(c for c, _, _ in left_out):g} or less are left out.",
    )
    where = " or ".join(f"{c:g}" for c, _, _ in sorted(crowded))
    panel_title(
        fig,
        0.035,
        "Share of calls that were right, by how sure the pipeline said it was",
        f"{total} resolved development calls; {sum(n for _, n, _ in crowded)} of them sit at {where}",
    )
    ax = panel(fig, (0.09, 0.2, 0.87, 0.59), "y")
    ax.axhline(0.5, color=PALETTE["grey"], linewidth=1.2)
    ax.text(0.503, 0.508, "coin flip", fontsize=9, color=PALETTE["muted"])
    ax.plot([0.54, 0.86], [0.54, 0.86], color=PALETTE["grey"], linewidth=2, linestyle=(0, (5, 3)))
    ax.text(0.735, 0.77, "if confidence\nmatched results", ha="right", fontsize=9.5, color=PALETTE["muted"])
    for conviction, n, k in shown:
        low, high = wilson(k, n)
        ax.plot((conviction, conviction), (low, high), color=role("violet"), linewidth=2, zorder=2)
        ax.scatter(
            [conviction], [k / n], s=110, color=role("violet"), edgecolors=PALETTE["card"], linewidths=1.5, zorder=3
        )
        label = f"{percent(k / n)} right\n{k} of {n}"
        ax.text(conviction + 0.012, k / n, label, va="center", fontsize=9.5, fontweight="bold")
    surest, n, k = shown[-1]
    beside = surest - 0.012
    ax.plot((beside, beside), (k / n, surest - 0.012), color=role("ruby"), linewidth=1.8)
    for y in (k / n, surest - 0.012):
        ax.plot((beside - 0.004, beside + 0.004), (y, y), color=role("ruby"), linewidth=1.8)
    ax.text(
        surest + 0.012, 0.67, "the surest calls\nhad the widest gap", fontsize=9.5, fontweight="bold",
        color=role("ruby"), va="center",
    )  # fmt: skip
    ax.set_xlim(0.5, 0.96)
    ax.set_ylim(0.22, 0.9)
    ax.set_xticks([c for c, _, _ in shown], [f"said {c:.1f}" for c, _, _ in shown])
    ax.set_yticks([0.3, 0.5, 0.7, 0.9])
    ax.yaxis.set_major_formatter(FuncFormatter(percent))
    return fig


@dataclass(frozen=True)
class ControlFit:
    signal: float
    passed: bool
    score: float
    accuracy: float


def control_fits() -> list[ControlFit]:
    return [
        ControlFit(
            signal=float(r["signal"]),
            passed=r["gate_passed"] == "True",
            score=float(r["cv_f1_mean"]),
            accuracy=float(r["model_balanced_accuracy"]),
        )
        for r in read_rows("detection_curve_v3.csv")
    ]


SCORE_STEP = 0.05


def score_bin(score: float) -> int:
    """The number of 0.05 steps nearest to a gate score, the grouping eval_ml_gate.csv publishes."""
    return math.floor(score / SCORE_STEP + 0.5)


@dataclass(frozen=True)
class ScoreShares:
    shares: dict[int, float]
    mean: float
    count: int


def noise_and_live_scores() -> tuple[ScoreShares, ScoreShares, ScoreShares]:
    """Gate scores of the no-signal control fits, the recorded real rows and the strongest-signal control fits.

    The recorded rows are published by bin, so their mean is the mean of the bin centres.
    """
    fits = control_fits()
    ends = []
    for signal in (min(SIGNALS), max(SIGNALS)):
        scores = [f.score for f in fits if math.isclose(f.signal, signal)]
        steps = [score_bin(s) for s in scores]
        shares = {step: steps.count(step) / len(steps) for step in sorted(set(steps))}
        ends.append(ScoreShares(shares, statistics.fmean(scores), len(scores)))
    counts = {score_bin(float(r["cv_f1_bin"])): int(r["n_rows"]) for r in read_rows("eval_ml_gate.csv")}
    total = sum(counts.values())
    mean = sum(step * SCORE_STEP * n for step, n in counts.items()) / total
    return ends[0], ScoreShares({s: n / total for s, n in counts.items()}, mean, total), ends[1]


@_themed
def fig_gate_scores() -> Figure:
    noise, live, strong = noise_and_live_scores()
    fig = plt.figure(figsize=(9.8, 4.7))
    card_ground(fig)
    note_line(
        fig,
        f"Scores grouped to the nearest {SCORE_STEP:.2f}. Real rows repeat the same tickers daily, "
        f"so {live.count:,} is not {live.count:,} separate looks.",
    )
    panel_title(
        fig,
        0.035,
        "The model’s cross-validation score, before any call is made",
        "bars show the share of fits at each score; triangles mark the average",
    )
    rows = (
        ("Pure noise", f"synthetic, {noise.count} fits", noise, role("grey")),
        ("Real prices", f"{live.count:,} ticker-days", live, role("emerald")),
        ("Strong planted signal", f"synthetic, {strong.count} fits", strong, role("cyan")),
    )
    for i, (name, sub, scores, colour) in enumerate(rows):
        ax = panel(fig, (0.27, 0.65 - 0.22 * i, 0.69, 0.175))
        ax.bar([s * SCORE_STEP for s in scores.shares], list(scores.shares.values()), 0.04, color=colour)
        ax.set_xlim(0.22, 0.73)
        ax.set_ylim(0, 0.42)
        ax.set_yticks([])
        ax.axvline(CV_F1_MEAN_MINIMUM, color=PALETTE["dark"], linewidth=1.4)
        ax.scatter([scores.mean], [0], marker="^", s=80, color=PALETTE["dark"], clip_on=False, zorder=5)
        ax.text(0.725, 0.2, f"average {scores.mean:.2f}", ha="right", fontsize=9.5, fontweight="bold")
        ax.text(-0.3406, 0.6, name, transform=ax.transAxes, fontsize=10.5, fontweight="bold")
        ax.text(-0.3406, 0.28, sub, transform=ax.transAxes, fontsize=9.5, color=PALETTE["muted"])
        ax.set_xticks([0.3, 0.4, 0.5, 0.6, 0.7] if i == 2 else [])
        if i == 0:
            ax.text(CV_F1_MEAN_MINIMUM + 0.006, 0.37, f"the gate’s minimum, {CV_F1_MEAN_MINIMUM:.2f}", fontsize=9)
    return fig


def passed_and_refused(signal: float) -> tuple[list[float], list[float]]:
    """Balanced accuracy on new data of the fits the gate passed and of those it refused, at one strength."""
    fits = [f for f in control_fits() if math.isclose(f.signal, signal)]
    return [f.accuracy for f in fits if f.passed], [f.accuracy for f in fits if not f.passed]


@_themed
def fig_gate_pass_refuse() -> Figure:
    fig = plt.figure(figsize=(9.8, 4.1))
    card_ground(fig)
    seeds = {p.seeds for p in v3_points()}
    note_line(fig, f"Synthetic control v3, {max(seeds)} fits per strength. 95% t intervals.")
    panel_title(
        fig,
        0.035,
        "Accuracy on new data: fits the gate passed against fits it refused",
        "a useful gate puts green to the right of grey",
    )
    ax = panel(fig, (0.165, 0.17, 0.795, 0.6), "x")
    for base, signal, name in zip((4.9, 2.9, 0.9), SIGNALS, ("no signal", "weak signal", "strong signal"), strict=True):
        ax.text(0.352, base, name, ha="right", va="center", fontsize=10.5, fontweight="bold", clip_on=False)
        passed, refused = passed_and_refused(signal)
        for y, values, colour, label in (
            (base + 0.42, passed, role("emerald"), "passed"),
            (base - 0.42, refused, role("grey"), "refused"),
        ):
            mean, low, high = t_interval(values)
            ax.scatter(values, [y] * len(values), s=16, color=colour, alpha=0.35, linewidths=0)
            interval_dot(ax, mean, low, high, y, colour)
            ax.text(0.785, y, f"{label} {len(values)}: {mean:.3f}", va="center", fontsize=9.5, fontweight="bold")
    ax.axvline(0.5, color=PALETTE["dark"], linewidth=1.2)
    ax.text(0.5, 6.02, "coin flip", ha="center", fontsize=9, color=PALETTE["muted"])
    ax.set_xlim(0.36, 0.92)
    ax.set_ylim(-0.1, 5.95)
    ax.set_yticks([])
    ax.set_xticks([0.4, 0.5, 0.6, 0.7])
    ax.xaxis.set_major_formatter(FuncFormatter(percent))
    return fig


def stuck_and_all() -> tuple[int, int]:
    """Control fits whose balanced accuracy is exactly one half, and all control fits."""
    fits = control_fits()
    return sum(1 for f in fits if f.accuracy == 0.5), len(fits)


@_themed
def fig_stuck_fits() -> Figure:
    stuck, total = stuck_and_all()
    others: dict[int, int] = {}
    for fit in control_fits():
        if fit.accuracy != 0.5:
            step = math.floor(100 * fit.accuracy + 0.5)
            others[step] = others.get(step, 0) + 1
    low, high = wilson(stuck, total)
    fig = plt.figure(figsize=(9.8, 4.1))
    card_ground(fig)
    note_line(
        fig,
        f"Synthetic control v3, all {total} fits ({len(SIGNALS)} signal strengths, {total // len(SIGNALS)} seeds each). "
        "The interval assumes independent fits.",
    )
    panel_title(
        fig,
        0.035,
        "Accuracy on new data, one count per fitted model",
        "balanced accuracy, where 50% is a coin flip",
    )
    ax = panel(fig, (0.07, 0.19, 0.89, 0.6), "y")
    steps = sorted(others)
    ax.bar([s / 100 for s in steps], [others[s] for s in steps], 0.008, color=role("grey"))
    ax.bar([0.5], [stuck], 0.008, bottom=[others.get(50, 0) + 0.4], color=role("ruby"))
    ground = {"boxstyle": "square,pad=0.15", "fc": PALETTE["card"], "ec": "none"}
    ax.text(
        0.512, 34.7, f"{stuck} of {total} fits score exactly 50%", fontsize=11, fontweight="bold", color=role("ruby"),
        va="center", bbox=ground,
    )  # fmt: skip
    explanation = (
        f"{percent(stuck / total)} of fits (95% interval {percent(low)} to {percent(high)}). "
        "A model that gives the\nsame answer every day always lands here."
    )
    ax.text(0.512, 26, explanation, fontsize=9.5, va="center", bbox=ground)
    ax.set_xlim(0.36, 0.78)
    ax.set_ylim(0, 1.04 * (stuck + others.get(50, 0)))
    ax.set_yticks([0, 10, 20, 30, 40])
    ax.set_xticks([0.4, 0.5, 0.6, 0.7])
    ax.xaxis.set_major_formatter(FuncFormatter(percent))
    return fig


@dataclass(frozen=True)
class SupplierDay:
    day: date
    free: int
    paid: int
    outcome: str  # "finished", "failed" or "no record"


def supplier_days() -> tuple[list[SupplierDay], date]:
    """Every weekday from the first to the last scheduled run, and the last day on which NVIDIA served a call."""
    calls: dict[date, dict[str, int]] = {}
    for line in (DATA_DIR / "llm_usage.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            run = json.loads(line)
            served = calls.setdefault(date.fromisoformat(run["ts"][:10]), {})
            for entry in run["by_model"]:
                served[entry["provider"]] = served.get(entry["provider"], 0) + int(entry["calls"])
    history = {date.fromisoformat(r["run_date"]): r["exit_code"].strip() for r in read_rows("run_history.csv")}
    first_free = FREE_PROVIDERS[0][0]
    last_served = max(day for day, served in calls.items() if served.get(first_free))
    days = []
    for ordinal in range(min(history).toordinal(), max(history).toordinal() + 1):
        day = date.fromordinal(ordinal)
        if day.weekday() < 5:
            served = calls.get(day, {})
            paid = served.get(PAID_PROVIDER, 0)
            outcome = "no record" if day not in history else "finished" if history[day] == "0" else "failed"
            days.append(SupplierDay(day, sum(served.values()) - paid, paid, outcome))
    return days, last_served


def paid_share(days: list[SupplierDay]) -> float:
    return sum(d.paid for d in days) / sum(d.paid + d.free for d in days)


@_themed
def fig_supplier_change() -> Figure:
    days, last_served = supplier_days()
    before, after = [d for d in days if d.day <= last_served], [d for d in days if d.day > last_served]
    xs = list(range(len(days)))
    fig = plt.figure(figsize=(9.8, 4.9))
    card_ground(fig)
    note_line(
        fig, "No run is assumed scheduled at weekends. Failed runs wrote no usage, so their calls are in no total."
    )
    span = f"{days[0].day.day} {days[0].day:%B} to {days[-1].day.day} {days[-1].day:%B %Y}"
    panel_title(
        fig,
        0.035,
        "Model calls per finished run, by who served them",
        f"{len(days)} weekdays, {span}; lower part free, upper part the paid fallback",
    )
    ax = panel(fig, (0.07, 0.34, 0.89, 0.46), "y")
    ax.bar(xs, [d.free for d in days], 0.72, color=role("cyan"))
    paid = [(x, d) for x, d in zip(xs, days, strict=True) if d.paid]
    ax.bar(
        [x for x, _ in paid], [d.paid for _, d in paid], 0.72, bottom=[d.free + 4 for _, d in paid], color=role("amber")
    )
    cut = len(before) - 0.5
    ax.axvline(cut, color=PALETTE["dark"], linewidth=1.4, linestyle=(0, (4, 3)))
    for x, side, text, colour in (
        (cut - 0.4, "right", f"NVIDIA serves: paid share {percent(paid_share(before))}", role("cyan")),
        (cut + 0.4, "left", f"NVIDIA gone: paid share {percent(paid_share(after))}", role("amber")),
    ):
        ax.text(x, 432, text, ha=side, fontsize=10, fontweight="bold", color=colour)
    first = next(d.day for d in days if d.free)
    ax.text(
        1.25, 175, f"usage ledger\nstarts {first.day} {first:%b}", ha="center", fontsize=8.5, color=PALETTE["muted"]
    )
    ax.set_xlim(-0.8, len(days) - 0.2)
    ax.set_ylim(0, 480)
    ax.set_xticks([])
    ax.set_yticks([0, 200, 400])

    strip = panel(fig, (0.07, 0.155, 0.89, 0.1))
    marks: tuple[tuple[str, str, dict[str, object]], ...] = (
        ("finished", "finished", {"marker": "s", "s": 62, "color": PALETTE["gap"], "linewidths": 0}),
        ("failed", "failed or cut off", {"marker": "X", "s": 80, "color": role("ruby"), "linewidths": 0}),
        (
            "no record",
            "weekdays with no record at all",
            {"marker": "s", "s": 50, "facecolors": "none", "edgecolors": role("ruby"), "linewidths": 1.6},
        ),
    )
    key = panel(fig, (0.07, 0.265, 0.89, 0.055))
    key.axis("off")
    key.set_xlim(0, 1)
    key.set_ylim(0, 1)
    key.text(0, 0.5, "Run outcome:", fontsize=9.5, va="center")
    for x, (outcome, label, style) in zip((0.16, 0.32, 0.53), marks, strict=True):
        at = [i for i, d in enumerate(days) if d.outcome == outcome]
        strip.scatter(at, [0.72] * len(at), **style)
        key.scatter([x], [0.5], **style)
        key.text(x + 0.018, 0.5, f"{len(at)} {label}", fontsize=9.5, va="center", fontweight="bold")
    strip.set_xlim(-0.8, len(days) - 0.2)
    strip.set_ylim(0.2, 1.2)
    strip.set_yticks([])
    strip.spines["bottom"].set_visible(False)
    mondays = [i for i, d in enumerate(days) if d.day.weekday() == 0]
    strip.set_xticks(mondays, [f"{days[i].day.day} {days[i].day:%b}" for i in mondays])
    return fig


FAULT_PATTERNS = {
    "rows": r"development fold ([\d,]+) rows over",
    "non-session day": r"(\d+) rows on a non-session brief date",
    "stored twice": r"\d+ duplicate ticker-session groups \((\d+) rows\)",
    "wrong resolution day": r"(\d+) with a resolution date other than 5 sessions on",
    "unresolvable": r"\(\d+ rows\), (\d+) UNRESOLVABLE",
}


def contract_faults(text: str) -> dict[str, int]:
    """The development fold's row and fault counts, read from section 1 of the evaluation contract."""
    counts = {}
    for name, pattern in FAULT_PATTERNS.items():
        found = re.findall(pattern, text)
        if len(found) != 1:
            fail(f"the evaluation contract states the count '{name}' {len(found)} times, expected once")
        counts[name] = int(found[0].replace(",", ""))
    return counts


def fault_shares() -> list[tuple[str, int, int, int, int]]:
    """Per fault: label, development count and rows, later-block count and rows."""
    if not CONTRACT_FILE.is_file():
        fail(f"missing {CONTRACT_FILE.relative_to(ROOT).as_posix()}")
    old = contract_faults(CONTRACT_FILE.read_text(encoding="utf-8"))
    new = {metric: n for metric, (_, n) in contract_rows().items()}
    pairs = (
        ("Dated on a day the\nmarket was closed", "non-session day", "non_session_brief_date"),
        ("Same stock and day\nstored twice", "stored twice", "duplicate_rows"),
        ("Scored on the\nwrong day", "wrong resolution day", "resolution_not_5_sessions"),
        ("Never got a\nusable outcome", "unresolvable", "unresolvable"),
    )
    return [(label, old[a], old["rows"], new[b], new["rows"]) for label, a, b in pairs]


@_themed
def fig_data_faults() -> Figure:
    faults = fault_shares()
    fig = plt.figure(figsize=(9.8, 4.3))
    card_ground(fig)
    note_line(
        fig, "Counts from the evaluation contract and its scored rows, not a sample. One row can carry several faults."
    )
    panel_title(
        fig,
        0.035,
        "Share of stored rows with each fault, before and after",
        f"grey: development store, {faults[0][2]:,} rows; coloured: the later block, {faults[0][4]} rows",
    )
    ax = panel(fig, (0.21, 0.16, 0.74, 0.63), "x")
    for y, (label, old, old_rows, new, new_rows) in zip(range(len(faults) - 1, -1, -1), faults, strict=True):
        start, end = old / old_rows, new / new_rows
        better = end < start
        colour = role("emerald" if better else "ruby")
        ax.plot((start, end), (y, y), color=colour, linewidth=2.2, zorder=2)
        ax.scatter([start], [y], s=105, color=role("grey"), zorder=3)
        ax.scatter([end], [y], s=105, color=colour, zorder=3)
        ax.text(-0.02, y, label, ha="right", va="center", fontsize=9.5, clip_on=False)
        old_text, new_text = f"{percent(start)} ({old})", f"{percent(end)} ({new})"
        ax.text(
            start + (0.007 if better else -0.007),
            y,
            old_text,
            ha="left" if better else "right",
            va="center",
            fontsize=9.5,
        )
        ax.text(
            end + (0.004 if better else 0.007), y + (0.2 if better else 0), new_text, va="center", fontsize=9.5,
            fontweight="bold", color=colour,
        )  # fmt: skip
    ax.set_xlim(-0.008, 0.33)
    ax.set_ylim(-0.5, 3.5)
    ax.set_yticks([])
    ax.set_xticks([0, 0.1, 0.2, 0.3])
    ax.xaxis.set_major_formatter(FuncFormatter(percent))
    return fig


# --- what the model learns from: eight charts on data explored before the 0.5.0 bench ---

OLD_PRICES = "Real prices, 2015 to 2022, names chosen in 2026, so failed companies are missing."
SYNTHETIC = "Synthetic data with a planted signal, 8 universes of 25 tickers, seeds 6000 to 6007."


def explored(name: str, **match: str) -> list[dict[str, str]]:
    """Rows of docs/data/explore_<name>.csv whose columns equal `match`."""
    path = DATA_DIR / f"explore_{name}.csv"
    if not path.is_file():
        fail(f"missing data file {path.relative_to(ROOT).as_posix()}")
    rows = csv.DictReader(path.read_text(encoding="utf-8").splitlines())
    found = [r for r in rows if all(r[k] == v for k, v in match.items())]
    if not found:
        fail(f"{path.name} has no row for {match}")
    return found


def numbers(rows: list[dict[str, str]], column: str) -> list[float]:
    return [float(r[column]) for r in rows]


@_themed
def fig_real_models() -> Figure:
    fig = plt.figure(figsize=(9.8, 4.4))
    card_ground(fig)
    note_line(fig, f"{OLD_PRICES} Mid-2018 on. Used to choose settings, so not a test.")
    panel_title(fig, 0.035, "Gain over always quoting the past up-rate", "log loss; left of the line is worse")
    left = panel(fig, (0.235, 0.17, 0.3, 0.63), "x")
    left.axvline(0, color=PALETTE["dark"], linewidth=1.4)
    for i, row in enumerate(explored("real_models")):
        gain = float(row["gain_over_up_rate"])
        colour = role("ruby" if i == 0 else "violet")
        interval_dot(left, gain, float(row["interval_low"]), float(row["interval_high"]), -i, colour)
        left.text(-0.112, -i, row["model"], ha="right", va="center", fontsize=9.5, clip_on=False)
        side = "center" if i == 0 else "right"
        left.text(gain, 0.2 - i, f"{gain:+.3f}", ha=side, fontsize=9.5, fontweight="bold")
    left.set_xlim(-0.108, 0.015)
    left.set_ylim(-3.5, 0.6)
    left.set_yticks([])
    left.set_xticks([-0.1, -0.05, 0])

    panel_title(fig, 0.6, "What the model said, and what happened", "share of prices that rose")
    right = panel(fig, (0.65, 0.17, 0.31, 0.63), "y")
    bands = explored("real_bands")
    right.plot((0.1, 0.9), (0.1, 0.9), color=role("grey"), linewidth=1.4, linestyle=(0, (5, 3)))
    said, rose = numbers(bands, "mean_prob"), numbers(bands, "up_rate")
    right.plot(said, rose, color=role("ruby"), linewidth=2, marker="o", markersize=8)
    right.text(0.66, 0.76, "if it were right", ha="right", fontsize=9.5, color=PALETTE["muted"])
    right.text(0.17, 0.57, "what happened", fontsize=9.5, fontweight="bold")
    right.set_xlabel("the model's up probability", fontsize=9.5)
    right.set_xlim(0.1, 0.9)
    right.set_ylim(0.1, 0.9)
    for axis in (right.xaxis, right.yaxis):
        axis.set_ticks([0.2, 0.4, 0.6, 0.8])
        axis.set_major_formatter(FuncFormatter(percent))
    return fig


@_themed
def fig_price_level() -> Figure:
    fig = plt.figure(figsize=(9.8, 3.7))
    card_ground(fig)
    note_line(fig, "Closing prices of 50 names, May to 3 November 2026, frozen copy. Days shuffled 40 times.")
    for x, days, heading, colour in (
        (0.05, "real order", "Real order of days", role("violet")),
        (0.54, "shuffled", "Days shuffled, nothing left to predict", role("grey")),
    ):
        rows = explored("price_level", days=days)
        negative, mean = float(rows[0]["share_negative"]), float(rows[0]["mean"])
        panel_title(fig, x - 0.015, heading, f"{percent(negative)} of the correlations are negative, mean {mean:.2f}")
        ax = panel(fig, (x, 0.24, 0.41, 0.5))
        middles = [(float(r["low"]) + float(r["high"])) / 2 for r in rows]
        ax.bar(middles, [int(r["count"]) / int(r["total"]) for r in rows], 0.072, color=colour)
        ax.axvline(0, color=PALETTE["dark"], linewidth=1.4)
        ax.set_xlim(-0.8, 0.4)
        ax.set_ylim(0, 0.36)
        ax.set_yticks([])
        ax.set_xticks([-0.8, -0.4, 0, 0.4])
        ax.set_xlabel("price level against the next five sessions, within a name", fontsize=9)
    return fig


@_themed
def fig_signal_years() -> Figure:
    fig = plt.figure(figsize=(9.8, 4.0))
    card_ground(fig)
    note_line(fig, f"{OLD_PRICES} 95% intervals use blocks of 20 sessions.")
    panel_title(
        fig, 0.035, "Five signals, by period", "rank correlation with the next five-session price change, across names"
    )
    ax = panel(fig, (0.255, 0.13, 0.49, 0.58))
    side = panel(fig, (0.78, 0.13, 0.185, 0.58), "x")
    rows = explored("signal_years")
    signals = list(dict.fromkeys(r["signal"] for r in rows))
    periods = [r["period"] for r in rows if r["signal"] == signals[0]][:-1]
    for i, signal in enumerate(signals):
        *cells, whole = (r for r in rows if r["signal"] == signal)
        ax.text(
            -0.65, -i, signal.replace("return,", "price change,"), ha="right", va="center", fontsize=9.5, clip_on=False
        )
        for j, value in enumerate(numbers(cells, "rank_correlation")):
            x = j + (0.12 if j else 0)
            colour = role("amber" if value < 0 else "violet")
            strength = 0.55 * min(abs(value) / 0.16, 1.0)
            ax.add_patch(plt.Rectangle((x - 0.47, -i - 0.45), 0.94, 0.9, color=colour, alpha=strength, lw=0))
            ax.text(
                x, -i, f"{round(value, 2) + 0.0:+.2f}".replace("+0.00", "0.00"), ha="center", va="center", fontsize=9.5
            )
        mid, low, high = (float(whole[k]) for k in ("rank_correlation", "interval_low", "interval_high"))
        interval_dot(side, mid, low, high, -i, role("grey"))
    for j, period in enumerate(periods):
        label = period.replace(" to ", " to\n").replace(" 2026", "\n2026")
        ax.text(j + (0.12 if j else 0), 0.55, label, ha="center", va="bottom", fontsize=9, clip_on=False)
    side.text(0, 0.55, "2016 to 2022\n95% interval", ha="center", va="bottom", fontsize=9, clip_on=False)
    side.axvline(0, color=PALETTE["dark"], linewidth=1.4)
    ax.set_xlim(-0.6, len(periods) - 0.3)
    side.set_xlim(-0.15, 0.15)
    side.set_xticks([-0.1, 0, 0.1])
    ax.set_xticks([])
    for each in (ax, side):
        each.set_ylim(-len(signals) + 0.5, 0.5)
        each.set_yticks([])
    return fig


@_themed
def fig_rough_markets() -> Figure:
    fig = plt.figure(figsize=(9.8, 4.3))
    card_ground(fig)
    note_line(fig, f"{OLD_PRICES} One of 33 looks, so a lead to test.")
    panel_title(fig, 0.035, "By recent market volatility", "below zero, last week's losers bounce back")
    panel_title(fig, 0.56, "Rougher half of days, by year", "years with at least 15 such days")
    left = panel(fig, (0.075, 0.19, 0.42, 0.59), "y")
    for i, row in enumerate(explored("rough_markets", split="volatility fifth")):
        mid, low, high = (float(row[k]) for k in ("rank_correlation", "interval_low", "interval_high"))
        colour = role("amber" if high < 0 else "grey")
        left.plot((i, i), (low, high), color=colour, linewidth=2, solid_capstyle="round")
        left.scatter([i], [mid], s=95, color=colour, edgecolors=PALETTE["card"], linewidths=1.5, zorder=3)
        left.text(i + 0.13, mid, f"{mid:+.3f}", va="center", fontsize=9.5)
    left.set_xlim(-0.4, 4.7)
    left.set_xticks(range(5), ["calmest\nfifth", "", "middle", "", "roughest\nfifth"])
    right = panel(fig, (0.6, 0.19, 0.365, 0.59), "y")
    years = explored("rough_markets", split="rougher half of days")
    right.bar([int(r["group"]) for r in years], numbers(years, "rank_correlation"), 0.62, color=role("amber"))
    right.set_xticks([int(r["group"]) for r in years])
    for ax in (left, right):
        ax.axhline(0, color=PALETTE["dark"], linewidth=1.4)
        ax.set_ylim(-0.125, 0.085)
        ax.set_yticks([-0.1, -0.05, 0, 0.05])
    return fig


@_themed
def fig_feature_drift() -> Figure:
    fig = plt.figure(figsize=(9.8, 4.6))
    card_ground(fig)
    note_line(
        fig,
        "Real prices, 2015 to 2022, 36 names, windows of 640 sessions. Shuffled twice. 19 other raw columns are not drawn.",
    )
    for x, days, heading in (
        (0.075, "real order", "Real order of days"),
        (0.56, "shuffled", "Days shuffled, nothing to find"),
    ):
        panel_title(fig, x - 0.04, heading, "apparent strength of a feature, sign ignored")
        ax = panel(fig, (x, 0.2, 0.4, 0.59), "y")
        for kind, colour, marker in (("raw level", role("amber"), "s"), ("scale-free", role("violet"), "o")):
            rows = explored("drift", days=days, kind=kind)
            strength = [abs(v) for v in numbers(rows, "rank_correlation")]
            ax.scatter(
                numbers(rows, "drift"), strength, s=55, color=colour, marker=marker, edgecolors=PALETTE["card"],
                label={"raw level": "raw price and volume levels", "scale-free": "scale-free versions"}[kind],
            )  # fmt: skip
        ax.set_xlim(0, 1.95)
        ax.set_ylim(0, 0.2)
        ax.set_yticks([0.05, 0.1, 0.15])
        ax.set_xlabel("drift out of the training range, in standard deviations", fontsize=9)
        if x < 0.1:
            ax.legend(loc="upper left", fontsize=9, frameon=False, borderaxespad=0)
    return fig


@_themed
def fig_breadth() -> Figure:
    rows = explored("breadth")
    share, names = numbers(rows, "share_up"), int(rows[0]["names"])
    mean = statistics.fmean(share)
    half = Z95 * math.sqrt(0.25 / names)
    outside = sum(abs(s - mean) > half for s in share) / len(share)
    fig = plt.figure(figsize=(9.8, 3.9))
    card_ground(fig)
    note_line(fig, f"Closing prices of {names} names, May to 3 November 2026, frozen copy.")
    panel_title(
        fig, 0.035, f"Share of {names} names up five sessions later, by start date",
        f"grey: where 95% of days would fall if names were independent; {percent(outside)} of days fall outside",
    )  # fmt: skip
    ax = panel(fig, (0.075, 0.17, 0.89, 0.61), "y")
    ax.axhspan(mean - half, mean + half, color=PALETTE["gap"], alpha=0.6, linewidth=0)
    ax.plot(range(1, len(share) + 1), share, color=role("violet"), linewidth=2)
    for pick in (max, min):
        at = share.index(pick(share))
        ax.scatter([at + 1], [share[at]], s=50, color=role("violet"), zorder=3)
        ax.text(
            at + 1,
            share[at] + (0.04 if pick is max else -0.045),
            percent(share[at]),
            ha="center",
            va="center",
            fontsize=9.5,
            fontweight="bold",
        )
    starts = [i for i, r in enumerate(rows) if i == 0 or r["month"] != rows[i - 1]["month"]]
    ax.set_xticks(
        [i + 1 for i in starts], [date.fromisoformat(f"{rows[i]['month']}-01").strftime("%b") for i in starts]
    )
    ax.set_ylim(0.05, 0.93)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8])
    ax.yaxis.set_major_formatter(FuncFormatter(percent))
    return fig


@_themed
def fig_certainty() -> Figure:
    rows = explored("certainty")
    total = sum(int(r["rows"]) for r in rows)
    fig = plt.figure(figsize=(9.8, 4.3))
    card_ground(fig)
    note_line(
        fig, f"{total} resolved recorded rows, frozen copy, from 22 names on 41 dates, so they are not independent."
    )
    panel_title(
        fig, 0.035, "The model's own up probability, and how often the price then rose",
        "diamond: what the model said before calibration; dot: what happened",
    )  # fmt: skip
    ax = panel(fig, (0.075, 0.15, 0.89, 0.63), "y")
    for i, row in enumerate(rows):
        said, rose, n = float(row["mean_prob"]), int(row["rose"]), int(row["rows"])
        ax.plot((i, i), (said, rose / n), color=PALETTE["gap"], linewidth=5, solid_capstyle="round", zorder=1)
        ax.scatter([i], [said], s=95, color=role("amber"), marker="D", zorder=3)
        ax.scatter([i], [rose / n], s=120, color=role("violet"), zorder=3)
        near = abs(said - rose / n) <= 0.07
        shift = (0.075 if said > rose / n else -0.075) if near else 0
        ax.text(i + 0.13, rose / n, f"rose {rose} of {n}", va="center", fontsize=9.5, fontweight="bold")
        ax.text(i + 0.13, said + shift, f"said {percent(said)}", va="center", fontsize=9.5, color=PALETTE["muted"])
    ax.set_xlim(-0.4, 5.9)
    ax.set_ylim(-0.06, 1.1)
    ax.set_xticks(range(6), ["under 5%", "5 to 20%", "20 to 50%", "50 to 80%", "80 to 95%", "over 95%"])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.yaxis.set_major_formatter(FuncFormatter(percent))
    return fig


@_themed
def fig_memorising() -> Figure:
    fig = plt.figure(figsize=(9.8, 4.5))
    card_ground(fig)
    note_line(fig, f"{SYNTHETIC} Before calibration.")
    panel_title(fig, 0.035, "Growing one ticker's trees", "log loss; dashed: always quoting the past up-rate")
    panel_title(fig, 0.54, "More rows, then rows shared across names", "log loss on new rows, 200 trees or 37 columns")
    base = 0.6937
    left = panel(fig, (0.075, 0.19, 0.4, 0.59), "y")
    trees = explored("memory", panel="trees")
    x = [int(r["step"]) for r in trees]
    for column, colour, name in (("new_loss", role("ruby"), "new rows"), ("train_loss", role("grey"), "training rows")):
        y = numbers(trees, column)
        left.plot(x, y, color=colour, linewidth=2)
        left.scatter([x[-1]], [y[-1]], s=60, color=colour, zorder=3)
        left.text(x[-1], y[-1] + 0.05, f"{name} {y[-1]:.2f}", ha="right", fontsize=9.5, fontweight="bold")
    left.set_xscale("log")
    left.set_xlim(1, 260)
    left.set_ylim(0, 1.5)
    left.set_xticks([1, 10, 50, 200], ["1", "10", "50", "200"])
    left.minorticks_off()
    left.set_yticks([0, 0.5, 1])
    left.set_xlabel("trees (the released model has 200)", fontsize=9)
    right = panel(fig, (0.58, 0.19, 0.385, 0.59), "y")
    top = 2.7
    for model, name, colour, marker in (
        ("lgbm", "LightGBM", role("ruby"), "o"),
        ("logistic", "logistic", role("violet"), "s"),
    ):
        rows = explored("memory", panel="rows", model=model)
        values = numbers(rows, "new_loss")
        right.plot(
            range(len(rows)), [min(v, top - 0.1) for v in values], color=colour, linewidth=2, marker=marker,
            markersize=7, label=name,
        )  # fmt: skip
        if values[0] > top:
            right.text(0.13, top - 0.12, f"{values[0]:.2f}, off the scale", va="center", fontsize=9)
    steps = [r["step"].replace(" ", "\n") for r in rows]
    right.set_xticks(range(len(steps)), steps)
    right.set_xlim(-0.3, 5.3)
    right.set_ylim(0.4, top)
    right.set_yticks([0.5, 1, 1.5, 2, 2.5])
    right.axvspan(3.5, 5.3, color=PALETTE["gap"], alpha=0.35, linewidth=0)
    right.legend(loc="center right", bbox_to_anchor=(1, 0.62), fontsize=9.5, frameon=False)
    for ax in (left, right):
        ax.axhline(base, color=PALETTE["dark"], linewidth=1.2, linestyle=(0, (5, 3)))
    return fig


LADDER: tuple[tuple[str, str], ...] = (
    ("blend-v1", "Released blend"),
    ("pooled-lgbm", "Pooled LightGBM"),
    ("panel-raw", "New recipe, raw features"),
    ("panel-common", "Scale-free, one strength"),
    ("panel-v1", "panel-v1"),
)


def universe_gains(cell: str, arm: str) -> list[float]:
    """Log loss of the past up-rate minus that of `arm`, one number per synthetic universe."""
    path = DATA_DIR / "panel_universes.csv"
    if not path.is_file():
        fail(f"missing data file {path.relative_to(ROOT).as_posix()}")
    rows = [r for r in csv.DictReader(path.read_text(encoding="utf-8").splitlines()) if r["cell"] == cell]
    loss = {(r["arm"], r["universe"]): float(r["log_loss"]) for r in rows}
    found = sorted(u for a, u in loss if a == arm)
    if not found:
        fail(f"panel_universes.csv has no row for {arm} in the cell {cell}")
    return [loss["up-rate", u] - loss[arm, u] for u in found]


@_themed
def fig_model_ladder() -> Figure:
    fig = plt.figure(figsize=(9.8, 4.5))
    card_ground(fig)
    fig.text(
        0.035, 0.14 / 4.5, "Registered run, seeds 7000 to 7019. Small dots: one universe of 25 tickers. Large dots: mean.",
        fontsize=8.5, color=PALETTE["muted"],
    )  # fmt: skip
    panel_title(fig, 0.035, "A signal in every ticker", "gain in log loss over the past up-rate")
    panel_title(fig, 0.63, "Nothing to find", "same gain, finer scale; zero is the best to expect")
    axes = (panel(fig, (0.235, 0.17, 0.35, 0.61), "x"), panel(fig, (0.63, 0.17, 0.335, 0.61), "x"))
    for ax, cell in zip(axes, ("everywhere", "none"), strict=True):
        ax.axvline(0, color=PALETTE["dark"], linewidth=1.4)
        for i, (arm, name) in enumerate(LADDER):
            colour = role("ruby" if arm == "blend-v1" else "violet" if arm == "panel-v1" else "grey")
            gains = universe_gains(cell, arm)
            mean = statistics.fmean(gains)
            if ax is axes[0]:
                ax.text(-0.135, -i, name, ha="right", va="center", fontsize=9.5, clip_on=False)
            elif arm == "blend-v1":
                ax.text(-0.0305, 0, f"off the scale, mean {mean:+.3f}", va="center", fontsize=9.5)
                continue
            ax.scatter(gains, [-i] * len(gains), s=16, color=colour, alpha=0.55, linewidths=0, zorder=2)
            ax.scatter([mean], [-i], s=95, color=colour, edgecolors=PALETTE["card"], linewidths=1.5, zorder=3)
            value = f"{mean:+.3f}" if ax is axes[0] else f"{mean:+.4f}"
            ax.text(0.054 if ax is axes[0] else 0.0055, -i, value, va="center", fontsize=9.5, fontweight="bold")
        ax.set_ylim(-4.5, 0.6)
        ax.set_yticks([])
    axes[0].set_xlim(-0.13, 0.088)
    axes[0].set_xticks([-0.1, -0.05, 0, 0.05])
    axes[1].set_xlim(-0.031, 0.0125)
    axes[1].set_xticks([-0.03, -0.02, -0.01, 0])
    return fig


FIGURES: tuple[tuple[str, Callable[[], Figure]], ...] = (
    ("calibration.svg", fig_calibration),
    ("recommendation_hit_rate.svg", fig_recommendation),
    ("ml_gate.svg", fig_ml_gate),
    ("backtest_sharpe_distribution.svg", fig_sharpe),
    ("run_reliability.svg", fig_runs),
    ("llm_usage.svg", fig_llm),
    ("detection_curve_v3.svg", fig_detection_v3),
    ("cv_geometry.svg", fig_cv_geometry),
    ("hero_evidence.svg", fig_hero),
    ("answer.svg", fig_answer),
    ("routing.svg", fig_routing),
    ("calls_direction.svg", fig_calls_direction),
    ("gate_score_real_vs_noise.svg", fig_gate_scores),
    ("supplier_change.svg", fig_supplier_change),
    ("gate_pass_vs_refuse.svg", fig_gate_pass_refuse),
    ("stuck_fits.svg", fig_stuck_fits),
    ("data_faults.svg", fig_data_faults),
    ("real_models.svg", fig_real_models),
    ("price_level_shuffled.svg", fig_price_level),
    ("signal_by_year.svg", fig_signal_years),
    ("rough_markets.svg", fig_rough_markets),
    ("feature_drift.svg", fig_feature_drift),
    ("names_move_together.svg", fig_breadth),
    ("certainty.svg", fig_certainty),
    ("memorising.svg", fig_memorising),
    ("model_ladder.svg", fig_model_ladder),
) + ((("detection_curve.svg", fig_detection),) if (DATA_DIR / "detection_curve.csv").is_file() else ())


@_themed
def save(fig: Figure, path: Path) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="svg", metadata={"Date": None, "Creator": "build_figures"})
    plt.close(fig)
    data = buf.getvalue().replace(b"\r\n", b"\n")
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Regenerate report figures from docs/data.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output directory (default: docs/img)")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    if not (DATA_DIR / "detection_curve.csv").is_file():
        print("detection_curve.svg skipped: docs/data/detection_curve.csv is absent (run docs/report/run_control.py)")
    try:
        for name, build in FIGURES:
            for theme, target in (("light", name), ("dark", dark_name(name))):
                apply_theme(theme)
                print(f"{target} {save(build(), args.out / target)}")
        for theme, name in BANNER_NAMES.items():
            (args.out / name).write_text(fig_banner(theme), encoding="utf-8", newline="\n")
            print(name)
    finally:
        apply_theme("light")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except FigureDataError as error:
        raise SystemExit(str(error)) from error
