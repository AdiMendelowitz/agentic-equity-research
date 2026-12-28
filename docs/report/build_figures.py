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
from aer.ml.constants import CV_TEST_SIZE_BARS, MIN_TRAINING_BARS, N_CV_SPLITS, PURGE_GAP_BARS  # noqa: E402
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
def fig_calibration() -> Figure:
    rows = sorted_by_bin(read_rows("eval_calibration.csv"), "conviction_bin")
    labels = [r["conviction_bin"] for r in rows]
    ns = [int(r["n_resolved"]) for r in rows]
    ks = [int(r["n_correct"]) for r in rows]
    mids = [bin_midpoint(label) for label in labels]
    numeric = all(m is not None for m in mids)
    xs = [float(m) for m in mids if m is not None] if numeric else [float(i) for i in range(len(labels))]
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    handles = [reference_line(ax)]
    if numeric:
        (ident,) = ax.plot(
            [0, 1], [0, 1], color=PALETTE["vermillion"], linewidth=1.2, linestyle="-.", label="perfect calibration"
        )
        handles.append(ident)
    else:
        ax.set_xticks(xs, labels)
    draw_rates(ax, xs, ks, ns)
    ax.set_ylim(0, 1.12)
    ax.set_xlabel("Conviction bin (as labelled in the data)")
    ax.set_ylabel("Hit rate (resolved calls)")
    ax.set_title(f"Hit rate by conviction bin with 95% Wilson intervals (n={sum(ns)} resolved)", fontsize=11)
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    add_legend(fig, handles + rate_handles())
    add_footer(fig)
    return fig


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
    ax.text(0.02, 0.5, "Roadmap item 4, release 0.5.0", fontsize=11, color=grey, va="center", style="italic")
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
