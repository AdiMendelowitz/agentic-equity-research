"""The four bench figures, light and dark, drawn from the bench CSVs alone."""

import io
from collections.abc import Callable
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.figure import Figure

from aer.bench import stats, universe
from aer.bench.analysis import AGE_BINS, read_csv

# Copied from PALETTES in docs/report/build_figures.py, so that the hashed figure code is self-contained; a test
# holds the two together.
PALETTES = {
    "light": {
        "dark": "#1F242B",
        "grey": "#5D6673",
        "blue": "#2E6F8E",
        "orange": "#6A4BA8",
        "purple": "#1F7258",
        "green": "#93602A",
    },
    "dark": {
        "dark": "#E3E7EC",
        "grey": "#9AA3AE",
        "blue": "#5FB0C9",
        "orange": "#a894d8",
        "purple": "#5BB894",
        "green": "#D1A15C",
    },
}


def _q1(data: Path, colours: dict[str, str]) -> Figure:
    rows = [r for r in read_csv(data / "bench_age_bins.csv") if r["cell"] == "s03-hom"]
    bins = [f"{low}-{high}" for low, high in AGE_BINS]
    fig = Figure(figsize=(9, 5), layout="constrained")
    ax = fig.subplots()
    for cadence, colour in ((20, "blue"), (60, "orange"), (250, "green")):
        for geometry, style in (("blend-v1", "--"), ("blend-v1-allrows", "-")):
            arm = "B4" if (geometry, cadence) == ("blend-v1-allrows", 60) else f"{geometry}@{cadence}"
            found = {b: [float(r["log_loss"]) for r in rows if r["arm"] == arm and r["age_bin"] == b] for b in bins}
            xs = [i for i, b in enumerate(bins) if found[b]]
            ax.plot(
                xs,
                [np.mean(found[bins[i]]) for i in xs],
                marker="o",
                linestyle=style,
                color=colours[colour],
                label=f"{geometry}, refit every {cadence}",
            )
    ax.set_xticks(range(len(bins)), bins)
    ax.set_xlabel("Sessions since the last training row")
    ax.set_ylabel("Log loss, mean over universes")
    ax.set_title("Log loss against time since fit, signal 0.3, homogeneous")
    ax.legend(frameon=False, fontsize=8)
    return fig


def _q2(data: Path, colours: dict[str, str]) -> Figure:
    """Each arm's log loss minus B4's, paired by universe; right of zero means B4 is better."""
    loss = {(r["cell"], r["arm"], r["universe"]): float(r["log_loss"]) for r in read_csv(data / "bench_q2.csv")}
    seeds = [str(s) for s in universe.UNIVERSE_SEEDS]
    names = list(dict.fromkeys(arm for _, arm, _ in loss if arm != "B4"))
    fig = Figure(figsize=(15, 5), layout="constrained")
    for ax, cell in zip(fig.subplots(1, len(universe.CELLS), sharey=True), universe.CELLS, strict=True):
        for y, arm in enumerate(names):
            if (cell, arm, seeds[0]) not in loss:
                continue
            d = np.array([loss[cell, arm, s] - loss[cell, "B4", s] for s in seeds])
            low, high = stats.bca(d, np.random.default_rng(stats.SEED))
            ax.plot((low, high), (y, y), color=colours["grey"], linewidth=1.4)
            ax.plot(d.mean(), y, marker="o", color=colours["blue"])
        ax.axvline(0, color=colours["dark"], linestyle="--", linewidth=1)
        ax.set_title(cell, fontsize=10)
        ax.set_yticks(range(len(names)), names)
    fig.supxlabel("Log loss of the arm minus log loss of B4, with 95% BCa intervals over universes")
    return fig


def _q3(data: Path, colours: dict[str, str]) -> Figure:
    rows = [r for r in read_csv(data / "bench_reliability.csv") if r["cell"] == "s03-hom"]
    panels = (("LightGBM", "lgbm-raw", "B3"), ("Logistic", "B2", "logistic-cal"), ("Blend", "blend-raw", "B4"))
    fig = Figure(figsize=(12, 4.6), layout="constrained")
    for ax, (title, raw, calibrated) in zip(fig.subplots(1, 3, sharex=True, sharey=True), panels, strict=True):
        ax.plot((0, 1), (0, 1), color=colours["grey"], linestyle="--", linewidth=1)
        for arm, label, colour in ((raw, "raw", "orange"), (calibrated, "calibrated", "blue")):
            points = [r for r in rows if r["arm"] == arm]
            ax.plot(
                [float(r["mean_prob"]) for r in points],
                [float(r["up_rate"]) for r in points],
                marker="o",
                color=colours[colour],
                label=label,
            )
        counts = sorted({int(r["n"]) for r in rows if r["arm"] == calibrated})
        ax.set_title(f"{title} ({' to '.join(f'{n:,}' for n in counts)} sessions per bin)", fontsize=10)
        ax.legend(frameon=False, fontsize=9)
    fig.supxlabel("Mean predicted up probability")
    fig.supylabel("Observed up rate")
    return fig


def _q4(data: Path, colours: dict[str, str]) -> Figure:
    rows = read_csv(data / "bench_risk_coverage.csv")
    fig = Figure(figsize=(15, 4), layout="constrained")
    for ax, cell in zip(fig.subplots(1, len(universe.CELLS), sharey=True), universe.CELLS, strict=True):
        for policy, label, colour in (("G2", "G2 margin", "blue"), ("G4", "G4 random", "grey")):
            points: dict[float, list[float]] = {}
            for r in rows:
                if (r["cell"], r["policy"]) == (cell, policy):
                    points.setdefault(float(r["coverage"]), []).append(float(r["risk"]))
            ax.plot(list(points), [np.mean(v) for v in points.values()], marker="o", color=colours[colour], label=label)
        ax.set_title(cell, fontsize=10)
        ax.legend(frameon=False, fontsize=8)
    fig.supxlabel("Coverage")
    fig.supylabel("Selective risk, mean over universes")
    return fig


FIGURES: tuple[tuple[str, Callable[[Path, dict[str, str]], Figure]], ...] = (
    ("q1_age", _q1),
    ("q2_arms", _q2),
    ("q3_reliability", _q3),
    ("q4_risk_coverage", _q4),
)


def render(data_dir: Path, img_dir: Path) -> list[Path]:
    img_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for theme, colours in PALETTES.items():
        ink, muted = colours["dark"], colours["grey"]
        ground = "none" if theme == "dark" else "#FFFFFF"
        rc: dict = {
            "svg.hashsalt": "bench-v1",
            "svg.fonttype": "none",
            "font.family": "DejaVu Sans",
            "text.color": ink,
            "axes.labelcolor": ink,
            "axes.titlecolor": ink,
            "axes.edgecolor": muted,
            "xtick.color": muted,
            "ytick.color": muted,
            "xtick.labelcolor": ink,
            "ytick.labelcolor": ink,
            "legend.labelcolor": ink,
            "figure.facecolor": ground,
            "axes.facecolor": ground,
            "savefig.facecolor": ground,
        }
        with matplotlib.rc_context(rc):
            for name, build in FIGURES:
                buffer = io.BytesIO()
                build(data_dir, colours).savefig(
                    buffer, format="svg", metadata={"Date": None, "Creator": "bench_analyse"}
                )
                path = img_dir / f"{name}{'.dark' if theme == 'dark' else ''}.svg"
                path.write_bytes(buffer.getvalue().replace(b"\r\n", b"\n"))
                written.append(path)
    return written
