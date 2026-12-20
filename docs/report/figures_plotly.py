"""Plotly views of the life cycle stages and the scored evaluation aggregates, shared by the report page and the app.

Each view reads one CSV and draws it; nothing here runs a test, computes an interval or chooses a window. Every
figure carries its spec in layout.meta: label (P pre-registered, E exploratory), interval or the reason there is
none, n and its denominator, alt text, the traceability.json row and the producing function.
"""

from __future__ import annotations

import csv
import html
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import plotly.graph_objects as go
import plotly.io as pio

EVAL_BANNER = (
    "Exploratory evaluation: one out-of-sample block, reported as bounds and descriptives; "
    "no hypothesis test is reported for this fold."
)
BOUND_CAVEAT = (
    "These limits are sensitivity ranges under an assumed design effect and a normal approximation; "
    "with one block, their coverage has not been established."
)
TIMELINE_NOTE = (
    "The public issue documents when the digest was posted, not when the plan was final or when the rows were first "
    "opened."
)
REPRODUCIBILITY = (
    "From a fresh clone, the public build regenerates every figure and the report from the published aggregate CSVs, "
    "whose SHA-256 values are pinned in tests. It does not rerun the scoring or check the call-to-price pairing, "
    "whose inputs are private."
)
NO_INTERVAL_IN_SOURCE = "no interval: the source CSV holds counts only, and this module computes none"
STAGES = ("data and labels", "features and EDA", "model and gate", "evaluation", "backtest", "release")
# Okabe-Ito, safe under the common colour-vision deficiencies.
PALETTE = {"blue": "#0072B2", "orange": "#E69F00", "vermillion": "#D55E00", "grey": "#999999", "green": "#009E73"}
CONTRACT_COLUMNS = ("row", "metric", "n", "estimate", "interval_low", "interval_high", "method", "label")
FONT = {"family": "DejaVu Sans, Arial, sans-serif", "size": 13}


def read_csv(path: Path, columns: tuple[str, ...]) -> list[dict[str, str]]:
    reader = csv.DictReader(path.read_text(encoding="utf-8").splitlines())
    if tuple(reader.fieldnames or ()) != columns:
        raise ValueError(f"{path.name}: expected header {','.join(columns)}, found {','.join(reader.fieldnames or ())}")
    return list(reader)


def finish(
    fig: go.Figure,
    *,
    title: str,
    n: int | str,
    denominator: str,
    label: str,
    interval: str,
    alt: str,
    trace_row: str,
    producer: str,
    columns: tuple[str, ...],
    y_title: str,
) -> go.Figure:
    fig.update_layout(
        title={"text": f"{title} [{label}]<br><sup>n = {n}; denominator: {denominator}</sup>"},
        yaxis_title=y_title,
        font=FONT,
        template="simple_white",
        legend={"orientation": "h", "y": -0.2},
        meta={
            "label": label,
            "interval": interval,
            "n": n,
            "denominator": denominator,
            "alt": alt,
            "trace_row": trace_row,
            "producing_function": f"docs/report/figures_plotly.py::{producer}",
            "columns": list(columns),
        },
    )
    return fig


def interval_bars(estimates: list[float], lows: list[float], highs: list[float]) -> dict[str, object]:
    return {
        "type": "data",
        "symmetric": False,
        "array": [h - e for e, h in zip(estimates, highs, strict=True)],
        "arrayminus": [e - lo for e, lo in zip(estimates, lows, strict=True)],
    }


def fig_label_coverage(path: Path) -> go.Figure:
    src = read_csv(path, ("recommendation", "n_rows", "n_resolved", "n_synth_correct"))
    x = [r["recommendation"] for r in src]
    fig = go.Figure(
        [
            go.Bar(name="brief rows", x=x, y=[int(r["n_rows"]) for r in src], marker_color=PALETTE["grey"]),
            go.Bar(name="resolved label", x=x, y=[int(r["n_resolved"]) for r in src], marker_color=PALETTE["blue"]),
        ]
    )
    return finish(
        fig,
        title="Rows and resolved labels by recommendation",
        n=sum(int(r["n_rows"]) for r in src),
        denominator="brief rows",
        label="E",
        interval=NO_INTERVAL_IN_SOURCE,
        alt="Grouped bars: for each recommendation, the brief rows and how many have a resolved label; HOLD has none.",
        trace_row="docs/img/recommendation_hit_rate.svg",
        producer="fig_label_coverage",
        columns=("recommendation", "n_rows", "n_resolved"),
        y_title="rows",
    )


def fig_synthetic_detection(path: Path) -> go.Figure:
    src = read_csv(
        path,
        (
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
    )
    fig = go.Figure(
        go.Scatter(
            x=[float(r["signal"]) for r in src],
            y=[float(r["model_balanced_accuracy"]) for r in src],
            mode="markers",
            marker={"color": PALETTE["blue"], "opacity": 0.5},
            name="one seed",
        )
    )
    fig.update_xaxes(title="planted signal strength")
    return finish(
        fig,
        title="Synthetic path: out-of-sample balanced accuracy by planted signal",
        n=len(src),
        denominator="seeded synthetic runs",
        label="P",
        interval="no interval: each point is one seed, so the spread is drawn instead",
        alt="Scatter of out-of-sample balanced accuracy against planted signal strength, one point per seeded run.",
        trace_row="docs/img/detection_curve_v3.svg",
        producer="fig_synthetic_detection",
        columns=("signal", "model_balanced_accuracy"),
        y_title="balanced accuracy",
    )


def fig_ml_gate(path: Path) -> go.Figure:
    src = read_csv(path, ("cv_f1_bin", "n_rows", "n_skipped", "n_ml_resolved", "n_ml_correct"))
    x = [r["cv_f1_bin"] for r in src]
    fig = go.Figure(
        [
            go.Bar(name="gate skipped", x=x, y=[int(r["n_skipped"]) for r in src], marker_color=PALETTE["grey"]),
            go.Bar(
                name="gate passed",
                x=x,
                y=[int(r["n_rows"]) - int(r["n_skipped"]) for r in src],
                marker_color=PALETTE["orange"],
            ),
        ]
    )
    fig.update_layout(barmode="stack")
    fig.update_xaxes(title="cross-validated F1 bin", type="category")
    return finish(
        fig,
        title="ML gate decisions by cross-validated F1",
        n=sum(int(r["n_rows"]) for r in src),
        denominator="rows reaching the gate",
        label="E",
        interval=NO_INTERVAL_IN_SOURCE,
        alt="Stacked bars by cross-validated F1 bin: rows the gate skipped and rows it passed.",
        trace_row="docs/img/ml_gate.svg",
        producer="fig_ml_gate",
        columns=("cv_f1_bin", "n_rows", "n_skipped"),
        y_title="rows",
    )


def fig_calibration(path: Path) -> go.Figure:
    src = read_csv(path, ("conviction_bin", "n_resolved", "n_correct"))
    fig = go.Figure(
        go.Bar(
            x=[r["conviction_bin"] for r in src],
            y=[int(r["n_correct"]) / int(r["n_resolved"]) for r in src],
            text=[f"{r['n_correct']}/{r['n_resolved']}" for r in src],
            marker_color=PALETTE["blue"],
            name="hit rate",
        )
    )
    fig.update_xaxes(title="conviction bin", type="category")
    return finish(
        fig,
        title="Hit rate by conviction bin",
        n=sum(int(r["n_resolved"]) for r in src),
        denominator="resolved calls of the development sample",
        label="E",
        interval="no interval: the source CSV holds counts only; the static report prints the Wilson intervals",
        alt="Bars of hit rate by conviction bin, each labelled with correct over resolved calls.",
        trace_row="docs/img/calibration.svg",
        producer="fig_calibration",
        columns=("conviction_bin", "n_resolved", "n_correct"),
        y_title="hit rate",
    )


def fig_sharpe(path: Path) -> go.Figure:
    src = sorted(read_csv(path, ("sharpe_bin", "n_rows")), key=lambda r: float(r["sharpe_bin"]))
    fig = go.Figure(
        go.Bar(x=[r["sharpe_bin"] for r in src], y=[int(r["n_rows"]) for r in src], marker_color=PALETTE["blue"])
    )
    fig.update_xaxes(title="Sharpe ratio bin", type="category")
    return finish(
        fig,
        title="Backtest Sharpe ratio distribution",
        n=sum(int(r["n_rows"]) for r in src),
        denominator="backtested rows",
        label="E",
        interval=NO_INTERVAL_IN_SOURCE,
        alt="Histogram of backtest Sharpe ratios in half-unit bins, ordered from lowest to highest.",
        trace_row="docs/img/backtest_sharpe_distribution.svg",
        producer="fig_sharpe",
        columns=("sharpe_bin", "n_rows"),
        y_title="rows",
    )


def fig_run_outcomes(path: Path) -> go.Figure:
    counts = Counter(r["outcome"] for r in read_csv(path, ("run_date", "outcome", "exit_code")))
    fig = go.Figure(go.Bar(x=list(counts), y=list(counts.values()), marker_color=PALETTE["blue"]))
    return finish(
        fig,
        title="Pipeline run outcomes",
        n=sum(counts.values()),
        denominator="logged runs",
        label="E",
        interval=NO_INTERVAL_IN_SOURCE,
        alt="Bars counting logged pipeline runs by outcome; the run dates are not drawn.",
        trace_row="docs/img/run_reliability.svg",
        producer="fig_run_outcomes",
        columns=("outcome",),
        y_title="runs",
    )


def trace_id(producer: str) -> str:
    return f"docs/report/figures_plotly.py::{producer}"


def rate_view(path: Path, key: str, title: str, denominator: str, alt: str, producer: str) -> go.Figure:
    src = read_csv(path, (key, "n_rows", "n_correct"))
    fig = go.Figure(
        go.Bar(
            x=[r[key] for r in src],
            y=[float(r["n_correct"]) / int(r["n_rows"]) for r in src],
            text=[f"{r['n_correct']}/{r['n_rows']}" for r in src],
            marker_color=PALETTE["blue"],
        )
    )
    fig.update_xaxes(type="category")
    return finish(
        fig,
        title=title,
        n=max(int(r["n_rows"]) for r in src),
        denominator=denominator,
        label="E",
        interval="no interval: the file holds counts only; the hit-rate interval is in the row 2 bound view",
        alt=alt,
        trace_row=trace_id(producer),
        producer=producer,
        columns=(key, "n_rows", "n_correct"),
        y_title="hit rate",
    )


def fig_baselines(path: Path) -> go.Figure:
    return rate_view(
        path,
        "baseline",
        "Hit rate of the calls and of each baseline on the same rows",
        "eligible called rows of the out-of-sample fold",
        "Bars of hit rate for the calls and for each baseline, each labelled with its correct count over the rows; "
        "the random baselines carry expected counts.",
        "fig_baselines",
    )


def fig_gate_value(path: Path) -> go.Figure:
    return rate_view(
        path,
        "gate_state",
        "Hit rate of the calls by gate state",
        "out-of-sample rows with a gate output",
        "Bars of hit rate for the call alone and for the calls the gate confirms, opposes or abstains on.",
        "fig_gate_value",
    )


def fig_risk_coverage(path: Path) -> go.Figure:
    return rate_view(
        path,
        "coverage_bin",
        "Hit rate of the calls kept at each coverage",
        "out-of-sample rows with a gate output",
        "Bars of hit rate among the calls kept when the gate's most confident share of rows is kept.",
        "fig_risk_coverage",
    )


def fig_contract_rows(path: Path) -> go.Figure:
    src = read_csv(path, CONTRACT_COLUMNS)
    fig = go.Figure(
        go.Table(
            header={"values": list(CONTRACT_COLUMNS)},
            cells={"values": [[r[c] for r in src] for c in CONTRACT_COLUMNS], "align": "left"},
        )
    )
    return finish(
        fig,
        title="Contract rows of the out-of-sample fold, as scored",
        n="per row, column n",
        denominator="the population the contract names for each row",
        label="E",
        interval="from the file where given; an empty cell means none was computed, and the method column says why",
        alt="Table of every scored contract row with its metric, n, estimate, interval, method and label.",
        trace_row=trace_id("fig_contract_rows"),
        producer="fig_contract_rows",
        columns=CONTRACT_COLUMNS,
        y_title="",
    )


def fig_design_effect(path: Path) -> go.Figure:
    columns = ("design_effect_estimate", "interval_low", "interval_high", "n_blocks")
    (src,) = read_csv(path, columns)
    est = float(src["design_effect_estimate"])
    has_interval = src["interval_low"] != "" and src["interval_high"] != ""
    trace = go.Scatter(x=["development fold"], y=[est], mode="markers", marker={"color": PALETTE["blue"], "size": 10})
    if has_interval:
        trace.error_y = interval_bars([est], [float(src["interval_low"])], [float(src["interval_high"])])
    fig = go.Figure(trace)
    return finish(
        fig,
        title="Estimated design effect of the row 1 score",
        n=int(src["n_blocks"]),
        denominator="20-session blocks of the development fold",
        label="E",
        interval=(
            "from the file (interval_low, interval_high)"
            if has_interval
            else f"no interval: the file leaves it empty; {src['n_blocks']} blocks is below the 6-block floor, so the "
            "estimate is unreliable"
        ),
        alt="One point: the estimated design effect of the row 1 score over the development fold.",
        trace_row=trace_id("fig_design_effect"),
        producer="fig_design_effect",
        columns=columns,
        y_title="design effect",
    )


EDGE_COLUMNS = (
    "design_effect",
    "comparison",
    "estimate",
    "interval_low",
    "interval_high",
    "largest_edge_excluded",
    "power_at_0_55",
)


def bound_view(
    path: Path, contract_rows: Path, row: str, title: str, y_title: str, alt: str, producer: str
) -> go.Figure:
    src = [r for r in read_csv(path, EDGE_COLUMNS) if r["comparison"].startswith(f"row {row} ")]
    contract = next(r for r in read_csv(contract_rows, CONTRACT_COLUMNS) if r["row"] == row)
    est = [float(r["estimate"]) for r in src]
    fig = go.Figure(
        go.Scatter(
            name=src[0]["comparison"],
            x=[f"D = {r['design_effect']}" for r in src],
            y=est,
            error_y=interval_bars(
                est, [float(r["interval_low"]) for r in src], [float(r["interval_high"]) for r in src]
            ),
            customdata=[[r["largest_edge_excluded"], r["power_at_0_55"] or "not given"] for r in src],
            hovertemplate="%{y}<br>largest edge excluded %{customdata[0]}<br>power at 0.55 %{customdata[1]}",
            mode="markers",
            marker={"color": PALETTE["blue"], "size": 9},
        )
    )
    fig.update_xaxes(title="design effect D", type="category")
    return finish(
        fig,
        title=title,
        n=int(contract["n"]),
        denominator=f"eligible called rows of the out-of-sample fold (contract row {row})",
        label="E",
        interval="from the file (interval_low, interval_high); largest edge excluded and power in the hover text",
        alt=alt,
        trace_row=trace_id(producer),
        producer=producer,
        columns=EDGE_COLUMNS + ("row", "n"),
        y_title=y_title,
    )


def fig_edge_bounds(path: Path, contract_rows: Path) -> go.Figure:
    return bound_view(
        path,
        contract_rows,
        "1",
        "Row 1 bound: mean of the date-centred score with its interval at each design effect",
        "row 1 mean (date-centred score units)",
        "Row 1 mean with its interval at design effects 1, 2, 5 and 10; means above each upper limit are ruled out "
        "at 95 percent under that D.",
        "fig_edge_bounds",
    )


def fig_hit_rate_bounds(path: Path, contract_rows: Path) -> go.Figure:
    return bound_view(
        path,
        contract_rows,
        "2",
        "Row 2 bound: hit rate with its Wilson interval at each design effect",
        "hit rate",
        "Hit rate with its Wilson interval at effective size n / D for design effects 1, 2, 5 and 10; the hover "
        "gives the power to detect 0.55.",
        "fig_hit_rate_bounds",
    )


View = Callable[..., go.Figure]
BOUND_VIEWS: tuple[View, ...] = (fig_edge_bounds, fig_hit_rate_bounds)


def stage_views(stage: str, data_dir: Path, eval_dir: Path) -> list[tuple[View, tuple[Path, ...]]]:
    """The views of one stage in page order; the evaluation stage leads with the row 1 bound."""
    bounds = (eval_dir / "eval_edge_bounds.csv", eval_dir / "eval_contract_rows.csv")
    views: dict[str, list[tuple[View, tuple[Path, ...]]]] = {
        "data and labels": [(fig_label_coverage, (data_dir / "eval_recommendation.csv",))],
        "features and EDA": [(fig_synthetic_detection, (data_dir / "detection_curve_v3.csv",))],
        "model and gate": [(fig_ml_gate, (data_dir / "eval_ml_gate.csv",))],
        "evaluation": [
            (fig_edge_bounds, bounds),
            (fig_hit_rate_bounds, bounds),
            (fig_contract_rows, (eval_dir / "eval_contract_rows.csv",)),
            (fig_baselines, (eval_dir / "eval_baselines.csv",)),
            (fig_gate_value, (eval_dir / "eval_gate_value.csv",)),
            (fig_risk_coverage, (eval_dir / "eval_risk_coverage.csv",)),
            (fig_design_effect, (eval_dir / "eval_design_effect.csv",)),
            (fig_calibration, (data_dir / "eval_calibration.csv",)),
        ],
        "backtest": [(fig_sharpe, (data_dir / "eval_backtest_sharpe.csv",))],
        "release": [(fig_run_outcomes, (data_dir / "run_history.csv",))],
    }
    return views[stage]


def to_html(fig: go.Figure, div_id: str) -> str:
    """Deterministic fragment: plotly.js is served separately, and the fixed div_id replaces Plotly's random one."""
    body = pio.to_html(fig, include_plotlyjs=False, full_html=False, div_id=div_id, config={"displaylogo": False})
    return f'<figure role="img" aria-label="{html.escape(fig.layout.meta["alt"])}">{body}</figure>'
