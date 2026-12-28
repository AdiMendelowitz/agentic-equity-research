"""From checkpoints to the CSVs of design section 8.

tables() reads checkpoints into per-universe and long-format rows; derive() computes P1 to P6 and the null check from
the written CSVs alone, so that the reproduce script can rebuild them without any checkpoint.
"""

import csv
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from aer.bench import arms, checkpoint, harness, manifest, policies, protocol, stats, universe

# Design section 4: s03-hom unless the pilot's G1 coverage moves it (harness.p6_cell). Set before the digest.
P6_CELL = "s03-hom"
P6_MIN_CALLS = 50
P6_MIN_UNIVERSES = 10
GAP_LIMIT = 0.05
CLIP = 1e-6
AGE_BINS = ((5, 9), (10, 24), (25, 59), (60, 109), (110, 400))
COVERAGES = tuple(k / 10 for k in range(1, 11))
N_BINS = 10
Q_ARMS = {
    "q1": (*(f"blend-v1@{c}" for c in protocol.CADENCES), "blend-v1-allrows@20", "B4", "blend-v1-allrows@250"),
    "q2": ("B0", "B1", "B2", "B3", "B4", "B5", "B6", *(f"B4-no-{family}" for family in arms.FAMILIES)),
    "q3": ("lgbm-raw", "B3", "B2", "logistic-cal", "blend-raw", "B4"),
}
NULL_CELL = "s00"
NULL_ARMS = ("B1", "B2", "B3", "B4", "B5", "B6")


def log_loss(prob: np.ndarray, label: np.ndarray) -> float:
    p = np.clip(prob, CLIP, 1 - CLIP)
    return float(-np.mean(np.where(label == 1, np.log(p), np.log1p(-p))))


def brier(prob: np.ndarray, label: np.ndarray) -> float:
    return float(np.mean((prob - label) ** 2))


def age_bins(age: np.ndarray, prob: np.ndarray, label: np.ndarray) -> list[tuple[str, int, float]]:
    """(bin, n, log loss) for every bin that holds a session."""
    if age.min() < AGE_BINS[0][0] or age.max() > AGE_BINS[-1][1]:
        raise ValueError(f"fit age outside {AGE_BINS[0][0]} to {AGE_BINS[-1][1]}: {age.min()} to {age.max()}")
    out = []
    for low, high in AGE_BINS:
        inside = (age >= low) & (age <= high)
        if inside.any():
            out.append((f"{low}-{high}", int(inside.sum()), log_loss(prob[inside], label[inside])))
    return out


def _complete(path: Path, digest: str, cell: str, seed: int, size: protocol.Size) -> bool:
    """checkpoint.state without reading a probability: metadata and the arm column only."""
    try:
        with pq.ParquetFile(path) as file:
            meta = json.loads(file.schema_arrow.metadata[checkpoint._META])
            names = file.read(columns=["arm"]).column("arm").to_pylist()
    except Exception:  # any unreadable file is incomplete, whatever the reason
        return False
    n_arms, rows = harness.expected_counts(cell, size)
    expected = {"digest": digest, "cell": cell, "universe_seed": seed, "arms": n_arms, "rows": rows}
    named = set(names) == {spec.name for spec in arms.arm_specs(cell)}
    return checkpoint.matches(meta, expected) and len(names) == rows and named


def checkpoints(ckpt_root: Path, tree_root: Path, size: protocol.Size) -> dict[tuple[str, int], Path]:
    """The 100 checkpoints, or a refusal before any probability is read."""
    released = tree_root / "docs" / "bench" / "manifest-v1.txt"
    if not released.is_file() or released.read_bytes() != manifest.text(tree_root).encode():
        raise SystemExit(f"refused: {released} does not match the manifest of the current tree")
    digest = manifest.digest(tree_root)
    paths = {(c, s): checkpoint.path_for(ckpt_root, c, s) for c in universe.CELLS for s in universe.UNIVERSE_SEEDS}
    bad = [f"{c}/{s}" for (c, s), path in paths.items() if not _complete(path, digest, c, s, size)]
    if bad:
        raise SystemExit(
            f"refused: {len(bad)} of {len(paths)} checkpoints are missing, incomplete or from another manifest: "
            f"{', '.join(bad[:5])}"
        )
    return paths


def policy_rows(b4: pd.DataFrame, size: protocol.Size) -> tuple[list[dict], list[dict]]:
    """Q4 for one universe: one row per policy, and the risk-coverage points of G2 and G4."""
    b4 = b4.sort_values(["ticker", "session"], kind="stable")
    c_star = harness.g1_coverage({name: b4[name].to_numpy() for name in ("arm", "session", "gate")}, size)
    skip = len(protocol.matching_sessions(size))
    errors = dict.fromkeys(("G1", "G2", "G3", "G4"), 0)
    calls = dict.fromkeys(errors, 0)
    curve_errors, curve_calls = dict.fromkeys(COVERAGES, 0), dict.fromkeys(COVERAGES, 0)
    total = 0
    for _, rows in b4.groupby("ticker", sort=False):
        prob, label = rows["prob"].to_numpy(), rows["label"].to_numpy()
        window = protocol.WINDOW_START - int(rows["session"].iloc[0])
        p, y = prob[window:], label[window:]
        decided = {
            "G1": policies.gate_policy(p, rows["gate"].to_numpy()[window:]),
            "G2": policies.margin_policy(p, skip, c_star),
            "G3": policies.adaptive_conformal(prob, label, window, skip, c_star),
            "G4": policies.random_abstention(p),
        }
        for name, (call, up) in decided.items():
            errors[name] += int(np.sum((up[skip:] != y[skip:])[call[skip:]]))
            calls[name] += int(call[skip:].sum())
        wrong = decided["G4"][1][skip:] != y[skip:]
        for coverage in COVERAGES:
            call = policies.most_confident(p[skip:], coverage)
            curve_errors[coverage] += int(wrong[call].sum())
            curve_calls[coverage] += int(call.sum())
        total += len(p) - skip

    base = errors["G4"] / total
    risk = {
        "G2": [curve_errors[c] / curve_calls[c] for c in COVERAGES],
        "G4": [base] * len(COVERAGES),
    }
    realised = {"G2": [curve_calls[c] / total for c in COVERAGES], "G4": list(COVERAGES)}
    augrc = {
        name: float(np.trapezoid([0.0, *np.multiply(realised[name], risk[name])], [0.0, *realised[name]]))
        for name in risk
    }
    out = []
    for name in errors:
        coverage = c_star if name == "G4" else calls[name] / total
        out.append(
            {
                "policy": name,
                "c_star": c_star,
                "n_calls": c_star * total if name == "G4" else calls[name],
                "coverage": coverage,
                "selective_risk": errors[name] / calls[name] if calls[name] else math.nan,
                "coverage_gap": (calls["G3"] - calls["G1"]) / total if name == "G3" else math.nan,
                "augrc": augrc.get(name, math.nan),
            }
        )
    curve = [{"policy": n, "coverage": c, "risk": r} for n in risk for c, r in zip(COVERAGES, risk[n], strict=True)]
    return out, curve


def tables(paths: dict[tuple[str, int], Path], size: protocol.Size) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {n: [] for n in ("q1", "q2", "q3", "q4", "age_bins", "reliability", "risk_coverage")}
    pooled: dict[tuple[str, str], list[tuple[np.ndarray, np.ndarray]]] = {}
    fallbacks = dict.fromkeys(universe.CELLS, 0)
    for (cell, seed), path in paths.items():
        table = pq.read_table(path)
        fallbacks[cell] += json.loads(table.schema.metadata[checkpoint._META])["platt_fallbacks"]
        frame = table.to_pandas()
        scored = frame[frame["session"] >= protocol.WINDOW_START]
        by_arm = {name: rows for name, rows in scored.groupby("arm", sort=False)}
        base = brier(by_arm["B0"]["prob"].to_numpy(), by_arm["B0"]["label"].to_numpy())
        for question, names in Q_ARMS.items():
            for name in (n for n in names if n in by_arm):
                prob, label = by_arm[name]["prob"].to_numpy(), by_arm[name]["label"].to_numpy()
                score = brier(prob, label)
                key = {"cell": cell, "arm": name, "universe": seed}
                out[question].append(
                    {**key, "n": len(prob), "log_loss": log_loss(prob, label), "brier": score, "bss": 1 - score / base}
                )
                if question == "q1":
                    for bin_name, n, loss in age_bins(by_arm[name]["fit_age"].to_numpy(), prob, label):
                        out["age_bins"].append({**key, "age_bin": bin_name, "n": n, "log_loss": loss})
                if question == "q3":
                    pooled.setdefault((cell, name), []).append((prob, label))
        rows, curve = policy_rows(frame[frame["arm"] == "B4"], size)
        out["q4"] += [{"cell": cell, "universe": seed, **row} for row in rows]
        out["risk_coverage"] += [{"cell": cell, "universe": seed, **row} for row in curve]
    for row in out["q3"]:
        row["platt_fallbacks_cell"] = fallbacks[row["cell"]]  # over the cell's universes and every fit, not per arm
    for (cell, name), parts in pooled.items():
        prob, label = (np.concatenate(column) for column in zip(*parts, strict=True))
        for i, index in enumerate(np.array_split(np.argsort(prob, kind="stable"), N_BINS), 1):
            out["reliability"].append(
                {
                    "cell": cell,
                    "arm": name,
                    "bin": i,
                    "n": len(index),
                    "mean_prob": float(prob[index].mean()),
                    "up_rate": float(label[index].mean()),
                }
            )
    return out


def _cell_text(value: object) -> str:
    if isinstance(value, float):
        return "" if math.isnan(value) else repr(float(value))
    return str(value)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(rows[0])
        writer.writerows([_cell_text(v) for v in row.values()] for row in rows)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _number(text: str) -> float:
    return float(text) if text else math.nan


def _power(size_rows: list[dict[str, str]], primary: str, used: int) -> float:
    """The size check's power at the smallest effect of interest: normal, at the pilot proxy itself."""
    n = max((n for n in stats.SIZE_N[primary] if n <= used), default=None)
    for row in size_rows:
        if (row["primary"], row["distribution"]) == (primary, "normal") and int(row["n"]) == n:
            if float(row["sd_multiplier"]) == 1.0 and float(row["effect"]) == stats.SESOI[primary]:
                return float(row["rate"])
    return math.nan


def _primary_row(name: str, cell: str, first: str, second: str, d: np.ndarray, left_out: int, sesoi: float) -> dict:
    estimate, low, high, p = stats.contrast(d)
    sd = float(np.std(d, ddof=1))
    return {
        "primary": name,
        "cell": cell,
        "first": first,
        "second": second,
        "n_universes": len(d),
        "left_out": left_out,
        "estimate": estimate,
        "interval_low": low,
        "interval_high": high,
        "p_raw": p,
        "p_holm": math.nan,
        "holm_family": "",
        "sd": sd,
        "power_sesoi": math.nan,
        "power_observed_sd_diagnostic": stats.power_from_observed_sd(len(d), sd, sesoi),
        "sesoi": sesoi,
        "verdict": "",
        "interpretable": "",
        "note": "",
        "g3_calls_min": math.nan,  # P6 only
        "g3_calls_median": math.nan,
    }


def _untestable(name: str, cell: str, first: str, second: str, used: int, left_out: int, note: str) -> dict:
    row = dict.fromkeys(
        ("estimate", "interval_low", "interval_high", "p_raw", "p_holm", "holm_family", "sd", "power_sesoi"), math.nan
    )
    return {
        "primary": name,
        "cell": cell,
        "first": first,
        "second": second,
        "n_universes": used,
        "left_out": left_out,
        **row,
        "power_observed_sd_diagnostic": math.nan,
        "sesoi": stats.SESOI["P6"],
        "verdict": "not testable",
        "interpretable": "",
        "note": note,
        "g3_calls_min": math.nan,
        "g3_calls_median": math.nan,
    }


def _null_check(loss: dict[tuple[str, str, int], float]) -> list[dict]:
    rows: list[dict] = []
    for arm in NULL_ARMS:
        d = np.array([loss[NULL_CELL, "B0", s] - loss[NULL_CELL, arm, s] for s in universe.UNIVERSE_SEEDS])
        rows.append(
            {
                "cell": NULL_CELL,
                "arm": arm,
                "n_universes": len(d),
                "estimate": float(d.mean()),
                "p_raw": stats.one_sided_above(d, stats.NULL_TOLERANCE),
            }
        )
    for row, adjusted in zip(rows, stats.holm([r["p_raw"] for r in rows]), strict=True):
        row["p_holm"] = adjusted
        row["failed"] = "yes" if adjusted < stats.ALPHA else "no"
    return rows


def _p6(q4: dict[tuple[str, int, str], dict[str, str]]) -> list[dict]:
    """The registered contrast and, when testable, the exploratory sensitivity without the widest coverage gaps."""
    calls = {
        policy: {s: _number(q4[P6_CELL, s, policy]["n_calls"]) for s in universe.UNIVERSE_SEEDS}
        for policy in ("G1", "G3")
    }
    used = [s for s in universe.UNIVERSE_SEEDS if min(calls["G1"][s], calls["G3"][s]) >= P6_MIN_CALLS]
    few = sum(n < P6_MIN_CALLS for n in calls["G1"].values())
    left_out = len(universe.UNIVERSE_SEEDS) - len(used)
    reason = f"{few} with G1 under {P6_MIN_CALLS} calls, {left_out - few} more with G3 under {P6_MIN_CALLS} calls"
    g3 = list(calls["G3"].values())  # over every universe, used or not
    g3_counts = {"g3_calls_min": int(min(g3)), "g3_calls_median": float(np.median(g3))}
    if len(used) < P6_MIN_UNIVERSES:
        return [{**_untestable("P6", P6_CELL, "G3", "G1", len(used), left_out, reason), **g3_counts}]

    gaps = np.array([_number(q4[P6_CELL, s, "G3"]["coverage_gap"]) for s in used])

    def differences(seeds: list[int]) -> np.ndarray:
        return np.array(
            [
                _number(q4[P6_CELL, s, "G1"]["selective_risk"]) - _number(q4[P6_CELL, s, "G3"]["selective_risk"])
                for s in seeds
            ]
        )

    main = _primary_row("P6", P6_CELL, "G3", "G1", differences(used), left_out, stats.SESOI["P6"])
    main.update(g3_counts)
    main["note"] = reason if left_out else ""
    if np.median(np.abs(gaps)) > GAP_LIMIT:
        main["note"] = "; ".join(filter(None, ("coverage not matched", main["note"])))
    close = [s for s, gap in zip(used, gaps, strict=True) if abs(gap) <= GAP_LIMIT]
    name, excluded = "P6-gap-sensitivity", len(universe.UNIVERSE_SEEDS) - len(close)
    if len(close) < P6_MIN_UNIVERSES:
        extra = _untestable(name, P6_CELL, "G3", "G1", len(close), excluded, "exploratory")
    else:
        extra = _primary_row(name, P6_CELL, "G3", "G1", differences(close), excluded, stats.SESOI["P6"])
        extra["verdict"], extra["note"] = "exploratory", "exploratory"
    return [main, extra]


def derive(data_dir: Path, out_dir: Path, size_check: Path, proxy: dict | None = None) -> tuple[list[dict], list[dict]]:
    """Write bench_primary.csv and bench_null_check.csv from the per-universe CSVs in data_dir.

    With the pilot's proxy given, a testable primary that has one must get its registered power from the size check.
    """
    loss = {
        (r["cell"], r["arm"], int(r["universe"])): float(r["log_loss"])
        for question in Q_ARMS
        for r in read_csv(data_dir / f"bench_{question}.csv")
    }
    q4 = {(r["cell"], int(r["universe"]), r["policy"]): r for r in read_csv(data_dir / "bench_q4.csv")}
    size_rows = read_csv(size_check) if size_check.is_file() else []

    null = _null_check(loss)
    primaries = []
    for name, (cell, first, second) in harness._LOG_LOSS_PRIMARIES.items():
        d = np.array([loss[cell, second, s] - loss[cell, first, s] for s in universe.UNIVERSE_SEEDS])
        primaries.append(_primary_row(name, cell, first, second, d, 0, stats.SESOI[name]))
    primaries += _p6(q4)

    family = [r for r in primaries if r["primary"] in stats.SESOI and r["verdict"] != "not testable"]
    for row, adjusted in zip(family, stats.holm([r["p_raw"] for r in family]), strict=True):
        row["p_holm"], row["holm_family"] = adjusted, len(family)
        row["power_sesoi"] = _power(size_rows, row["primary"], row["n_universes"])
        if proxy and proxy.get(row["primary"]) is not None and math.isnan(row["power_sesoi"]):
            raise SystemExit(f"refused: {size_check} gives no registered power for {row['primary']}, which has a proxy")
        row["verdict"] = stats.verdict(adjusted, row["interval_low"], row["interval_high"], row["sesoi"])
    leaked = any(r["failed"] == "yes" for r in null)
    for row in primaries:
        row["interpretable"] = "no: null check failed" if leaked else "yes"

    write_csv(out_dir / "bench_null_check.csv", null)
    write_csv(out_dir / "bench_primary.csv", primaries)
    return primaries, null
