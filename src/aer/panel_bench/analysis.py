"""From checkpoints to the tables of the design, and from the tables to P1 to P5, the guard, S1, S2 and the verdict.

tables() reads checkpoints. derive() reads the written CSVs alone, so the reproduce script can rebuild the answers.
"""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score

from aer.bench import checkpoint, protocol, stats
from aer.bench.analysis import write_csv
from aer.evaluation.inference import MIN_BLOCKS
from aer.ml.panel import log_loss
from aer.panel_bench import arms, cells, harness

PREFIX = "panel_"
SESOI = {"P1": 0.010, "P2": 0.005, "P3": 0.005, "P4": 0.010, "P5": 0.005, "S1": 0.020}
GUARD_LIMIT = 0.002
HARM_LIMIT = 0.005  # S2
NULL_TOLERANCE = 0.0005
N_BINS = 10
POLICIES = ("always", "loss_gate", "f1_gate")


def _scores(rows: pd.DataFrame) -> dict[str, float]:
    prob, label = rows["prob"].to_numpy(), rows["label"].to_numpy()
    return {
        "n": len(rows),
        "log_loss": log_loss(prob, label),
        "brier": float(np.mean((prob - label) ** 2)),
        "auc": float(roc_auc_score(label, prob)),
        "mean_prob": float(prob.mean()),
        "up_rate": float(label.mean()),
    }


def tables(root: Path, size: protocol.Size, digest: str) -> dict[str, list[dict]]:
    states = harness.scan(root, size, digest)
    bad = [key for key, state in states.items() if state != "complete"]
    if bad:
        raise SystemExit(f"refused: {len(bad)} of {len(states)} universes are missing, unfinished or foreign")
    out: dict[str, list[dict]] = {name: [] for name in ("universes", "switch", "policies", "reliability")}
    pooled: dict[tuple[str, str], list[pd.DataFrame]] = {}
    for cell, seed in states:
        frame = pq.read_table(checkpoint.path_for(root, cell, seed)).to_pandas()
        for arm, rows in frame.groupby("arm", sort=False):
            key = {"cell": cell, "arm": str(arm), "universe": seed}
            fits = rows.groupby("origin")[["train_loss", "valid_loss"]].first().mean()
            out["universes"].append(
                {
                    **key,
                    **_scores(rows),
                    "train_loss": float(fits["train_loss"]),
                    "valid_loss": float(fits["valid_loss"]),
                }
            )
            pooled.setdefault((cell, str(arm)), []).append(rows[["prob", "label"]])
            if cells.CELLS[cell].switches_off:
                for period, part in rows.groupby(rows["session"] >= cells.SWITCH_SESSION):
                    out["switch"].append({**key, "period": "after" if period else "before", **_scores(part)})
        rows = frame[frame["arm"] == "panel-v1"]
        wrong = (rows["prob"] >= 0.5).astype(int) != rows["label"]
        for policy in POLICIES:
            called = np.ones(len(rows), dtype=bool) if policy == "always" else (rows[policy] == 1).to_numpy()
            out["policies"].append(
                {
                    "cell": cell,
                    "policy": policy,
                    "universe": seed,
                    "coverage": float(called.mean()),
                    "error_rate": float(wrong[called].mean()) if called.any() else math.nan,
                }
            )
    for (cell, arm), parts in pooled.items():
        rows = pd.concat(parts, ignore_index=True)
        prob, label = rows["prob"].to_numpy(), rows["label"].to_numpy()
        for i, index in enumerate(np.array_split(np.argsort(prob, kind="stable"), N_BINS), 1):
            mean, rate = float(prob[index].mean()), float(label[index].mean())
            out["reliability"].append(
                {"cell": cell, "arm": arm, "bin": i, "n": len(index), "mean_prob": mean, "up_rate": rate}
            )
    return out


def _gain(data: pd.DataFrame, cell: str, first: str, second: str, unit: str) -> np.ndarray:
    """Second arm's log loss minus the first's, per unit: positive favours the first arm."""
    rows = data[data["cell"] == cell] if cell else data
    wide = rows.pivot(index=unit, columns="arm", values="log_loss")
    return (wide[second] - wide[first]).to_numpy()


def _row(name: str, cell: str, first: str, second: str, d: np.ndarray) -> dict:
    enough = len(d) >= MIN_BLOCKS  # only the described reversal can have fewer
    estimate, low, high, p = (
        stats.contrast(d) if enough else (float(np.mean(d)) if len(d) else math.nan, *[math.nan] * 3)
    )
    return {
        "test": name,
        "cell": cell,
        "first": first,
        "second": second,
        "n": len(d),
        "estimate": estimate,
        "interval_low": low,
        "interval_high": high,
        "p_raw": p,
        "p_holm": math.nan,
        "smallest_effect": SESOI.get(name, math.nan),
        "sd": float(np.std(d, ddof=1)) if len(d) > 1 else math.nan,
        "verdict": "",
    }


def _succeeds(row: dict) -> bool:
    return row["p_holm"] < stats.ALPHA and row["estimate"] > 0


def _verdict(row: dict) -> str:
    kind = stats.verdict(row["p_holm"], row["interval_low"], row["interval_high"], row["smallest_effect"])
    return kind if kind != "significant" or row["estimate"] > 0 else "significant, wrong direction"


def synthetic(data: Path) -> tuple[list[dict], dict, list[dict]]:
    universes = pd.read_csv(data / f"{PREFIX}universes.csv")
    rows = [
        _row(name, *contrast, _gain(universes, *contrast, "universe")) for name, contrast in harness.CONTRASTS.items()
    ]
    for row, p in zip(rows, stats.holm([r["p_raw"] for r in rows]), strict=True):
        row["p_holm"] = p
        row["verdict"] = _verdict(row)
    guard = _row("guard", "none", "panel-v1", "up-rate", _gain(universes, "none", "panel-v1", "up-rate", "universe"))
    guard["smallest_effect"] = GUARD_LIMIT
    guard["verdict"] = "holds" if guard["interval_low"] >= -GUARD_LIMIT else "fails"
    null: list[dict] = []
    p_values: list[float] = []
    for arm in (a for a in arms.ARMS if a != "up-rate"):
        d = _gain(universes, "none", arm, "up-rate", "universe")
        p = stats.one_sided_above(d, NULL_TOLERANCE)
        null.append({"arm": arm, "gain_over_up_rate": float(d.mean()), "p": p})
        p_values.append(p)
    for check, p in zip(null, stats.holm(p_values), strict=True):
        check["p_holm"] = p
        check["failed"] = "yes" if p < stats.ALPHA else "no"
    return rows, guard, null


def real(data: Path) -> list[dict]:
    """S1, S2 and, untested, the plain gain over the up-rate and the described reversal."""
    blocks = pd.read_csv(data / f"{PREFIX}real_blocks.csv")
    s1 = _row("S1", "", "panel-v1", "blend-v1", _gain(blocks, "", "panel-v1", "blend-v1", "block"))
    gain = _gain(blocks, "", "panel-v1", "up-rate", "block")
    s2 = _row("S2", "", "panel-v1", "up-rate", gain)
    s2["p_raw"] = stats.one_sided_above(gain, -HARM_LIMIT)
    s2["smallest_effect"] = HARM_LIMIT
    s1["p_holm"], s2["p_holm"] = stats.holm([s1["p_raw"], s2["p_raw"]])
    s1["verdict"] = _verdict(s1)
    s2["verdict"] = "no harm above the limit" if s2["p_holm"] < stats.ALPHA else "harm not ruled out"
    described = _row("reversal in rough markets", "", "", "", _reversal(data))
    for row in (s1, s2, described):
        row["cell"] = "real prices"
    described["p_raw"] = math.nan
    described["verdict"] = "described only"
    return [s1, s2, described]


def _reversal(data: Path) -> np.ndarray:
    return pd.read_csv(data / f"{PREFIX}real_reversal.csv")["rank_correlation"].dropna().to_numpy()


def adoption(tests: list[dict], guard: dict, null: list[dict]) -> dict[str, str]:
    """The rule fixed in the design, section 6."""
    by_name = {row["test"]: row for row in tests}
    clean = all(n["failed"] == "no" for n in null)
    needed = _succeeds(by_name["P1"]) and _succeeds(by_name["S1"]) and by_name["S2"]["verdict"].startswith("no harm")
    return {
        "recommended model": "panel-v1" if clean and guard["verdict"] == "holds" and needed else "none, blend-v1 stays",
        "next version, features": "scale-free" if _succeeds(by_name["P2"]) else "scale-free not shown better than raw",
        "next version, own strength per ticker": "stays" if _succeeds(by_name["P3"]) else "goes",
        "next version, twelve extra features": "stay" if _succeeds(by_name["P5"]) else "go",
    }


def derive(data: Path, out: Path) -> tuple[list[dict], list[dict], dict[str, str]]:
    """Write the answers from the tables. Without the real-price tables only the synthetic part is written."""
    primaries, guard, null = synthetic(data)
    tests = [*primaries, guard]
    decision: dict[str, str] = {}
    if (data / f"{PREFIX}real_blocks.csv").is_file():
        tests += real(data)
        decision = adoption(tests, guard, null)
        write_csv(out / f"{PREFIX}adoption.csv", [{"part": k, "outcome": v} for k, v in decision.items()])
    write_csv(out / f"{PREFIX}tests.csv", tests)
    write_csv(out / f"{PREFIX}null_check.csv", null)
    return tests, null, decision


def record(path: Path, **values: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(values, indent=1), encoding="utf-8")
