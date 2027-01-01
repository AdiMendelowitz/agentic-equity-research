"""The answers from made-up tables whose truth is known, and the adoption rule."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aer.panel_bench import analysis, arms, cells

GOOD = {"panel-v1": -0.03, "panel-extended": -0.04, "panel-raw": -0.01, "panel-common": -0.02, "blend-v1": 0.08}


def _write(data: Path, *, none: float = 0.0005, real: dict[str, float] | None = None, **shift: float) -> Path:
    """Mean loss of each arm relative to the up-rate; keyword arguments override GOOD, with _ for -."""
    effect = GOOD | {k.replace("_", "-"): v for k, v in shift.items()}
    rng = np.random.default_rng(0)
    rows = []
    for cell in cells.CELLS:
        for seed in cells.UNIVERSE_SEEDS:
            common = rng.normal(0, 0.002)
            for arm in arms.ARMS:
                move = 0.0 if arm == "up-rate" else none if cell == "none" else effect.get(arm, 0.0)
                loss = 0.693 + common + move + (0.0 if arm == "up-rate" else rng.normal(0, 0.0008))
                rows.append({"cell": cell, "arm": arm, "universe": seed, "log_loss": loss})
    data.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(data / "panel_universes.csv", index=False)
    if real is not None:
        blocks = [
            {"block": b, "arm": arm, "log_loss": 0.694 + rng.normal(0, 0.003) + real.get(arm, 0.0)}
            for b in range(41)
            for arm in ("up-rate", "panel-v1", "blend-v1")
        ]
        pd.DataFrame(blocks).to_csv(data / "panel_real_blocks.csv", index=False)
        reversal = pd.DataFrame({"block": range(9), "rank_correlation": rng.normal(-0.03, 0.05, 9)})
        reversal.to_csv(data / "panel_real_reversal.csv", index=False)
    return data


HARMLESS = {"panel-v1": 0.001, "blend-v1": 0.08}


def test_a_better_model_passes_everything_and_is_recommended(tmp_path: Path) -> None:
    tests, null, decision = analysis.derive(_write(tmp_path, real=HARMLESS), tmp_path)
    verdicts = {row["test"]: row["verdict"] for row in tests}
    assert [verdicts[p] for p in ("P1", "P2", "P3", "P4", "P5", "S1")] == ["significant"] * 6
    assert verdicts["guard"] == "holds" and verdicts["S2"] == "no harm above the limit"
    assert {n["failed"] for n in null} == {"no"}
    assert decision["recommended model"] == "panel-v1" and decision["next version, twelve extra features"] == "stay"
    by_name = {row["test"]: row for row in tests}
    assert by_name["P1"]["estimate"] == pytest.approx(0.03, abs=0.002)
    assert by_name["S1"]["estimate"] == pytest.approx(0.079, abs=0.004)
    assert (tmp_path / "panel_adoption.csv").is_file()


@pytest.mark.parametrize(
    ("case", "test", "verdict"),
    [
        ({"none": 0.004}, "guard", "fails"),
        ({"panel_v1": 0.03}, "P1", "significant, wrong direction"),
        ({"real": {"panel-v1": 0.08, "blend-v1": 0.001}}, "S1", "significant, wrong direction"),
        ({"real": {"panel-v1": 0.02, "blend-v1": 0.08}}, "S2", "harm not ruled out"),
    ],
)
def test_each_condition_alone_blocks_the_recommendation(tmp_path: Path, case: dict, test: str, verdict: str) -> None:
    tests, _, decision = analysis.derive(_write(tmp_path, **{"real": HARMLESS, **case}), tmp_path)
    assert {row["test"]: row["verdict"] for row in tests}[test] == verdict
    assert decision["recommended model"] == "none, blend-v1 stays"


def test_a_part_that_does_not_help_goes_and_the_model_stays(tmp_path: Path) -> None:
    data = _write(tmp_path, real=HARMLESS, panel_common=-0.03, panel_extended=-0.03, panel_raw=-0.03)
    _, _, decision = analysis.derive(data, tmp_path)
    assert decision["recommended model"] == "panel-v1"
    assert (
        decision["next version, own strength per ticker"] == "goes"
        and decision["next version, twelve extra features"] == "go"
    )
    assert decision["next version, features"] == "scale-free not shown better than raw"


def test_skill_without_a_signal_is_a_leakage_finding(tmp_path: Path) -> None:
    _, null, decision = analysis.derive(_write(tmp_path, real=HARMLESS, none=-0.01), tmp_path)
    assert {n["failed"] for n in null} == {"yes"}
    assert decision["recommended model"] == "none, blend-v1 stays"


def test_the_synthetic_part_can_be_read_before_the_sealed_file_is_opened(tmp_path: Path) -> None:
    tests, _, decision = analysis.derive(_write(tmp_path), tmp_path)
    assert [row["test"] for row in tests] == ["P1", "P2", "P3", "P4", "P5", "guard"] and not decision
    assert not (tmp_path / "panel_adoption.csv").exists()
