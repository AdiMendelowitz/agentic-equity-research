"""The published contract is pinned, and every out-of-sample number in the README and the model card is read from
docs/data or the contract."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "docs" / "data"
CONTRACT = ROOT / "docs" / "prereg" / "eval-contract-v1.md"
CONTRACT_SHA256 = "763f3f3b0c501cb8c5f97cd7d8f954fea287b751994ffefb0e2139c547855576"
README = (ROOT / "README.md").read_text(encoding="utf-8")
MODEL_CARD = (ROOT / "docs" / "cards" / "model-card.md").read_text(encoding="utf-8")
ASSUMED_CALLS_PER_WEEK = (26, 13)
BLOCKS, SESSIONS_PER_BLOCK, SESSIONS_PER_WEEK = 20, 20, 5

_spec = importlib.util.spec_from_file_location("figures_plotly_docs", ROOT / "docs" / "report" / "figures_plotly.py")
assert _spec is not None and _spec.loader is not None
fp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fp)


def _csv(name: str) -> list[dict[str, str]]:
    with (DATA_DIR / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _section(text: str, heading: str) -> str:
    start = text.index(heading)
    end = text.find("\n## ", start + len(heading))
    return text[start : end if end != -1 else len(text)]


def _contract_row(row: str, metric: str) -> dict[str, str]:
    return next(r for r in _csv("eval_contract_rows.csv") if r["row"] == row and r["metric"] == metric)


def _bound(design_effect: str) -> dict[str, str]:
    return next(
        r
        for r in _csv("eval_edge_bounds.csv")
        if r["design_effect"] == design_effect and r["comparison"].startswith("row 1 ")
    )


def _expected_numbers() -> list[str]:
    baselines = {r["baseline"]: r for r in _csv("eval_baselines.csv")}
    n = int(baselines["call"]["n_rows"])
    call, down, matched = (float(baselines[k]["n_correct"]) for k in ("call", "always_down", "class_matched_random"))
    return [
        f"{n} eligible called rows",
        f"{float(_contract_row('1', 'date-centred PT score mean')['estimate']):.4f}",
        f"means above {float(_bound('1')['interval_high']):.4f}",
        f"above {float(_bound('10')['interval_high']):.4f}",
        f"{int(call)} of {n}",
        f"{call / n:.3f}",
        f"{down / n:.3f}",
        f"{matched / n:.3f}",
        f"{float(_contract_row('2d', 'calls up')['estimate']):.3f}",
        f"{float(_contract_row('2d', 'outcomes up')['estimate']):.3f}",
        f"{float(_contract_row('10', 'Brier skill against the base rate')['estimate']):.2f}",
    ]


def _readme_counts() -> list[str]:
    baselines = {r["baseline"]: r for r in _csv("eval_baselines.csv")}
    return [
        f"{int(float(baselines['always_down']['n_correct']))} (",
        f"{float(baselines['class_matched_random']['n_correct']):.1f} (",
        f"{_contract_row('2d', 'calls up')['n']} rows",
        f"{_contract_row('2d', 'outcomes up')['n']} outcomes",
    ]


def test_published_contract_is_the_hashed_one() -> None:
    assert hashlib.sha256(CONTRACT.read_bytes()).hexdigest() == CONTRACT_SHA256


def test_readme_results_quote_the_published_numbers_under_the_banner() -> None:
    glance = _section(README, "## Results at a glance")
    assert glance.index(fp.EVAL_BANNER) < glance.index("row 1 mean")
    for number in [*_expected_numbers(), *_readme_counts()]:
        assert number in glance, number
    assert f"over {_contract_row('10', 'Brier skill against the base rate')['n']} rows" in glance
    assert "are ruled out at 95 percent under that D" in glance
    assert glance.index("are ruled out at 95 percent under that D") < glance.index(fp.BOUND_CAVEAT)
    assert glance.index(fp.BOUND_CAVEAT) < glance.index("The calls were right on")


def test_readme_evaluation_carries_the_timeline_digest_and_reproducibility_statement() -> None:
    found = _section(README, "## What the evaluation found")
    assert found.index(fp.EVAL_BANNER) < found.index("### Development sample")
    assert "issues/52" in found and "16:59:19 UTC" in found and "13:19:43 UTC" in found
    assert "both maintainer-reported and not independently verifiable" in found
    assert "privately specified evaluation plan with post-read public disclosure" in found
    assert f"sha256 `{CONTRACT_SHA256}`" in found
    command = re.search(r"```\n(uv run python -c .*?)\n```", found)
    assert command is not None and "docs/prereg/eval-contract-v1.md" in command.group(1)
    assert fp.REPRODUCIBILITY == (
        "From a fresh clone, the public build regenerates every figure and the report from the published aggregate "
        "CSVs, whose SHA-256 values are pinned in tests. It does not rerun the scoring or check the call-to-price "
        "pairing, whose inputs are private."
    )
    assert fp.REPRODUCIBILITY in found
    assert "not a publicly timestamped preregistration. " + fp.TIMELINE_NOTE in found


def test_later_study_weeks_follow_from_the_contract_minimum() -> None:
    contract = CONTRACT.read_text(encoding="utf-8")
    minimum = int(re.search(r"n is at least ([\d,]+)", contract).group(1).replace(",", ""))  # type: ignore[union-attr]
    assert minimum == 2349
    fast, slow = (round(minimum / rate) for rate in ASSUMED_CALLS_PER_WEEK)
    sentence = (
        f"At an assumed {ASSUMED_CALLS_PER_WEEK[0]} resolved calls a week (an assumption of this paragraph, not of the "
        f"contract) that takes about {fast} weeks; at {ASSUMED_CALLS_PER_WEEK[1]}, about {slow}."
    )
    later = _section(README, "## What the evaluation found")
    assert sentence in later
    assert "at least 20 blocks of 20 sessions" in later and f"at least {minimum:,} eligible calls" in later
    assert "at least K blocks" in later
    sessions = BLOCKS * SESSIONS_PER_BLOCK
    weeks = sessions // SESSIONS_PER_WEEK
    assert (sessions, weeks) == (400, 80)
    assert (
        f"The study ends only when all three conditions hold; {BLOCKS} blocks of {SESSIONS_PER_BLOCK} sessions are "
        f"{sessions} sessions, about {weeks} weeks, whatever the call rate."
    ) in later


def test_model_card_quotes_the_published_numbers() -> None:
    evaluation = _section(MODEL_CARD, "## Evaluation")
    assert fp.EVAL_BANNER in evaluation
    gate = {r["metric"]: r for r in _csv("eval_contract_rows.csv") if r["row"] == "10"}
    for number in [
        *_expected_numbers(),
        f"{_contract_row('10', 'Brier score')['n']} rows",
        f"{float(gate['Brier score']['estimate']):.3f}",
        f"{float(gate['ROC-AUC']['estimate']):.3f}",
        f"{float(_csv('eval_design_effect.csv')[0]['design_effect_estimate']):.2f} over "
        f"{_csv('eval_design_effect.csv')[0]['n_blocks']} blocks",
    ]:
        assert number in evaluation, number
    assert "issues/52" in evaluation and "Deviations and unresolved checks" in evaluation
    assert evaluation.index("ruled out at 95 percent under D = 1") < evaluation.index(fp.BOUND_CAVEAT)
    assert "not a publicly timestamped preregistration. " + fp.TIMELINE_NOTE in evaluation


def test_model_card_leakage_table_covers_the_taxonomy_with_allowed_statuses() -> None:
    leakage = _section(MODEL_CARD, "## Leakage")
    lines = [ln for ln in leakage.splitlines() if re.match(r"\| L\d", ln)]
    items = {ln.split("|")[1].strip().split()[0] for ln in lines}
    assert items == {"L1.1", "L1.2", "L1.3", "L1.4", "L2", "L3.1", "L3.2", "L3.3"}
    allowed = {"tested", "private record, not published", "not verified", "not applicable"}
    for line in lines:
        assert line.split("|")[2].strip() in allowed, line
    assert any("LLM look-ahead" in ln for ln in lines) and any("evaluation folds" in ln for ln in lines)
    for test_path, name in re.findall(r"`(tests/[\w/]+\.py)::(\w+)`", leakage):
        assert f"def {name}(" in (ROOT / test_path).read_text(encoding="utf-8"), name
