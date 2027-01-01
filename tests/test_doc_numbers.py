"""Numbers and names quoted in the docs, tied to the files and code they come from."""

from __future__ import annotations

import csv
import hashlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVALUATION = (ROOT / "docs" / "evaluation.md").read_text(encoding="utf-8")
README = (ROOT / "README.md").read_text(encoding="utf-8")
MODEL_CARD = (ROOT / "docs" / "cards" / "model-card.md").read_text(encoding="utf-8")
CONTRACT_PATH = ROOT / "docs" / "prereg" / "eval-contract-v1.md"
CONTRACT = CONTRACT_PATH.read_text(encoding="utf-8")
CHANGELOG = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")


def _contract_row(row: str, metric: str) -> dict[str, str]:
    with (ROOT / "docs" / "data" / "eval_contract_rows.csv").open(encoding="utf-8", newline="") as f:
        hits = [r for r in csv.DictReader(f) if r["row"] == row and r["metric"] == metric]
    assert len(hits) == 1, (row, metric)
    return hits[0]


def test_the_calls_up_sentence_matches_the_contract_rows_file() -> None:
    calls = _contract_row("2d", "calls up")
    outcomes = _contract_row("2d", "outcomes up")
    sentence = (
        f"The calls said up on {calls['n']} rows ({float(calls['estimate']):.3f}), "
        f"while {outcomes['n']} outcomes were up ({float(outcomes['estimate']):.3f})."
    )
    assert sentence in EVALUATION


def test_the_gate_row_count_matches_the_contract_rows_file() -> None:
    skill = _contract_row("10", "Brier skill against the base rate")
    sentence = f"The gate's Brier skill against the base rate is {float(skill['estimate']):.2f} over {skill['n']} rows."
    assert sentence in EVALUATION
    assert f"| Does the ML gate add value? | {skill['n']} out-of-sample rows |" in README


def _anchors(markdown: str) -> set[str]:
    out = set()
    for heading in re.findall(r"^#+ (.+)$", markdown, flags=re.MULTILINE):
        slug = re.sub(r"[^\w\- ]", "", heading.strip().lower()).replace(" ", "-")
        out.add(slug)
    return out


def test_readme_links_to_contract_sections_that_exist() -> None:
    targets = re.findall(r"\]\(docs/prereg/eval-contract-v1\.md#([^)]+)\)", README)
    assert len(targets) >= 3
    assert set(targets) <= _anchors(CONTRACT)


def test_model_card_provenance_hashes_are_the_contract_hashes() -> None:
    table = MODEL_CARD.split("**Provenance.**", 1)[1].split("**Deviations", 1)[0]
    hashes = re.findall(r"`([0-9a-f]{64})`", table)
    contract_digest = hashlib.sha256(CONTRACT_PATH.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    assert hashes[0] == contract_digest
    assert len(hashes) == 8
    for digest in hashes[1:]:
        assert digest in CONTRACT, digest


def test_changelog_046_names_are_fields_columns_and_labels_in_the_code() -> None:
    from aer.models import MLPrediction

    section = CHANGELOG.split("## 0.4.6 (", 1)[1].split("\n## ", 1)[0]
    added = section.split("Added", 1)[1]
    names = re.findall(r"`([a-z_0-9]+)`", added)
    fields = [n for n in names if not n.startswith("ml_")]
    columns = [n for n in names if n.startswith("ml_")]
    assert fields and columns
    assert set(fields) <= set(MLPrediction.model_fields)
    scorer = (ROOT / "src" / "aer" / "evaluation" / "weekly_scorer.py").read_text(encoding="utf-8")
    for column in columns:
        assert f'("{column}", ' in scorer, column
    cli = (ROOT / "src" / "aer" / "demo" / "cli.py").read_text(encoding="utf-8")
    for label in re.findall(r"labels that number `([^`]+)` and its score `([^`]+)`", section)[0]:
        assert label in cli, label


def test_the_readme_and_model_card_p4_figures_match_the_bench_primary_file() -> None:
    with (ROOT / "docs" / "data" / "bench_primary.csv").open(encoding="utf-8", newline="") as f:
        p4 = [r for r in csv.DictReader(f) if r["primary"] == "P4"]
    assert len(p4) == 1
    nats = f"{-float(p4[0]['estimate']):.4f}"
    assert float(p4[0]["estimate"]) < 0
    assert f"the blend refitted on every labelled row had a log loss {nats} nats higher than that rate's" in README
    assert (
        f"the blend refitted on every labelled row had a log loss {nats} nats higher than the past-only up-rate's"
        in MODEL_CARD
    )
    p1 = [
        r
        for r in csv.DictReader((ROOT / "docs" / "data" / "bench_primary.csv").open(encoding="utf-8"))
        if r["primary"] == "P1"
    ]
    assert float(p1[0]["estimate"]) > 0  # the released blend did worse still


def test_the_evaluation_page_median_sentence_matches_the_bench_q2_file() -> None:
    import statistics

    with (ROOT / "docs" / "data" / "bench_q2.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for cell in ("s03-hom", "s03-split", "s06-hom", "s06-split"):
        med = {
            arm: statistics.median(float(r["log_loss"]) for r in rows if r["cell"] == cell and r["arm"] == arm)
            for arm in ("B0", "B1", "B3", "B4", "B5")
        }
        assert med["B1"] < med["B0"] and med["B5"] < med["B0"], cell
        assert med["B4"] > med["B0"] and med["B3"] > med["B0"], cell
    assert (
        "In every signal cell the momentum rule and pooled calibrated LightGBM had a lower median log loss"
        in EVALUATION
    )
