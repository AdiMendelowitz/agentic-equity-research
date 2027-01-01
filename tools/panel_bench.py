"""Run the second bench, design docs/panel-bench/design.md. Running a step again resumes it.

    uv run --frozen python tools/panel_bench.py manifest
    uv run --frozen python tools/panel_bench.py pilot
    uv run --frozen python tools/panel_bench.py run
    uv run --frozen python tools/panel_bench.py analyse
    uv run --frozen python tools/panel_bench.py sealed --history <folder> --issue <address of the public digest>

sealed opens the price file of 2023 to April 2026, so it needs the finished synthetic run and the public digest.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import UTC, datetime
from pathlib import Path

from aer.bench import machine, protocol
from aer.panel_bench import analysis, harness, manifest, real

ROOT = Path(__file__).resolve().parent.parent
RESULTS = "results"  # the release copies these tables to docs/data
MAX_SEALED_WORKERS = 4  # the real panel needs about twice the memory of a synthetic universe
ISSUE = re.compile(r"https://github\.com/AdiMendelowitz/agentic-equity-research/issues/\d+(#issuecomment-\d+)?")


def write_manifest(root: Path) -> None:
    (root / manifest.MANIFEST).write_text(manifest.text(root), encoding="utf-8", newline="\n")
    print(manifest.digest(root))


def answers(data: Path) -> None:
    tests, null, decision = analysis.derive(data, data)
    failed = [row["arm"] for row in null if row["failed"] == "yes"]
    print(f"LEAKAGE FINDING: {', '.join(failed)}" if failed else "null check passed")
    for row in tests:
        print(
            f"{row['test']}: {row['estimate']:+.5f}, interval {row['interval_low']:+.5f} to {row['interval_high']:+.5f}, "
            f"Holm p {row['p_holm']:.5f}, {row['verdict']}"
        )
    for part, outcome in decision.items():
        print(f"{part}: {outcome}")


def sealed(bench_dir: Path, history: Path, issue: str, digest: str, size: protocol.Size, repaired: bool) -> None:
    """Open the sealed prices. After a crash that left no answer, a repaired version may finish the step once."""
    if not ISSUE.fullmatch(issue):
        raise SystemExit("refused: --issue must be the address of the public issue that holds the digest")
    data = bench_dir / RESULTS
    if not (data / f"{analysis.PREFIX}tests.csv").is_file():
        raise SystemExit("refused: run and analyse the synthetic part first")
    opened = bench_dir / "sealed-opened.json"
    first = json.loads(opened.read_text(encoding="utf-8")) if opened.is_file() else None
    synthetic_digest = first["digest"] if first else digest
    if synthetic_digest != digest:
        if not repaired:
            raise SystemExit(f"refused: the sealed file was opened on {first['at']} under another digest")
        if (data / f"{analysis.PREFIX}real_blocks.csv").is_file():
            raise SystemExit("refused: the sealed test already has an answer")
    states = harness.scan(bench_dir / "ckpt", size, synthetic_digest)
    if any(state != "complete" for state in states.values()):
        raise SystemExit("refused: the synthetic part is not complete under this digest")
    real.verify(history)
    workers = min(MAX_SEALED_WORKERS, harness.workers_now(harness.load_pilot(bench_dir, synthetic_digest)))
    now = datetime.now(UTC).isoformat(timespec="seconds")
    if first is None:
        analysis.record(opened, digest=digest, issue=issue, at=now)
    elif synthetic_digest != digest:
        analysis.record(bench_dir / f"sealed-repaired-{digest[:12]}.json", digest=digest, issue=issue, at=now)
    for name, rows in real.run(history, workers).items():
        analysis.write_csv(data / f"{analysis.PREFIX}{name}.csv", rows)
    answers(data)


def main(argv: list[str] | None = None, root: Path = ROOT, size: protocol.Size = protocol.BENCH) -> int:
    parser = argparse.ArgumentParser(description="panel-v1 bench")
    parser.add_argument("step", choices=("manifest", "pilot", "run", "analyse", "sealed"))
    parser.add_argument("--history", type=Path, help="folder that holds the two frozen price files")
    parser.add_argument("--issue", default="", help="address of the public issue that holds the digest")
    parser.add_argument("--repaired", action="store_true", help="sealed only: see section 7 of the design")
    args = parser.parse_args(argv)
    machine.set_one_thread()
    if args.step == "manifest":
        write_manifest(root)
        return 0
    digest = manifest.committed_digest(root)
    bench_dir = root / ".scratch" / "panel-bench"
    bench_dir.mkdir(parents=True, exist_ok=True)
    if args.step == "pilot":
        harness.pilot(bench_dir, size, digest)
    elif args.step == "run":
        harness.run(bench_dir, size, digest)
    elif args.step == "analyse":
        data = bench_dir / RESULTS
        for name, rows in analysis.tables(bench_dir / "ckpt", size, digest).items():
            analysis.write_csv(data / f"{analysis.PREFIX}{name}.csv", rows)
        answers(data)
    else:
        if args.history is None:
            parser.error("sealed needs --history")
        sealed(bench_dir, args.history, args.issue, digest, size, args.repaired)
    return 0


if __name__ == "__main__":
    sys.exit(main())
