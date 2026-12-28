"""Run the ML bench of docs/bench/design-v1.md. Running it again resumes.

    uv run --frozen python tools/bench_run.py --inventory
    uv run --frozen python tools/bench_run.py --pilot
    uv run --frozen python tools/bench_run.py

--test uses the reduced panel and writes under .scratch/bench/test. --root names another folder: checkpoints go to
its ckpt subfolder and the pilot settings are read from its pilot.json.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from aer.bench import harness, machine, manifest, protocol

ROOT = Path(__file__).resolve().parent.parent


def uncommitted(paths: list[str]) -> list[str]:
    git = shutil.which("git")
    if git is None:
        raise SystemExit("refused: git is not on PATH, so uncommitted changes cannot be ruled out")
    status = subprocess.run(  # noqa: S603  # fixed arguments, read-only
        [git, "--no-pager", "status", "--porcelain", "--", *paths],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
        cwd=ROOT,
    )
    return [line[3:] for line in status.stdout.splitlines()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ML bench harness")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--inventory", action="store_true", help="count the work without fitting")
    mode.add_argument("--pilot", action="store_true", help="one universe per cell at seed 4999")
    parser.add_argument("--test", action="store_true", help="reduced panel")
    parser.add_argument("--root", type=Path, help="folder that holds ckpt/ and pilot.json")
    args = parser.parse_args(argv)
    machine.set_one_thread()
    size = protocol.TEST if args.test else protocol.BENCH
    bench_dir = args.root or ROOT / ".scratch" / "bench" / ("test" if args.test else "")
    # the size check is made from the pilot's output; only the full run needs it
    digest = manifest.digest(ROOT, before_size_check=args.inventory or args.pilot or args.test)
    if args.inventory:
        harness.inventory(bench_dir, size, digest)
    elif args.pilot:
        bench_dir.mkdir(parents=True, exist_ok=True)
        harness.pilot(bench_dir, size, digest)
    else:
        harness.run(bench_dir, size, digest, [] if args.test else uncommitted(manifest.hashed_paths(ROOT)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
