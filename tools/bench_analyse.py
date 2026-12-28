"""Turn the checkpoints of docs/bench/design-v1.md into its CSVs and figures.

    uv run --frozen python tools/bench_analyse.py --size-check --proxy .scratch/bench/size-proxy.json
    uv run --frozen python tools/bench_analyse.py

--size-check runs before the digest and reads no checkpoint. It writes its result and a copy of the proxy to
docs/bench/, where the manifest hashes them. --out writes docs/ under another folder.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from aer.bench import analysis, figures, manifest, protocol, stats

ROOT = Path(__file__).resolve().parent.parent


def size_check(proxy_path: Path, out: Path) -> None:
    data = proxy_path.read_bytes()
    if b"\r\n" in data:  # it is copied byte for byte, and the manifest refuses CRLF
        raise SystemExit(f"refused: {proxy_path} has CRLF line endings")
    proxy = json.loads(data)
    if proxy.get("P6_cell", analysis.P6_CELL) != analysis.P6_CELL:
        raise SystemExit(f"refused: the pilot fixed P6 in {proxy['P6_cell']}, the analysis has {analysis.P6_CELL}")
    for primary in stats.SESOI:
        if proxy.get(primary) is None:
            print(f"{primary}: no proxy, no size check")
    rows = stats.size_check(proxy, stats.SIZE_VECTORS, stats.SIZE_FLIPS)
    analysis.write_csv(out / manifest.SIZE_CHECK, rows)
    (out / manifest.SIZE_PROXY).write_bytes(data)
    print(f"{manifest.SIZE_CHECK}: {len(rows)} rows")


def main(argv: list[str] | None = None, root: Path = ROOT, size: protocol.Size = protocol.BENCH) -> int:
    parser = argparse.ArgumentParser(description="ML bench analysis")
    parser.add_argument("--size-check", action="store_true", help="design section 7, from a pilot proxy")
    parser.add_argument("--proxy", type=Path, help="JSON file with one number per primary")
    parser.add_argument("--ckpt", type=Path, help="checkpoint folder (default: .scratch/bench/ckpt)")
    parser.add_argument("--out", type=Path, help="folder that receives docs/data and docs/img/bench")
    args = parser.parse_args(argv)
    out = args.out or root
    if args.size_check:
        if args.proxy is None:
            parser.error("--size-check needs --proxy")
        size_check(args.proxy, out)
        return 0

    for name in manifest.AFTER_PILOT:
        if not (root / name).is_file():
            raise SystemExit(f"refused: {name} is missing, so run --size-check first")
    paths = analysis.checkpoints(args.ckpt or root / ".scratch" / "bench" / "ckpt", root, size)
    data = out / "docs" / "data"
    for name, rows in analysis.tables(paths, size).items():
        analysis.write_csv(data / f"bench_{name}.csv", rows)
    proxy = json.loads((root / manifest.SIZE_PROXY).read_text(encoding="utf-8"))
    primaries, null = analysis.derive(data, data, root / manifest.SIZE_CHECK, proxy)
    figures.render(data, out / "docs" / "img" / "bench")

    failed = [r["arm"] for r in null if r["failed"] == "yes"]
    if failed:
        print(f"LEAKAGE FINDING: the null check failed for {', '.join(failed)}; P1 to P6 are not interpretable")
    else:
        print("null check passed")
    for row in primaries:
        print(
            f"{row['primary']}: n {row['n_universes']}, left out {row['left_out']}, estimate {row['estimate']:.5f}, "
            f"interval {row['interval_low']:.5f} to {row['interval_high']:.5f}, Holm p {row['p_holm']:.5f}, "
            f"{row['verdict']}{'; ' + row['note'] if row['note'] else ''}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
