"""Write docs/bench/manifest-v1.txt and print its digest.

uv run --frozen python tools/bench_manifest.py
"""

from __future__ import annotations

import sys
from pathlib import Path

from aer.bench import manifest

ROOT = Path(__file__).resolve().parent.parent


def main(root: Path = ROOT) -> int:
    (root / "docs" / "bench" / "manifest-v1.txt").write_text(manifest.text(root), encoding="utf-8", newline="\n")
    print(manifest.digest(root))
    return 0


if __name__ == "__main__":
    sys.exit(main())
