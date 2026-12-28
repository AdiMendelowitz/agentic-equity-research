"""The bench manifest of design v1: sha256, two spaces, path, sorted by path in byte order, LF after every line."""

import hashlib
from pathlib import Path

SIZE_CHECK = "docs/bench/size-check-v1.csv"
SIZE_PROXY = "docs/bench/size-proxy-v1.json"
# made from the pilot's output, so the pilot and everything before it run while they do not exist yet
AFTER_PILOT = (SIZE_CHECK, SIZE_PROXY)

LISTED = (
    ".python-version",
    "docs/bench/design-v1.md",
    "docs/report/reproduce.py",
    SIZE_CHECK,
    SIZE_PROXY,
    "src/aer/__init__.py",
    "src/aer/config.py",
    "src/aer/data/__init__.py",
    "src/aer/data/cache.py",
    "src/aer/data/factors.py",
    "src/aer/data/integrity.py",
    "src/aer/data/prices.py",
    "src/aer/demo/__init__.py",
    "src/aer/demo/generate.py",
    "src/aer/evaluation/__init__.py",
    "src/aer/evaluation/inference.py",
    "src/aer/ml/__init__.py",
    "src/aer/ml/constants.py",
    "src/aer/ml/ensemble.py",
    "src/aer/ml/features.py",
    "src/aer/ml/models.py",
    "src/aer/ml/predictor.py",
    "src/aer/ml/targets.py",
    "src/aer/models.py",
    "src/aer/paths.py",
    "src/aer/risk/__init__.py",
    "src/aer/risk/factors.py",
    "src/aer/risk/models.py",
    "src/aer/risk/portfolio.py",
    "src/aer/risk/walkforward.py",
    "src/aer/utils/__init__.py",
    "src/aer/utils/cache.py",
    "src/aer/utils/constants.py",
    "src/aer/utils/db.py",
    "src/aer/utils/trading_calendar.py",
    "src/aer/utils/vintage_tracker.py",
    "src/aer/utils/wfo_constants.py",
    "tools/bench_analyse.py",
    "tools/bench_manifest.py",
    "tools/bench_run.py",
    "uv.lock",
)


def hashed_paths(root: Path) -> list[str]:
    package = [p.relative_to(root).as_posix() for p in (root / "src" / "aer" / "bench").rglob("*.py")]
    return sorted([*LISTED, *package], key=str.encode)


def text(root: Path, before_size_check: bool = False) -> str:
    lines = []
    for path in hashed_paths(root):
        if not (root / path).is_file():
            if before_size_check and path in AFTER_PILOT:
                continue
            raise FileNotFoundError(f"{path} is listed in the bench manifest and is missing")
        data = (root / path).read_bytes()
        if b"\r\n" in data:  # the committed bytes are LF, so hashing this working copy would give another digest
            raise ValueError(f"{path} has CRLF line endings")
        lines.append(f"{hashlib.sha256(data).hexdigest()}  {path}\n")
    return "".join(lines)


def digest(root: Path, before_size_check: bool = False) -> str:
    return hashlib.sha256(text(root, before_size_check).encode()).hexdigest()
