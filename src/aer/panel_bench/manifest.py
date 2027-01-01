"""The files that the design freezes: sha256, two spaces, path, sorted by path in byte order, LF after every line."""

import hashlib
from pathlib import Path

DESIGN = "docs/panel-bench/design.md"
MANIFEST = "docs/panel-bench/manifest.txt"

LISTED = (
    ".python-version",
    DESIGN,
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
    "src/aer/ml/panel.py",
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
    "tools/panel_bench.py",
    "uv.lock",
)
PACKAGES = ("src/aer/bench", "src/aer/panel_bench")


def hashed_paths(root: Path) -> list[str]:
    package = [p.relative_to(root).as_posix() for folder in PACKAGES for p in (root / folder).rglob("*.py")]
    return sorted([*LISTED, *package], key=str.encode)


def text(root: Path) -> str:
    lines = []
    for path in hashed_paths(root):
        data = (root / path).read_bytes()
        if b"\r\n" in data:  # the committed bytes are LF, so hashing this working copy would give another digest
            raise ValueError(f"{path} has CRLF line endings")
        lines.append(f"{hashlib.sha256(data).hexdigest()}  {path}\n")
    return "".join(lines)


def digest(root: Path) -> str:
    return hashlib.sha256(text(root).encode()).hexdigest()


def committed_digest(root: Path) -> str:
    """The digest, or a refusal when the written manifest is not the one of the current tree."""
    current = text(root).encode()
    path = root / MANIFEST
    if not path.is_file() or path.read_bytes() != current:
        raise SystemExit(f"refused: {MANIFEST} does not match the current tree")
    return hashlib.sha256(current).hexdigest()
