"""The lock file carries the library versions the scoring run was bound to."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BOUND_VERSIONS = {"numpy": "2.5.5", "pandas": "3.1.1", "pandas-market-calendars": "5.6.1"}


def locked_versions(lock_text: str) -> dict[str, str]:
    found = re.findall(r'^\[\[package\]\]\nname = "([^"]+)"\nversion = "([^"]+)"', lock_text, re.M)
    return {name: version for name, version in found if name in BOUND_VERSIONS}


def test_lock_carries_the_bound_versions() -> None:
    assert locked_versions((ROOT / "uv.lock").read_text(encoding="utf-8")) == BOUND_VERSIONS


def test_a_mutated_lock_fails() -> None:
    text = (ROOT / "uv.lock").read_text(encoding="utf-8")
    mutated = text.replace('name = "pandas"\nversion = "3.1.1"', 'name = "pandas"\nversion = "3.1.2"')
    assert mutated != text
    assert locked_versions(mutated) != BOUND_VERSIONS
