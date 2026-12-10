"""pyproject.toml and uv.lock must agree on the package version."""

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = "agentic-equity-research"


def test_pyproject_version_equals_locked_package_version() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    locked = [p["version"] for p in lock["package"] if p["name"] == NAME]
    assert project["name"] == NAME
    assert locked == [project["version"]]
