"""The README links to the evaluation and architecture pages, and every relative link in tracked markdown resolves."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MARKDOWN = [
    *sorted(ROOT.glob("*.md")),
    *sorted((ROOT / "docs").rglob("*.md")),
    *sorted((ROOT / ".github").rglob("*.md")),
]
FENCE = re.compile(r"```.*?```", re.DOTALL)
LINK = re.compile(r"\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")


def test_readme_links_to_both_new_pages_and_every_relative_link_resolves() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "](docs/evaluation.md" in readme and "](docs/architecture.md" in readme
    checked = 0
    for md in MARKDOWN:
        for target in LINK.findall(FENCE.sub("", md.read_text(encoding="utf-8"))):
            if re.match(r"([a-z][a-z0-9+.-]*:|#)", target):
                continue
            path = target.split("#", 1)[0]
            checked += 1
            assert (md.parent / path).exists(), f"{md.relative_to(ROOT).as_posix()}: {target}"
    assert checked > 10
