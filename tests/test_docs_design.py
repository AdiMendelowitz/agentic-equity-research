"""Design guard for the public documentation: word budgets, banned characters, figure and diagram accessibility."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
DOCS = [README, *sorted(p for p in (ROOT / "docs").rglob("*.md") if "prereg" not in p.relative_to(ROOT).parts)]
FENCE = re.compile(r"```.*?```", re.DOTALL)
README_WORD_LIMIT = 1600
HEADER_WORD_LIMIT = 80
EMOJI = re.compile("[\U0001f000-\U0001faff\u2600-\u27bf\u2b50\u2b06\ufe0f]")


def visible_words(text: str) -> int:
    """Words a reader sees: outside fenced blocks, without HTML tags, image syntax and alert markers."""
    text = FENCE.sub("", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", text)
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"\[!(?:NOTE|CAUTION)\]", " ", text)
    return sum(1 for token in text.split() if re.search(r"[A-Za-z0-9]", token))


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_readme_stays_within_its_word_budgets() -> None:
    text = _read(README)
    assert visible_words(text) <= README_WORD_LIMIT, visible_words(text)
    header = text[: text.index("\n## ")]
    assert visible_words(header) <= HEADER_WORD_LIMIT, visible_words(header)


def test_no_em_dash_middle_dot_or_emoji() -> None:
    for path in DOCS:
        text = _read(path)
        for banned, name in (("\u2014", "em-dash"), ("\u00b7", "middle dot")):
            assert banned not in text, (path.name, name)
        assert EMOJI.search(text) is None, path.name


def test_no_hex_colour_that_trips_the_redaction_scan() -> None:
    for path in [*DOCS, ROOT / "docs" / "report" / "build_figures.py"]:
        assert re.search(r"#A\d{2}", _read(path)) is None, path.name


def test_every_image_has_alt_text_and_every_picture_has_an_existing_dark_source() -> None:
    for path in DOCS:
        text = FENCE.sub("", _read(path))
        for alt in re.findall(r"<img\b[^>]*\balt=\"([^\"]*)\"", text):
            assert alt.strip(), path.name
        assert len(re.findall(r"<img\b", text)) == len(re.findall(r"<img\b[^>]*\balt=\"", text)), path.name
        for block in re.findall(r"<picture>.*?</picture>", text, flags=re.DOTALL):
            dark = re.search(r'media="\(prefers-color-scheme: dark\)" srcset="([^"]+)"', block)
            assert dark is not None, path.name
            assert (path.parent / dark.group(1)).is_file(), dark.group(1)


def test_readme_has_one_h1_named_for_the_project_and_at_most_two_alerts() -> None:
    text = FENCE.sub("", _read(README))
    markdown = re.findall(r"^# (.+)$", text, flags=re.M)
    html = re.findall(r"<h1\b[^>]*>(.*?)</h1>", text, flags=re.DOTALL)
    assert len(markdown) + len(html) == 1
    heading = markdown[0] if markdown else html[0]
    alt = re.search(r'<img\b[^>]*\balt="([^"]*)"', heading)
    name = alt.group(1) if alt else re.sub(r"<[^>]+>", "", heading).strip()
    assert name.split(". ")[0] == "Agentic Equity Research", name
    assert len(re.findall(r"^> \[!(?:NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]", text, flags=re.M)) <= 2


def test_every_mermaid_block_has_an_accessible_title_and_description() -> None:
    blocks = 0
    for path in DOCS:
        for block in re.findall(r"```mermaid\n(.*?)```", _read(path), flags=re.DOTALL):
            blocks += 1
            for key in ("accTitle", "accDescr"):
                assert re.search(rf"^[ \t]*{key}:[ \t]*\S", block, flags=re.M), (path.name, key)
    assert blocks == 7


def test_token_table_is_recomputed_from_the_usage_ledger_and_the_shares_sum_to_100() -> None:
    import json

    runs = [json.loads(x) for x in (ROOT / "docs/data/llm_usage.jsonl").read_text("utf-8").splitlines() if x.strip()]
    by: dict[str, list[int]] = {}
    for run in runs:
        for entry in run["by_model"]:
            acc = by.setdefault(entry["provider"], [0, 0, 0])
            acc[0] += entry["calls"]
            acc[1] += entry["in_tokens"]
            acc[2] += entry["out_tokens"]
    grand = sum(a[1] + a[2] for a in by.values())
    free = [sum(by[k][i] for k in by if k != "anthropic") for i in range(3)]
    paid = by["anthropic"]

    def line(label: str, a: list[int], share: float, bold: bool = False) -> str:
        cells = [label, f"{a[0]:,}", f"{a[1]:,}", f"{a[2]:,}", f"{share:.1f}%"]
        return "| " + " | ".join(f"**{c}**" if bold else c for c in cells) + " |"

    share = lambda a: 100 * (a[1] + a[2]) / grand  # noqa: E731
    expected = [
        line("NVIDIA NIM (free)", by["nvidia_nim"], share(by["nvidia_nim"])),
        line("Groq (free)", by["groq"], share(by["groq"])),
        line("Free venues, subtotal", free, share(free), True),
        line("Anthropic (paid fallback)", paid, share(paid)),
        line("Total", [sum(x) for x in zip(free, paid, strict=True)], 100.0, True),
    ]
    readme = _read(README)
    assert f"### Token P&L, 30 September to 9 November 2026, {len(runs)} runs" in readme
    assert runs[0]["ts"].startswith("2026-09-30") and runs[-1]["ts"].startswith("2026-11-09")
    for row in expected:
        assert row in readme.splitlines(), row
    assert round(share(free), 1) + round(share(paid), 1) == 100.0


SWISS_SERIES = {
    "light": {"blue": "#111111", "orange": "#D10A11", "purple": "#8A8A8A", "green": "#8A8A8A"},
    "dark": {"blue": "#F2F2F2", "orange": "#FF5A4E", "purple": "#8A8A8A", "green": "#8A8A8A"},
}


def test_nothing_is_centred_in_the_readme_or_the_top_level_docs() -> None:
    for path in [README, *sorted((ROOT / "docs").glob("*.md"))]:
        assert 'align="center"' not in _read(path), path.name


def test_the_readme_h1_is_a_picture_with_a_dark_banner_source() -> None:
    h1 = re.search(r"<h1>(.*?)</h1>", _read(README), flags=re.DOTALL)
    assert h1 is not None
    assert "<picture>" in h1.group(1)
    assert 'media="(prefers-color-scheme: dark)" srcset="docs/img/banner.dark.svg"' in h1.group(1)
    assert '<img src="docs/img/banner.svg"' in h1.group(1)


def test_the_series_colours_are_the_swiss_ink_grey_and_red() -> None:
    source = _read(ROOT / "docs" / "report" / "build_figures.py")
    for theme, expected in SWISS_SERIES.items():
        block = re.search(rf'"{theme}": \{{(.*?)\}}', source[source.index("PALETTES = {") :], flags=re.DOTALL)
        assert block is not None
        found = dict(re.findall(r'"(\w+)": "(#[0-9A-Fa-f]{6})"', block.group(1)))
        for key, colour in expected.items():
            assert found[key] == colour, (theme, key)
