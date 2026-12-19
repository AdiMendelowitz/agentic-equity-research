"""Values that docstrings in the prefetch layer state are pinned here."""

from __future__ import annotations

from types import SimpleNamespace

from aer.prefetch.circuit_breaker import DATA_UNAVAILABLE_SENTINEL, mark_section_unavailable
from aer.prefetch.manifest import MANIFEST


def test_the_unavailable_sentinel_is_the_value_the_docstrings_state() -> None:
    assert DATA_UNAVAILABLE_SENTINEL == "data-unavailable"


def test_a_tripped_section_stores_the_sentinel() -> None:
    brief = SimpleNamespace(degraded=False, data_freshness=None)
    mark_section_unavailable(brief, "prices")  # type: ignore[arg-type]
    assert brief.degraded is True
    assert brief.data_freshness == {"prices": "data-unavailable"}


def test_three_specs_carry_a_date_stamped_cache_key() -> None:
    stamped = sorted(spec.name for spec in MANIFEST if "{date_str}" in spec.cache_key_template)
    assert stamped == ["factors:ken_french_daily", "news", "options:regime"]
