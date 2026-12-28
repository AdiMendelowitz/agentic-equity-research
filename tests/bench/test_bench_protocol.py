"""The rolling-origin protocol of design section 3."""

from __future__ import annotations

from aer.bench import protocol, universe
from aer.bench.arms import B4, origins_of, training_rows


def test_origins_are_the_registered_ones() -> None:
    size = protocol.BENCH
    assert size.burn_in == (610, 670, 730, 790)
    twenty, sixty, yearly = (protocol.window_origins(c, size) for c in protocol.CADENCES)
    assert twenty == tuple(range(850, 1095, 20)) and len(twenty) == 13
    assert sixty == (850, 910, 970, 1030, 1090)
    assert yearly == (850,)
    assert set(sixty) | set(yearly) <= set(twenty)
    assert origins_of(B4, size) == (610, 670, 730, 790, *sixty)


def test_each_session_is_predicted_by_the_latest_fit() -> None:
    assert protocol.segments((850, 910, 970), 1000) == [(850, 910), (910, 970), (970, 1000)]


def test_matching_and_scored_periods() -> None:
    assert protocol.matching_sessions(protocol.BENCH) == range(850, 950)
    assert protocol.scored_sessions(protocol.BENCH) == range(950, 1095)


def test_no_training_label_resolves_after_its_origin() -> None:
    frame = universe.build_universe("s03-hom", universe.PILOT_SEED, 1)["SYN1"]
    for origin in origins_of(B4, protocol.BENCH):
        train = training_rows(frame, origin)
        assert train.index.max() + 5 == origin
        assert train["label"].notna().all()


def test_the_first_burn_in_origin_has_at_least_400_labelled_training_rows() -> None:
    for ticker, frame in universe.build_universe("s03-hom", universe.PILOT_SEED, 25).items():
        assert training_rows(frame, 610)["label"].notna().sum() >= 400, ticker
