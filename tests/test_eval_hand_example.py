"""A ten-row fold scored by hand: the bound template's row 1 mean and D = 1 interval equal the hand values."""

from __future__ import annotations

import math
from datetime import date
from fractions import Fraction

import pandas as pd

from aer.evaluation.scoring import bound_template

# Date 1 holds one row, so every row on it scores 0.
# Date 2 calls up on all three rows, so u is constant and every row on it scores 0.
# Date 3 is ordinary: u = (1, 1, 1, 0, 0, 0) and y = (1, 1, 0, 0, 0, 1), so p_d = a_d = 1/2 and each row scores
# 2 (u - 1/2)(y - 1/2), which is +1/2 when the call matches the outcome and -1/2 when it does not.
FOLD = [
    (date(2026, 1, 5), True, True),
    (date(2026, 1, 6), True, True),
    (date(2026, 1, 6), True, False),
    (date(2026, 1, 6), True, True),
    (date(2026, 1, 7), True, True),
    (date(2026, 1, 7), True, True),
    (date(2026, 1, 7), True, False),
    (date(2026, 1, 7), False, False),
    (date(2026, 1, 7), False, False),
    (date(2026, 1, 7), False, True),
]
N = 10
# Scores: four zeros, then +1/2, +1/2, -1/2, +1/2, +1/2, -1/2. Their sum is 1, so the mean is 1/10.
EXPECTED_MEAN = Fraction(1, 10)
# Sum of squares 6 x 1/4 = 3/2; centred sum of squares 3/2 - 1^2 / 10 = 7/5; ddof 1 variance (7/5) / 9 = 7/45.
EXPECTED_VARIANCE = Fraction(7, 45)
# Contract line 69 at D = 1: m +/- 1.96 x sqrt(D x s^2 / n), so the half-width is 1.96 x sqrt(7/450).
EXPECTED_HALF_SQUARED = EXPECTED_VARIANCE / N


def frame(rows: list[tuple[date, bool, bool]]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "brief_date": [r[0] for r in rows],
            "ticker": [f"T{i}" for i in range(len(rows))],
            "pred_up": [r[1] for r in rows],
            "actual_up": [r[2] for r in rows],
        }
    )


def test_hand_values_hold_together() -> None:
    assert len(FOLD) == N <= 12
    assert EXPECTED_HALF_SQUARED == Fraction(7, 450)


def test_bound_template_matches_the_hand_calculation() -> None:
    first = bound_template(frame(FOLD))[0]
    half = 1.96 * math.sqrt(float(EXPECTED_HALF_SQUARED))
    assert first.design_effect == 1.0 and first.n == N
    assert abs(first.row1_mean - float(EXPECTED_MEAN)) < 1e-12
    assert abs(first.row1_lower - (float(EXPECTED_MEAN) - half)) < 1e-12
    assert abs(first.row1_upper - (float(EXPECTED_MEAN) + half)) < 1e-12


def test_swapping_two_outcomes_inside_the_ordinary_date_moves_the_mean() -> None:
    swapped = list(FOLD)
    # Swap the outcomes of the first up call (y = 1) and the first down call (y = 0) on date 3.
    swapped[4], swapped[7] = (swapped[4][0], True, False), (swapped[7][0], False, True)
    before = bound_template(frame(FOLD))[0].row1_mean
    after = bound_template(frame(swapped))[0].row1_mean
    assert abs(before - after) > 1e-9
