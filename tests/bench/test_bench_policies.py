"""The gate and adaptive conformal policies."""

from __future__ import annotations

import math

import numpy as np

from aer.bench import policies


def test_quantile_gives_a_full_set_at_alpha_0_and_an_empty_one_at_alpha_1() -> None:
    pool = np.array([0.4, 0.1, 0.3, 0.2])
    assert policies.conformal_quantile(pool, 0.0) == math.inf
    assert policies.conformal_quantile(pool, 1.0) == -math.inf
    assert policies.conformal_quantile(pool, 0.4) == 0.3  # rank ceil(5 * 0.6) = 3


def test_adaptive_conformal_uses_only_resolved_labels() -> None:
    rng = np.random.default_rng(0)
    prob, label = rng.uniform(0.05, 0.95, 90), rng.integers(0, 2, 90)
    call, up = policies.adaptive_conformal(prob, label, window=60, matching=20, c_star=0.5)
    assert call.shape == up.shape == (30,) and 0 < call.sum() < 30
    later = label.copy()
    later[70:] = 1 - later[70:]  # sessions 70 on resolve at 75 and can reach no decision before position 75
    changed_call, changed_up = policies.adaptive_conformal(prob, later, window=60, matching=20, c_star=0.5)
    assert (changed_call[:15] == call[:15]).all() and (changed_up[:15] == up[:15]).all()


def test_gate_policy_calls_exactly_where_the_gate_passed() -> None:
    call, up = policies.gate_policy(np.array([0.5, 0.4]), np.array([1, 0]))
    assert call.tolist() == [True, False] and up.tolist() == [True, False]
