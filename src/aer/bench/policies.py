"""The abstention policies of design section 4, each on one ticker's B4 probabilities.

G3 takes the sessions from the first burn-in origin; the others take the sessions from 850.
"""

import math

import numpy as np

from aer.ml.constants import DECISION_THRESHOLD, PREDICTION_HORIZON_DAYS

ACI_STEP = 0.005
ACI_POOL = 250
ALPHA_GRID = tuple(k / 100 for k in range(1, 51))


def conformal_quantile(pool: np.ndarray, alpha: float) -> float:
    """The ceil((n + 1)(1 - alpha))-th smallest score: alpha 0 gives a full set, alpha 1 an empty one."""
    rank = math.ceil((len(pool) + 1) * (1.0 - alpha) - 1e-9)
    if rank > len(pool):
        return math.inf
    return -math.inf if rank <= 0 else float(np.partition(pool, rank - 1)[rank - 1])


def _set(prob_up: float, quantile: float) -> tuple[bool, bool]:
    """Whether DOWN and UP are in the prediction set; the nonconformity is one minus the class probability."""
    return prob_up <= quantile, 1.0 - prob_up <= quantile


def initial_alpha(prob: np.ndarray, pool: np.ndarray, c_star: float) -> float:
    """Smallest grid alpha whose coverage on these predictions, with a fixed pool, is at least c_star."""
    for alpha in ALPHA_GRID:
        q = conformal_quantile(pool, alpha)
        if np.mean([down != up for down, up in (_set(p, q) for p in prob)]) >= c_star:
            return alpha
    return ALPHA_GRID[-1]


def adaptive_conformal(
    prob: np.ndarray, label: np.ndarray, window: int, matching: int, c_star: float
) -> tuple[np.ndarray, np.ndarray]:
    """(call, predicted up) for the rows from position window on. window is the position of session 850."""
    scores = np.where(label == 1, 1.0 - prob, prob)
    resolved = window - PREDICTION_HORIZON_DAYS + 1
    pool = scores[max(0, resolved - ACI_POOL) : resolved]
    target = alpha = initial_alpha(prob[window : window + matching], pool, c_star)
    n = len(prob) - window
    call, up, miss = np.zeros(n, bool), np.zeros(n, bool), np.zeros(n)
    for t in range(n):
        resolved = window + t - PREDICTION_HORIZON_DAYS + 1
        q = conformal_quantile(scores[max(0, resolved - ACI_POOL) : resolved], alpha)
        down_in, up_in = _set(prob[window + t], q)
        call[t], up[t] = down_in != up_in, up_in
        miss[t] = not (up_in if label[window + t] == 1 else down_in)
        if t >= PREDICTION_HORIZON_DAYS:
            alpha = min(1.0, max(0.0, alpha + ACI_STEP * (target - miss[t - PREDICTION_HORIZON_DAYS])))
    return call, up


def gate_policy(prob: np.ndarray, gate: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """G1: a call whenever the blend gate of the current refit passed."""
    return gate == 1, prob >= DECISION_THRESHOLD


def margin_policy(prob: np.ndarray, matching: int, c_star: float) -> tuple[np.ndarray, np.ndarray]:
    """G2: a call at least as far from 0.5 as the (1 - c*) quantile of the matching period's distances."""
    distance = np.abs(prob - DECISION_THRESHOLD)
    return distance >= np.quantile(distance[:matching], 1.0 - c_star), prob >= DECISION_THRESHOLD


def most_confident(prob: np.ndarray, coverage: float) -> np.ndarray:
    """The ceil(coverage * n) sessions farthest from 0.5, for a risk-coverage curve; ties go to the earlier session."""
    order = np.argsort(-np.abs(prob - DECISION_THRESHOLD), kind="stable")
    call = np.zeros(len(prob), bool)
    call[order[: math.ceil(coverage * len(prob) - 1e-9)]] = True
    return call


def random_abstention(prob: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """G4 at its expectation: every session weighs equally, so its selective risk is the base error rate."""
    return np.ones(len(prob), bool), prob >= DECISION_THRESHOLD
