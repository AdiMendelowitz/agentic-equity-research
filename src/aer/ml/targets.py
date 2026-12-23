"""The two targets that are both called "up". The model is trained on one and recorded calls are scored on the other."""

from dataclasses import dataclass

from aer.ml.constants import PREDICTION_HORIZON_DAYS, ROUND_TRIP_COST_BPS


@dataclass(frozen=True)
class Target:
    name: str
    horizon_sessions: int
    threshold_bps: float
    adjusted_closes: bool
    shift_sessions: int
    split_guard: bool
    definition: str


ML_LABEL = Target(
    name="ml_up5_net10bp_unadjusted",
    horizon_sessions=PREDICTION_HORIZON_DAYS,
    threshold_bps=ROUND_TRIP_COST_BPS,
    adjusted_closes=False,
    shift_sessions=0,
    split_guard=True,
    definition=(
        "Return over 5 sessions above 10 basis points, on split-adjusted, dividend-unadjusted closes, with no label "
        "when a split falls inside the window"
    ),
)

RECORDED_ENDPOINT = Target(
    name="call_up5_gt0_adjusted_shift1",
    horizon_sessions=PREDICTION_HORIZON_DAYS,
    threshold_bps=0.0,
    adjusted_closes=True,
    shift_sessions=1,
    split_guard=False,
    definition=(
        "Return over 5 sessions above zero, on adjusted closes, in a window that starts one session after the ML "
        "label's: from the close of the brief day to the close five sessions later"
    ),
)
