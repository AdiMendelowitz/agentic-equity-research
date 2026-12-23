"""The ML label and the recorded-call endpoint are two named targets, and the documents state both."""

from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

from aer.evaluation.spec import DEFAULT_SPEC
from aer.ml.features import label_series
from aer.ml.targets import ML_LABEL, RECORDED_ENDPOINT

ROOT = Path(__file__).resolve().parents[2]


def test_ml_label_on_a_ten_row_frame() -> None:
    index = pd.bdate_range("2023-03-01", periods=10)
    # five-session returns of rows 0 to 4: 20 bps, 5 bps, -20 bps, 15 bps, 20 bps with a split inside
    close = [100.0] * 5 + [100.2, 100.05, 99.8, 100.15, 100.2]
    splits = [0.0] * 9 + [2.0]
    labels = label_series(pd.DataFrame({"Close": close, "Stock Splits": splits}, index=index))
    assert labels.to_dict() == {index[0]: 1.0, index[1]: 0.0, index[2]: 0.0, index[3]: 1.0}
    assert (ML_LABEL.horizon_sessions, ML_LABEL.shift_sessions, ML_LABEL.split_guard) == (5, 0, True)


@pytest.mark.parametrize("move,direction", [(0.01, "UP"), (0.0, "DOWN")])
def test_recorded_rule_matches_the_scorer(tmp_path, monkeypatch, move: float, direction: str) -> None:
    import sqlite3
    from datetime import datetime
    from zoneinfo import ZoneInfo

    import aer.evaluation.weekly_scorer as ws
    from aer.models import InvestmentBrief

    monkeypatch.setattr(ws, "_EVAL_DB_PATH", tmp_path / "eval.db")
    eastern = ZoneInfo("America/New_York")
    monkeypatch.setattr(ws, "_now_et", lambda: datetime(2026, 10, 2, 12, tzinfo=eastern))
    ws.record_brief_generated(
        InvestmentBrief(ticker="SYN", company_name="Synthetic", recommendation="BUY", conviction=0.6), {}
    )
    monkeypatch.setattr(ws, "_now_et", lambda: datetime(2026, 10, 12, 17, tzinfo=eastern))
    closes = {"2026-10-02": 100.0, "2026-10-09": 100.0 + move}

    def _download(ticker, start, end, **kwargs):
        assert kwargs["auto_adjust"] is RECORDED_ENDPOINT.adjusted_closes
        keep = {d: c for d, c in closes.items() if str(start) <= d < str(end)}
        return pd.DataFrame({"Close": list(keep.values())}, index=pd.DatetimeIndex(list(keep)))

    with patch("aer.evaluation.weekly_scorer.yf.download", side_effect=_download):
        assert ws.resolve_pending_outcomes() == 1
    conn = sqlite3.connect(str(tmp_path / "eval.db"))
    stored = conn.execute("SELECT actual_direction FROM agent_eval").fetchone()[0]
    conn.close()
    assert stored == direction
    assert RECORDED_ENDPOINT.threshold_bps == 0.0
    assert RECORDED_ENDPOINT.shift_sessions == 1
    assert RECORDED_ENDPOINT.horizon_sessions == DEFAULT_SPEC.resolution_lag_trading_days


@pytest.mark.parametrize("page", ["docs/cards/model-card.md", "docs/evaluation.md"])
def test_documents_name_and_define_both_targets(page: str) -> None:
    text = (ROOT / page).read_text(encoding="utf-8")
    for target in (ML_LABEL, RECORDED_ENDPOINT):
        assert f"| `{target.name}` | {target.definition} |" in text
