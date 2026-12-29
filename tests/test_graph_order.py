"""The ML node is a second opinion that runs last: it follows synthesis and post-processing, no model-call node is
downstream of it, and running it changes only the brief's ML prediction. The README, the architecture page and
CITATION.cff describe it this way."""

from __future__ import annotations

from typing import cast
from unittest.mock import MagicMock, patch

from aer.data.cache import Cache
from aer.models import InvestmentBrief, MLPrediction
from aer.utils.cache import _DomainCache

AGENT_NODES = {"fundamental", "technical", "macro", "sentiment", "positioning"}
LLM_NODES = AGENT_NODES | {"synthesize"}


def _edges() -> set[tuple[str, str]]:
    import aer.graph as g

    return {(e.source, e.target) for e in g._build_graph().get_graph().edges}


def _downstream(edges: set[tuple[str, str]], start: str) -> set[str]:
    seen: set[str] = set()
    todo = [start]
    while todo:
        node = todo.pop()
        for source, target in edges:
            if source == node and target not in seen:
                seen.add(target)
                todo.append(target)
    return seen


def test_the_ml_node_runs_after_synthesis_and_post_processing() -> None:
    edges = _edges()
    upstream = {s for s, t in edges if t == "ml_prediction"}
    assert upstream == {"post_process"}
    assert "post_process" in _downstream(edges, "synthesize")


def test_no_model_call_node_is_downstream_of_the_ml_node() -> None:
    edges = _edges()
    assert _downstream(edges, "ml_prediction") == {"__end__"}
    assert not (_downstream(edges, "ml_prediction") & LLM_NODES)


def test_running_the_ml_node_changes_only_the_ml_prediction(tmp_path) -> None:
    from aer.graph import BriefState, _run_ml_prediction

    brief = InvestmentBrief(
        ticker="AAPL", company_name="Apple Inc.", exchange="NASDAQ", sector="Technology", current_price=185.5,
        recommendation="BUY", conviction=0.75, summary="test", risks=[], catalysts=[], time_horizon="medium",
    )  # fmt: skip
    before = brief.model_dump(exclude={"ml_prediction"})
    state = cast(BriefState, {"ticker": "AAPL", "brief": brief})
    down = MLPrediction(
        ticker="AAPL", direction="DOWN", prob_up=0.2, prob_up_raw=0.25, cv_f1_macro=0.6, model_used="logistic",
        trained_on_bars=400, predictor_version="blend-v1",
    )  # fmt: skip
    cache = _DomainCache(Cache(db_path=str(tmp_path / "ml.db")), 60, "agent")
    with (
        patch("aer.ml.models.train_and_predict", return_value=down),
        patch("aer.graph.get_price_history_raw", return_value=MagicMock()),
        patch("aer.ml.features.build_feature_matrix", return_value=MagicMock()),
        patch("aer.graph.agent_cache", return_value=cache),
    ):
        out = _run_ml_prediction(state)["brief"]
    assert out.ml_prediction is not None and out.ml_prediction.direction == "DOWN"
    assert out.model_dump(exclude={"ml_prediction"}) == before, "a DOWN prediction left a BUY brief unchanged"
