"""Tests for the LangGraph pipeline: synthesis output validation, the synthesis node, opinion rows, the ML node."""

import json
import sqlite3
import sys
from unittest.mock import MagicMock, patch

import pytest
from pydantic import ValidationError

from aer.data.cache import TTL_BRIEF, Cache
from aer.models import AgentOutput, InvestmentBrief, MLPrediction
from aer.utils.cache import _DomainCache, market_aware_ttl


@pytest.fixture
def fresh_cache(tmp_path) -> Cache:
    return Cache(db_path=str(tmp_path / "graph.db"))


@pytest.fixture
def fresh_brief_cache(fresh_cache: Cache) -> _DomainCache:
    """_DomainCache wrapping fresh_cache with brief domain (callable TTL)."""
    return _DomainCache(fresh_cache, lambda: market_aware_ttl(TTL_BRIEF), "brief")


def _agent(name: str) -> AgentOutput:
    return AgentOutput(agent_name=name, content=f"{name} analysis", confidence=0.8)


def _brief(ticker: str = "AAPL") -> InvestmentBrief:
    return InvestmentBrief(
        ticker=ticker,
        company_name="Apple Inc.",
        exchange="NASDAQ",
        sector="Technology",
        current_price=185.5,
        price_target=210.0,
        recommendation="BUY",
        conviction=0.75,
        summary="Strong fundamentals and momentum.",
        fundamental=_agent("fundamental"),
        technical=_agent("technical"),
        macro=_agent("macro"),
        sentiment=_agent("sentiment"),
        positioning=_agent("positioning"),
        risks=["Rate sensitivity", "Competition"],
        catalysts=["Services growth", "AI integration"],
        time_horizon="medium",
    )


class TestSynthesisOutput:
    @pytest.mark.parametrize("rec", ["BUY", "HOLD", "SELL", "AVOID"])
    def test_valid_recommendation(self, rec: str) -> None:
        from aer.graph import SynthesisOutput

        s = SynthesisOutput(recommendation=rec, conviction=0.7, summary="test", risks=["r"], catalysts=["c"])
        assert s.recommendation == rec

    def test_invalid_recommendation_raises(self) -> None:
        from aer.graph import SynthesisOutput

        with pytest.raises(ValidationError):
            SynthesisOutput(recommendation="STRONG_BUY", conviction=0.7, summary="", risks=[], catalysts=[])

    def test_conviction_below_zero_raises(self) -> None:
        from aer.graph import SynthesisOutput

        with pytest.raises(ValidationError):
            SynthesisOutput(recommendation="HOLD", conviction=-0.1, summary="", risks=[], catalysts=[])

    def test_conviction_above_one_raises(self) -> None:
        from aer.graph import SynthesisOutput

        with pytest.raises(ValidationError):
            SynthesisOutput(recommendation="HOLD", conviction=1.1, summary="", risks=[], catalysts=[])

    def test_price_target_can_be_none(self) -> None:
        from aer.graph import SynthesisOutput

        s = SynthesisOutput(
            recommendation="HOLD", conviction=0.5, price_target=None, summary="neutral", risks=[], catalysts=[]
        )
        assert s.price_target is None

    @pytest.mark.parametrize("th", ["short", "medium", "long"])
    def test_valid_time_horizons(self, th: str) -> None:
        from aer.graph import SynthesisOutput

        s = SynthesisOutput(
            recommendation="HOLD", conviction=0.5, time_horizon=th, summary="neutral", risks=[], catalysts=[]
        )
        assert s.time_horizon == th


class TestSynthesisOptimizations:
    def test_synth_system_prompt_is_long_by_a_character_estimate(self) -> None:
        """A length heuristic of four characters per token; it does not measure a provider's token count."""
        from aer.utils.prompt_builders import _SYNTH_SYSTEM_BASE

        token_estimate = len(_SYNTH_SYSTEM_BASE) // 4
        assert token_estimate > 1024, f"_SYNTH_SYSTEM_BASE is about {token_estimate} tokens by character count"

    def test_synthesis_needs_two_agents_with_output(self) -> None:
        from aer.graph import _synthesize

        state = _synthesis_state()
        for name in ("technical", "macro", "sentiment", "positioning"):
            state[name] = None
        with patch("aer.graph.complete") as mock_complete:
            with pytest.raises(RuntimeError, match="synthesis needs two"):
                _synthesize(state)
        assert mock_complete.call_count == 0

    def test_synthesize_sends_the_built_prompt_through_the_llm_client(self) -> None:
        """The prompt builder's text reaches complete() on the synthesis tier, checked by behaviour."""
        from aer.graph import _synthesize

        payload = {
            "recommendation": "BUY",
            "conviction": 0.7,
            "summary": "strong outlook",
            "risks": ["rate risk"],
            "catalysts": ["services growth"],
        }
        response = MagicMock()
        response.content = json.dumps(payload)
        calls: list[dict] = []

        def _complete(**kwargs):
            calls.append(kwargs)
            return response

        with (
            patch("aer.graph.build_synthesis_user_message", return_value="PROMPT-MARKER") as builder,
            patch("aer.graph.complete", side_effect=_complete),
            patch("aer.graph.get_recommendation_log_store") as mock_log_store,
        ):
            mock_log_store.return_value.log = MagicMock()
            result = _synthesize(_synthesis_state())

        assert builder.call_count == 1
        assert builder.call_args.args[0] == "AAPL"
        assert set(builder.call_args.args[1]) == {"fundamental", "technical", "macro", "sentiment", "positioning"}
        assert len(calls) == 1
        assert calls[0]["user_message"].startswith("PROMPT-MARKER")
        assert calls[0]["tier"] == "SYNTHESIS"
        assert result["brief"].recommendation == "BUY"


class TestOpinionRows:
    def _state(self) -> dict:
        return {
            "ticker": "AAPL",
            "fundamental": _agent("fundamental"),
            "technical": None,
            "macro": _agent("macro"),
            "sentiment": None,
            "positioning": _agent("positioning"),
            "brief": _brief(),
        }

    def test_rows_only_for_agents_that_produced_output(self) -> None:
        """An agent with no output gets no opinion row, and every row carries the synthesis recommendation."""
        from aer.graph import _post_process

        recorded: list = []

        def _record(opinion) -> bool:
            recorded.append(opinion)
            return True

        with (
            patch("aer.graph.record_opinion", side_effect=_record),
            patch("aer.data.price_targets.compute_price_targets", return_value=None),
            patch("aer.risk.factors.get_factor_loadings", return_value=None),
            patch("aer.risk.walkforward.run_walk_forward", return_value=None),
        ):
            _post_process(self._state())

        assert [o.agent_name for o in recorded] == ["fundamental", "macro", "positioning"]
        assert {o.signal for o in recorded} == {"BUY"}
        assert all(o.confidence == 0.8 and o.conviction == 0.75 for o in recorded)


def _synthesis_state() -> dict:
    """Minimal BriefState for direct _synthesize() unit testing."""
    fund = AgentOutput(
        agent_name="fundamental",
        content="test",
        confidence=0.8,
        metadata={"price": 185.5},
    )
    return {
        "ticker": "AAPL",
        "fundamental": fund,
        "technical": _agent("technical"),
        "macro": _agent("macro"),
        "sentiment": _agent("sentiment"),
        "positioning": _agent("positioning"),
        "company_info": {"name": "Apple Inc.", "exchange": "NASDAQ", "sector": "Technology", "currency": "USD"},
        "brief": None,
        "backtesting": None,
        "options_strategy": None,
    }


class TestSynthesisTruncationResilience:
    def _response(self, data: dict) -> MagicMock:
        m = MagicMock()
        m.content = json.dumps(data)
        return m

    def _full(self) -> dict:
        return {
            "recommendation": "BUY",
            "conviction": 0.7,
            "summary": "strong outlook",
            "risks": ["rate risk", "competition"],
            "catalysts": ["AI growth", "services expansion"],
        }

    def test_empty_catalysts_retries_with_higher_token_limit(self) -> None:
        """Empty catalysts on attempt 0 triggers a retry with max_tokens=2500."""
        from aer.graph import _synthesize

        responses = [
            self._response({**self._full(), "catalysts": []}),
            self._response(self._full()),
        ]
        call_kwargs: list[dict] = []

        def _complete(**kwargs):
            call_kwargs.append(kwargs)
            return responses[len(call_kwargs) - 1]

        with (
            patch("aer.graph.complete", side_effect=_complete),
            patch("aer.graph.get_recommendation_log_store") as mock_log_store,
        ):
            mock_log_store.return_value.log = MagicMock()
            _synthesize(_synthesis_state())

        assert len(call_kwargs) == 2, "expected retry — 2 complete() calls"
        assert call_kwargs[0]["max_tokens"] == 2000
        assert call_kwargs[1]["max_tokens"] == 2500

    def test_empty_risks_retries_with_higher_token_limit(self) -> None:
        """Empty risks on attempt 0 triggers a retry with max_tokens=2500."""
        from aer.graph import _synthesize

        responses = [
            self._response({**self._full(), "risks": []}),
            self._response(self._full()),
        ]
        call_kwargs: list[dict] = []

        def _complete(**kwargs):
            call_kwargs.append(kwargs)
            return responses[len(call_kwargs) - 1]

        with (
            patch("aer.graph.complete", side_effect=_complete),
            patch("aer.graph.get_recommendation_log_store") as mock_log_store,
        ):
            mock_log_store.return_value.log = MagicMock()
            _synthesize(_synthesis_state())

        assert len(call_kwargs) == 2
        assert call_kwargs[1]["max_tokens"] == 2500

    def test_full_synthesis_does_not_retry(self) -> None:
        """No retry when catalysts and risks are both populated."""
        from aer.graph import _synthesize

        call_kwargs: list[dict] = []

        def _complete(**kwargs):
            call_kwargs.append(kwargs)
            return self._response(self._full())

        with (
            patch("aer.graph.complete", side_effect=_complete),
            patch("aer.graph.get_recommendation_log_store") as mock_log_store,
        ):
            mock_log_store.return_value.log = MagicMock()
            _synthesize(_synthesis_state())

        assert len(call_kwargs) == 1, "expected no retry for complete synthesis"

    def test_warning_logged_on_empty_catalysts(self, caplog) -> None:
        """A logger.warning must be emitted when catalysts/risks are empty."""
        import logging

        from aer.graph import _synthesize

        responses = [
            self._response({**self._full(), "catalysts": []}),
            self._response(self._full()),
        ]
        idx = [0]

        def _complete(**kwargs):
            r = responses[idx[0]]
            idx[0] += 1
            return r

        with (
            patch("aer.graph.complete", side_effect=_complete),
            patch("aer.graph.get_recommendation_log_store") as mock_log_store,
        ):
            mock_log_store.return_value.log = MagicMock()
            with caplog.at_level(logging.WARNING, logger="aer.graph"):
                _synthesize(_synthesis_state())

        assert any("catalysts/risks empty" in r.message for r in caplog.records)


# ---------------------------------------------------------------------------
# _run_ml_prediction ensemble integration tests
# ---------------------------------------------------------------------------


def _make_ml_state(ticker: str = "AAPL", recommendation: str = "BUY") -> dict:
    """Minimal BriefState for _run_ml_prediction unit tests."""
    from aer.models import InvestmentBrief

    brief = InvestmentBrief(
        ticker=ticker,
        company_name="Apple Inc.",
        exchange="NASDAQ",
        sector="Technology",
        current_price=185.5,
        recommendation=recommendation,
        conviction=0.75,
        summary="test",
        risks=[],
        catalysts=[],
        time_horizon="medium",
    )
    return {
        "ticker": ticker,
        "fundamental": None,
        "technical": None,
        "macro": None,
        "sentiment": None,
        "positioning": None,
        "company_info": None,
        "brief": brief,
        "backtesting": None,
        "options_strategy": None,
    }


class TestRunMLPredictionContract:
    """_run_ml_prediction stores the one prediction train_and_predict returns, compared with the LLM call."""

    def _pred(self) -> MLPrediction:
        return MLPrediction(
            ticker="AAPL",
            direction="UP",
            prob_up=0.59,
            prob_up_raw=0.42,
            calibrated_prob_up=0.63,
            cv_f1_macro=0.58,
            model_used="logistic",
            trained_on_bars=400,
            predictor_version="blend-v1",
        )

    def _run(self, tmp_path, prediction, recommendation: str = "BUY"):
        from aer.data.cache import Cache
        from aer.graph import _run_ml_prediction

        state = _make_ml_state()
        state["brief"].recommendation = recommendation
        cache = _DomainCache(Cache(db_path=str(tmp_path / "ml_test.db")), 60, "agent")
        with patch("aer.ml.models.train_and_predict", return_value=prediction):
            with patch("aer.ml.features.build_feature_matrix", return_value=MagicMock()):
                with patch("aer.graph.get_price_history_raw", return_value=MagicMock()):
                    with patch("aer.graph.agent_cache", return_value=cache):
                        return _run_ml_prediction(state)["brief"].ml_prediction

    def test_run_ml_prediction_agreement_follows_the_blend(self, tmp_path) -> None:
        """The blend says UP while the member's raw probability is below 0.5."""
        ml = self._run(tmp_path, self._pred())
        assert ml.direction == "UP"
        assert ml.prob_up == pytest.approx(0.59)
        assert ml.prob_up_raw == pytest.approx(0.42)
        assert ml.agrees_with_llm is True

    def test_run_ml_prediction_tension_uses_prob_up(self, tmp_path) -> None:
        ml = self._run(tmp_path, self._pred(), recommendation="HOLD")
        assert ml.agrees_with_llm is None
        assert ml.ml_tension == pytest.approx(0.09)

    def test_run_ml_prediction_skipped_is_kept(self, tmp_path) -> None:
        skipped = MLPrediction(ticker="AAPL", prediction_skipped=True, model_used="none", predictor_version="blend-v1")
        ml = self._run(tmp_path, skipped)
        assert ml is not None, "the skipped prediction is kept on the brief"
        assert ml.prediction_skipped is True
        assert ml.prob_up is None and ml.agrees_with_llm is None

    def test_run_ml_prediction_none_result_no_crash(self, tmp_path) -> None:
        """train_and_predict returns None → brief.ml_prediction is None, no exception."""
        assert self._run(tmp_path, None) is None, "ml_prediction must be None when train_and_predict returns None"


def _wrapped_failure(cause: Exception) -> RuntimeError:
    error = RuntimeError("All providers failed")
    error.__cause__ = cause
    return error


def _usable_reply() -> MagicMock:
    response = MagicMock()
    response.content = json.dumps(
        {"recommendation": "BUY", "conviction": 0.7, "summary": "ok", "risks": ["r"], "catalysts": ["c"]}
    )
    return response


class TestSynthesisUnusableReply:
    def test_one_unusable_reply_is_retried(self) -> None:
        from aer.graph import _synthesize
        from aer.utils.llm_client import UnusableReplyError

        outcomes = [_wrapped_failure(UnusableReplyError("No text blocks")), _usable_reply()]
        with (
            patch("aer.graph.complete", side_effect=outcomes) as mock_complete,
            patch("aer.graph.get_recommendation_log_store"),
        ):
            result = _synthesize(_synthesis_state())

        assert mock_complete.call_count == 2
        assert result["brief"].recommendation == "BUY"

    @pytest.mark.parametrize("unusable, calls", [(False, 1), (True, 2)])
    def test_other_causes_and_a_second_unusable_reply_fail(self, unusable: bool, calls: int) -> None:
        from aer.graph import _synthesize
        from aer.utils.llm_client import UnusableReplyError

        cause = UnusableReplyError("Empty text") if unusable else ConnectionError("down")
        with patch("aer.graph.complete", side_effect=_wrapped_failure(cause)) as mock_complete:
            with pytest.raises(RuntimeError, match="Synthesis LLM call failed"):
                _synthesize(_synthesis_state())

        assert mock_complete.call_count == calls


def _stub_run(monkeypatch: pytest.MonkeyPatch, failing: tuple[str, ...] = ()) -> dict:
    """Run the whole graph with stubbed agents, the named ones raising; return the final state."""
    import aer.graph as g
    from aer.agents import fundamental, macro, positioning, sentiment, technical

    modules = {
        "fundamental": fundamental,
        "technical": technical,
        "macro": macro,
        "sentiment": sentiment,
        "positioning": positioning,
    }

    def _stub(name: str):
        def _run(ticker: str) -> object:
            if name in failing:
                raise ConnectionError(f"{name} feed down")
            return _synthesis_state()[name]

        return _run

    for name, module in modules.items():
        monkeypatch.setattr(module, "run", _stub(name))
    monkeypatch.setattr(g, "_post_process", lambda state: {"brief": state["brief"]})
    monkeypatch.setattr(g, "_run_ml_prediction", lambda state: {"brief": state["brief"]})
    monkeypatch.setattr(g, "get_company_info", lambda ticker: {"name": "Apple Inc."})
    monkeypatch.setattr(g, "get_current_price", lambda ticker: 185.5)
    monkeypatch.setattr(g, "complete", lambda **kwargs: _usable_reply())
    monkeypatch.setattr(g, "get_recommendation_log_store", MagicMock())
    initial = {"ticker": "AAPL", "failed_agents": [], "agent_errors": {}}
    return g._build_graph().invoke(initial)


def test_the_news_flag_adds_no_node_and_the_run_completes(monkeypatch: pytest.MonkeyPatch) -> None:
    import aer.graph as g
    from aer.config import reset_settings_cache

    monkeypatch.setenv("NEWS_AGENT_ENABLED", "true")
    reset_settings_cache()
    try:
        assert "news" not in g._build_graph().get_graph().nodes
        assert _stub_run(monkeypatch)["brief"].recommendation == "BUY"
    finally:
        reset_settings_cache()


@pytest.mark.parametrize("name", ["fundamental", "technical", "macro", "sentiment", "positioning"])
def test_a_failed_agent_node_reports_only_its_own_failure(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    import importlib

    import aer.graph as g
    from aer.utils.call_profile import attribute_node

    nodes: list[str | None] = []

    def _raise(ticker: str) -> None:
        nodes.append(attribute_node(sys._getframe()))
        raise ConnectionError(f"{ticker} feed down")

    monkeypatch.setattr(importlib.import_module(f"aer.agents.{name}"), "run", _raise)
    state = {"ticker": "AAPL", "failed_agents": ["earlier"], "agent_errors": {"earlier": "x"}}
    assert getattr(g, f"_run_{name}")(state) == {
        name: None,
        "failed_agents": [name],
        "agent_errors": {name: "AAPL feed down"},
    }
    assert nodes == [name]


def test_two_failed_agents_are_listed_once_each_and_the_brief_is_still_produced(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    final = _stub_run(monkeypatch, failing=("macro", "sentiment"))
    assert sorted(final["failed_agents"]) == ["macro", "sentiment"]
    assert final["agent_errors"] == {"macro": "macro feed down", "sentiment": "sentiment feed down"}
    assert final["brief"].recommendation == "BUY"
    assert final["company_info"] == {"name": "Apple Inc."}


def test_company_info_failure_keeps_the_fundamental_output(monkeypatch: pytest.MonkeyPatch) -> None:
    import aer.graph as g
    from aer.agents import fundamental

    output = _synthesis_state()["fundamental"]
    monkeypatch.setattr(fundamental, "run", lambda ticker: output)
    monkeypatch.setattr(g, "get_company_info", MagicMock(side_effect=ConnectionError("down")))
    assert g._run_fundamental({"ticker": "AAPL"}) == {"fundamental": output}


def test_a_brief_survives_when_the_failed_agents_data_source_is_still_down(monkeypatch: pytest.MonkeyPatch) -> None:
    import aer.graph as g

    down = MagicMock(side_effect=ConnectionError("down"))
    monkeypatch.setattr(g, "get_company_info", down)
    monkeypatch.setattr(g, "get_current_price", down)
    monkeypatch.setattr(g, "complete", lambda **kwargs: _usable_reply())
    state = {**_synthesis_state(), "fundamental": None, "company_info": None, "failed_agents": ["fundamental"]}
    brief = g._synthesize(state)["brief"]
    assert (brief.recommendation, brief.current_price) == ("BUY", None)
    assert down.call_count == 2


def test_a_defect_in_synthesis_keeps_its_own_type(monkeypatch: pytest.MonkeyPatch) -> None:
    import aer.graph as g

    monkeypatch.setattr(g, "complete", MagicMock(side_effect=TypeError("unexpected keyword")))
    with pytest.raises(TypeError, match="unexpected keyword"):
        g._synthesize(_synthesis_state())


@pytest.mark.parametrize(("error", "stops"), [(sqlite3.OperationalError("locked"), False), (KeyError("typo"), True)])
def test_only_storage_errors_in_the_recommendation_log_are_tolerated(
    monkeypatch: pytest.MonkeyPatch, error: Exception, stops: bool
) -> None:
    import aer.graph as g

    store = MagicMock()
    store.log.side_effect = error
    monkeypatch.setattr(g, "complete", lambda **kwargs: _usable_reply())
    monkeypatch.setattr(g, "get_recommendation_log_store", lambda: store)
    if stops:
        with pytest.raises(KeyError):
            g._synthesize(_synthesis_state())
    else:
        assert g._synthesize(_synthesis_state())["brief"].recommendation == "BUY"
