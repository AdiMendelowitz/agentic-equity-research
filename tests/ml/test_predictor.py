"""The prediction contract: one scored number, a direction that follows it, a gate on the blend and a replayable file."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

import aer.ml.predictor as predictor_module
from aer.demo.generate import synthetic_series
from aer.ml.constants import PREDICTOR_VERSION
from aer.ml.features import build_feature_matrix
from aer.ml.models import FittedEnsemble, fit_ensemble, train_and_predict
from aer.ml.predictor import BlendGate, Predictor, blend_gate, cv_block, cv_folds, out_of_fold_scores
from aer.ml.targets import ML_LABEL
from aer.models import InvestmentBrief, MLPrediction

PASSED = BlendGate((0.6, 0.6, 0.6, 0.6, 0.6))


class _ConstantPipe:
    def __init__(self, prob: float) -> None:
        self.prob = prob

    def predict_proba(self, X):
        return np.tile([1.0 - self.prob, self.prob], (len(X), 1))


def _stub_ensemble(lgbm: float, logistic: float) -> FittedEnsemble:
    return FittedEnsemble(
        features=("a",),
        lgbm=_ConstantPipe(lgbm),
        logistic=_ConstantPipe(logistic),
        calibrator=None,
        cv_f1_lgbm=0.55,
        cv_f1_logistic=0.55,
        cv_f1_std_lgbm=0.01,
        cv_f1_std_logistic=0.01,
        model_used="logistic",
        gate_passed=True,
        oof_brier=0.25,
        holdout_brier=None,
        trained_on_bars=500,
        up_rate=0.5,
    )


@pytest.fixture(scope="module")
def matrix() -> pd.DataFrame:
    return build_feature_matrix("SYN", prices=synthetic_series("SYN", 700, 7, 0.6).prices)


@settings(max_examples=200, derandomize=True, deadline=None)
@given(st.floats(0.0, 1.0), st.floats(0.0, 1.0))
def test_direction_follows_prob_up_for_any_prediction_the_predictor_builds(lgbm: float, logistic: float) -> None:
    probs, directions = Predictor(_stub_ensemble(lgbm, logistic), PASSED).predict(pd.DataFrame({"a": [0.0]}))
    ml = MLPrediction(ticker="SYN", prob_up=float(probs[0]), direction=directions[0])
    assert (ml.direction == "UP") is (ml.prob_up >= 0.5)


@pytest.mark.parametrize("prob_up,direction", [(0.6, "DOWN"), (0.4, "UP"), (0.6, None), (None, "UP")])
def test_a_mismatched_pair_is_rejected(prob_up: float | None, direction: str | None) -> None:
    with pytest.raises(ValidationError):
        MLPrediction(ticker="SYN", prob_up=prob_up, direction=direction, predictor_version=PREDICTOR_VERSION)


def test_production_code_never_loads_a_model_from_a_file() -> None:
    root = Path(__file__).resolve().parents[2]
    found = [
        (path.relative_to(root).as_posix(), call)
        for folder in ("src", "tools", "app")
        for path in (root / folder).rglob("*.py")
        for call in ("Predictor.load(", "joblib.load(")
        for _ in range(path.read_text(encoding="utf-8").count(call))
    ]
    # the one allowed hit is the body of the test-only loader itself
    assert found == [("src/aer/ml/predictor.py", "joblib.load(")]


def test_saved_predictor_replays_prob_up_and_direction(matrix, tmp_path) -> None:
    ens = fit_ensemble(matrix)
    predictor = Predictor(ens, PASSED)
    assert predictor.save(tmp_path / "SYN_2026-01-01.joblib")
    loaded = Predictor.load(tmp_path / "SYN_2026-01-01.joblib")
    assert loaded.ensemble.lgbm is not None and loaded.ensemble.logistic is not None
    rows = matrix.iloc[-50:]
    probs, directions = predictor.predict(rows)
    loaded_probs, loaded_directions = loaded.predict(rows)
    np.testing.assert_allclose(loaded_probs, probs, rtol=0, atol=1e-12)
    assert loaded_directions == directions
    assert loaded.version == PREDICTOR_VERSION
    assert vars(loaded)["target"] == ML_LABEL
    assert loaded.threshold == 0.5
    assert loaded.ensemble.trained_on_bars == ens.trained_on_bars


def test_load_rejects_another_version(tmp_path) -> None:
    Predictor(_stub_ensemble(0.4, 0.8), PASSED, version="blend-v0").save(tmp_path / "SYN_2026-01-01.joblib")
    with pytest.raises(ValueError, match="blend-v0"):
        Predictor.load(tmp_path / "SYN_2026-01-01.joblib")


def test_load_rejects_another_target(tmp_path) -> None:
    other = replace(ML_LABEL, name="another_target")
    Predictor(_stub_ensemble(0.4, 0.8), PASSED, target=other).save(tmp_path / "SYN_2026-01-01.joblib")
    with pytest.raises(ValueError, match="another_target"):
        Predictor.load(tmp_path / "SYN_2026-01-01.joblib")


def test_load_rejects_an_artefact_with_no_stored_target(tmp_path) -> None:
    predictor = Predictor(_stub_ensemble(0.4, 0.8), PASSED)
    vars(predictor).pop("target")
    predictor.save(tmp_path / "SYN_2026-01-01.joblib")
    with pytest.raises(ValueError, match="no target"):
        Predictor.load(tmp_path / "SYN_2026-01-01.joblib")


def test_prob_up_is_the_number_control_v3_scores(matrix) -> None:
    ens = fit_ensemble(matrix)
    rows = matrix.iloc[-50:]
    probs, _ = Predictor(ens, PASSED).predict(rows)
    np.testing.assert_array_equal(probs, ens.predict_proba_up(rows))


def test_forward_cross_fit_for_a_fold_reads_no_row_of_that_fold_or_later(matrix, monkeypatch) -> None:
    X_cv, y_cv = cv_block(matrix)
    folds = cv_folds(X_cv)
    seen: list[np.ndarray] = []
    real = predictor_module._fit_past

    def _spy(rows, *args):
        seen.append(np.asarray(rows))
        return real(rows, *args)

    monkeypatch.setattr(predictor_module, "_fit_past", _spy)
    blend_gate(X_cv, y_cv)
    assert len(seen) == len(folds) - 1
    for k, rows in enumerate(seen, start=1):
        np.testing.assert_array_equal(np.sort(rows), np.concatenate([test for _, test in folds[:k]]))
        assert rows.max() < folds[k][1].min()


def test_supplied_folds_and_scores_give_the_computed_gate(matrix) -> None:
    X_cv, y_cv = cv_block(matrix)
    folds = cv_folds(X_cv)
    oof = out_of_fold_scores(X_cv, y_cv, folds)
    assert blend_gate(X_cv, y_cv, folds=folds, oof=oof) == blend_gate(X_cv, y_cv)


def test_holdout_fraction_zero_trains_on_every_labelled_row(matrix) -> None:
    labelled = len(matrix.dropna(subset=["label"]))
    ens = fit_ensemble(matrix, holdout_fraction=0.0, deterministic=True)
    assert ens.trained_on_bars == labelled
    assert ens.holdout_brier is None
    assert len(cv_block(matrix, holdout_fraction=0.0)[1]) == labelled


@pytest.mark.integration
def test_blend_gate_rarely_passes_on_shuffled_labels() -> None:
    passed = member_passed = 0
    for seed in range(20):
        frame = build_feature_matrix("SYN", prices=synthetic_series("SYN", 700, seed, 0.0).prices)
        labelled = frame["label"].notna()
        frame.loc[labelled, "label"] = np.random.default_rng(seed).permutation(frame.loc[labelled, "label"].to_numpy())
        passed += blend_gate(*cv_block(frame)).passed
        member_passed += fit_ensemble(frame).gate_passed
    print(f"label shuffle: blend gate passed {passed} of 20, member gate passed {member_passed} of 20")
    assert passed <= 4, f"blend gate passed on {passed} of 20 label-shuffled seeds"


def test_live_path_stores_the_blend_not_a_member(tmp_path) -> None:
    from aer.data.cache import Cache
    from aer.graph import _run_ml_prediction
    from aer.utils.cache import _DomainCache

    brief = InvestmentBrief(ticker="SYN", company_name="Synthetic", recommendation="BUY", conviction=0.7)
    frame = pd.DataFrame({"a": np.zeros(3), "label": [0.0, 1.0, np.nan]})
    with (
        patch(
            "aer.ml.models.fit_ensemble",
            return_value=replace(_stub_ensemble(0.40, 0.80), model_used="lightgbm"),  # DOWN member, UP blend
        ),
        patch("aer.ml.models.FEATURE_COLS", ["a"]),
        patch("aer.ml.predictor.cv_block", return_value=(MagicMock(), MagicMock())),
        patch("aer.ml.predictor.blend_gate", return_value=PASSED),
        patch("aer.ml.features.build_feature_matrix", return_value=frame),
        patch("aer.graph.get_price_history_raw", return_value=frame),
        patch("aer.ml.models.MODEL_DIR", tmp_path),
        patch(
            "aer.graph.agent_cache", return_value=_DomainCache(Cache(db_path=str(tmp_path / "cache.db")), 60, "agent")
        ),
    ):
        ml = _run_ml_prediction({"brief": brief})["brief"].ml_prediction
    assert ml is not None
    assert ml.direction == "UP"
    assert ml.prob_up == pytest.approx(0.60)
    assert ml.prob_up_raw == pytest.approx(0.40)
    assert (ml.cv_f1_macro, ml.cv_f1_std) == (0.55, 0.01)
    assert (ml.blend_cv_f1_mean, ml.blend_cv_f1_std) == pytest.approx((0.6, 0.0))
    assert ml.predictor_version == PREDICTOR_VERSION
    assert ml.agrees_with_llm is True


@pytest.mark.parametrize(
    "version,prob_up,direction",
    [(None, 0.3, "DOWN"), ("blend-v0", 0.3, "DOWN"), (PREDICTOR_VERSION, 0.3, "DOWN"), (PREDICTOR_VERSION, None, "UP")],
)
def test_cache_entry_is_reused_only_for_the_current_predictor(
    version: str | None, prob_up: float | None, direction: str
) -> None:
    from datetime import date

    from aer.graph import _run_ml_prediction

    store: dict[str, object] = {}
    cache = SimpleNamespace(get=store.get, set=store.__setitem__)
    cached = {"ticker": "SYN", "direction": direction, "prob_up": prob_up, "predictor_version": version}
    store[f"ml:SYN:{date.today().isoformat()}"] = cached
    fresh = MLPrediction(ticker="SYN", direction="UP", prob_up=0.7, predictor_version=PREDICTOR_VERSION)
    brief = InvestmentBrief(ticker="SYN", company_name="Synthetic", recommendation="BUY", conviction=0.7)
    with (
        patch("aer.ml.models.train_and_predict", return_value=fresh),
        patch("aer.ml.features.build_feature_matrix", return_value=MagicMock()),
        patch("aer.graph.get_price_history_raw", return_value=MagicMock()),
        patch("aer.graph.agent_cache", return_value=cache),
    ):
        ml = _run_ml_prediction({"brief": brief})["brief"].ml_prediction
    reused = version == PREDICTOR_VERSION and prob_up is not None
    assert ml.prob_up == (prob_up if reused else fresh.prob_up)


def test_blend_gate_applies_both_thresholds() -> None:
    assert PASSED.passed
    assert not BlendGate((0.3, 0.7, 0.2, 0.8, 0.1)).passed
    assert not BlendGate((0.5, 0.5, 0.5, 0.5, 0.5)).passed
    assert replace(PASSED, fold_f1=(0.52,) * 5).passed


def test_a_latest_bar_with_a_missing_feature_is_skipped_before_any_fit(monkeypatch) -> None:
    prices = synthetic_series("SYN", 700, 7, 0.6).prices.copy()
    prices.loc[prices.index[-1], "Volume"] = np.nan
    stale = build_feature_matrix("SYN", prices=prices)
    assert stale.index[-1] == prices.index[-2]
    fits: list[pd.DataFrame] = []
    monkeypatch.setattr("aer.ml.models.fit_ensemble", lambda frame, **kwargs: fits.append(frame))
    ml = train_and_predict(stale, "SYN", latest_bar=prices.index[-1])
    assert ml.prediction_skipped is True
    assert (ml.model_used, ml.prob_up, ml.direction) == ("none", None, None)
    assert ml.predictor_version == PREDICTOR_VERSION
    assert fits == []


def test_a_complete_latest_bar_predicts_as_without_the_date_check(matrix, monkeypatch) -> None:
    monkeypatch.setattr("aer.ml.predictor.blend_gate", lambda *a, **k: PASSED)
    checked = train_and_predict(matrix, "SYN", latest_bar=matrix.index[-1])
    unchecked = train_and_predict(matrix, "SYN")
    assert checked.prediction_skipped is False
    assert checked.prob_up == pytest.approx(unchecked.prob_up, abs=1e-12)


def test_live_path_passes_the_date_of_the_newest_price_bar(tmp_path) -> None:
    from aer.data.cache import Cache
    from aer.graph import _run_ml_prediction
    from aer.utils.cache import _DomainCache

    prices = synthetic_series("SYN", 700, 7, 0.6).prices
    brief = InvestmentBrief(ticker="SYN", company_name="Synthetic", recommendation="BUY", conviction=0.7)
    fresh = MLPrediction(ticker="SYN", prediction_skipped=True, predictor_version=PREDICTOR_VERSION)
    with (
        patch("aer.graph.get_price_history_raw", return_value=prices) as fetch,
        patch("aer.ml.features.build_feature_matrix", return_value=MagicMock()) as build,
        patch("aer.ml.models.train_and_predict", return_value=fresh) as train,
        patch(
            "aer.graph.agent_cache", return_value=_DomainCache(Cache(db_path=str(tmp_path / "cache.db")), 60, "agent")
        ),
    ):
        _run_ml_prediction({"brief": brief})
    fetch.assert_called_once_with("SYN", period="3y")
    assert build.call_args.kwargs["prices"] is prices
    assert train.call_args.kwargs["latest_bar"] == prices.index[-1]
