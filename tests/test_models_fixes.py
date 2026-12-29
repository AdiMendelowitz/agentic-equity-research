"""Tests for the purge gap, out-of-fold Brier score, cross-fitted calibration and FittedEnsemble."""

import dataclasses
import logging
import math
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.metrics import brier_score_loss, f1_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from aer.ml import models as ml_models
from aer.ml.constants import (
    CV_F1_MEAN_MINIMUM,
    CV_F1_STD_HARD_LIMIT,
    CV_TEST_SIZE_BARS,
    FEATURE_COLS,
    MIN_TRAINING_BARS,
    N_CV_SPLITS,
    PURGE_GAP_BARS,
)
from aer.ml.models import (
    HOLDOUT_FRACTION,
    FittedEnsemble,
    _cross_validate,
    _fold_f1,
    _holdout_brier,
    _make_lgbm,
    _make_logistic,
    _make_pipeline,
    _split_cv_holdout,
    fit_ensemble,
    train_and_predict,
)
from aer.ml.predictor import BlendGate

N_LABELLED = 480
N_UNLABELLED = 3


def _frame(n_labelled: int = N_LABELLED, n_unlabelled: int = N_UNLABELLED, seed: int = 7) -> pd.DataFrame:
    """Feature frame with a nonlinear label (sign of a product), so LightGBM can beat the logistic model."""
    rng = np.random.default_rng(seed)
    n = n_labelled + n_unlabelled
    data = rng.normal(size=(n, len(FEATURE_COLS)))
    df = pd.DataFrame(data, columns=FEATURE_COLS, index=pd.bdate_range("2020-01-01", periods=n))
    signal = data[:, 0] * data[:, 1] + 0.5 * rng.normal(size=n)
    label = (signal > 0).astype(float)
    label[n_labelled:] = np.nan
    df["label"] = label
    return df


def _fixed_f1(scores):
    real = ml_models._cross_validate

    def _wrapped(pipe, X, y, splits):
        return dataclasses.replace(real(pipe, X, y, splits), f1_scores=np.array(scores))

    return _wrapped


@pytest.fixture(autouse=True)
def _few_trees(monkeypatch):
    monkeypatch.setattr(ml_models, "LGBM_N_ESTIMATORS", 30)


def _cv_block(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    labelled = df.dropna(subset=["label"])
    cv_slice, holdout_slice = _split_cv_holdout(len(labelled))
    X = labelled[[c for c in FEATURE_COLS if c in labelled.columns]]
    return X.iloc[cv_slice], labelled["label"].values.astype(int)[cv_slice], labelled.iloc[holdout_slice]


def _independent_oof(estimator, X_cv: pd.DataFrame, y_cv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tscv = TimeSeriesSplit(n_splits=N_CV_SPLITS, gap=PURGE_GAP_BARS, test_size=CV_TEST_SIZE_BARS)
    index, probs = [], []
    for train_idx, test_idx in tscv.split(X_cv):
        pipe = _make_pipeline(estimator())
        pipe.fit(X_cv.iloc[train_idx], y_cv[train_idx])
        index.append(test_idx)
        probs.append(pipe.predict_proba(X_cv.iloc[test_idx])[:, 1])
    return np.concatenate(index), np.concatenate(probs)


@pytest.mark.parametrize("n_rows", [MIN_TRAINING_BARS, 483, 1000])
def test_split_leaves_purge_gap_and_holdout_is_the_last_fifteen_percent(n_rows):
    cv_slice, holdout_slice = _split_cv_holdout(n_rows)
    n_holdout = int(n_rows * HOLDOUT_FRACTION)
    assert HOLDOUT_FRACTION == 0.15
    assert cv_slice.start == 0
    assert holdout_slice.stop == n_rows
    assert holdout_slice.stop - holdout_slice.start == n_holdout
    assert holdout_slice.start - cv_slice.stop == PURGE_GAP_BARS


def test_no_holdout_or_gap_row_is_used_for_fitting(monkeypatch):
    df = _frame()
    labelled = df.dropna(subset=["label"])
    cv_slice, holdout_slice = _split_cv_holdout(len(labelled))
    cv_index = set(labelled.index[cv_slice])
    forbidden = set(labelled.index[cv_slice.stop :])
    assert len(forbidden) == PURGE_GAP_BARS + (holdout_slice.stop - holdout_slice.start)

    seen: list[pd.Index] = []
    original_fit = Pipeline.fit

    def _spy(self, X, y=None, **kwargs):
        seen.append(X.index)
        return original_fit(self, X, y, **kwargs)

    monkeypatch.setattr(Pipeline, "fit", _spy)
    fit_ensemble(df)

    assert len(seen) == 2 * N_CV_SPLITS + 2
    for index in seen:
        assert set(index) <= cv_index
        assert not set(index) & forbidden
    assert any(set(index) == cv_index for index in seen)


def test_calibrator_is_fitted_on_out_of_fold_probabilities(monkeypatch):
    df = _frame()
    X_cv, y_cv, _ = _cv_block(df)
    captured: dict[str, np.ndarray] = {}
    original = ml_models._fit_platt_calibrator

    def _spy(probs, y):
        captured["probs"] = np.asarray(probs)
        captured["y"] = np.asarray(y)
        return original(probs, y)

    monkeypatch.setattr(ml_models, "_fit_platt_calibrator", _spy)
    ens = fit_ensemble(df)

    assert ens is not None and ens.calibrator is not None
    assert len(captured["probs"]) == N_CV_SPLITS * CV_TEST_SIZE_BARS
    assert len(captured["y"]) == len(captured["probs"])
    oof_index, oof_probs = _independent_oof(_make_lgbm, X_cv, y_cv)
    np.testing.assert_allclose(captured["probs"], oof_probs, atol=1e-9)
    np.testing.assert_array_equal(captured["y"], y_cv[oof_index])


def test_oof_brier_equals_pooled_out_of_fold_score_and_differs_from_in_sample():
    df = _frame()
    X_cv, y_cv, _ = _cv_block(df)
    ens = fit_ensemble(df)
    assert ens is not None and ens.oof_brier is not None

    factory = _make_lgbm if ens.model_used == "lightgbm" else _make_logistic
    oof_index, oof_probs = _independent_oof(factory, X_cv, y_cv)
    assert ens.oof_brier == pytest.approx(float(brier_score_loss(y_cv[oof_index], oof_probs)), abs=1e-9)

    tscv = TimeSeriesSplit(n_splits=N_CV_SPLITS, gap=PURGE_GAP_BARS, test_size=CV_TEST_SIZE_BARS)
    last_test = list(tscv.split(X_cv))[-1][1]
    best = ens.lgbm if ens.model_used == "lightgbm" else ens.logistic
    in_sample = float(brier_score_loss(y_cv[last_test], best.predict_proba(X_cv.iloc[last_test])[:, 1]))
    assert not np.isclose(ens.oof_brier, in_sample, atol=1e-4)


def test_train_and_predict_reports_out_of_fold_brier_and_holdout_check(caplog, monkeypatch):
    df = _frame()
    X_cv, y_cv, _ = _cv_block(df)
    monkeypatch.setattr(ml_models, "_cross_validate", _fixed_f1([0.6, 0.6, 0.6, 0.6, 0.6]))
    monkeypatch.setattr("aer.ml.predictor.blend_gate", lambda *a, **k: BlendGate((0.6,) * 5))
    with caplog.at_level(logging.INFO, logger="aer.ml.models"):
        result = train_and_predict(df, "TEST")

    assert not result.prediction_skipped
    assert result.model_used == "logistic"
    oof_index, oof_probs = _independent_oof(_make_logistic, X_cv, y_cv)
    assert result.brier_score_raw == pytest.approx(float(brier_score_loss(y_cv[oof_index], oof_probs)), abs=1e-9)
    assert result.trained_on_bars == len(X_cv)
    assert any("Brier diagnostic, gates nothing |" in record.message for record in caplog.records)


class _StubPipe:
    def __init__(self, probs: np.ndarray) -> None:
        self._probs = probs

    def predict_proba(self, X):
        return np.column_stack([1.0 - self._probs, self._probs])


class _StubCalibrator:
    def predict(self, probs):
        return np.clip(np.asarray(probs) * 0.5 + 0.1, 0.0, 1.0)


def _stub_ensemble(calibrator, f1_lgbm: float = 0.6, f1_logistic: float = 0.55) -> FittedEnsemble:
    return FittedEnsemble(
        features=("a", "b"),
        lgbm=_StubPipe(np.array([0.9, 0.2, 0.5])),
        logistic=_StubPipe(np.array([0.3, 0.6, 0.8])),
        calibrator=calibrator,
        cv_f1_lgbm=f1_lgbm,
        cv_f1_logistic=f1_logistic,
        cv_f1_std_lgbm=0.01,
        cv_f1_std_logistic=0.02,
        model_used="lightgbm",
        gate_passed=True,
        oof_brier=0.25,
        holdout_brier=None,
        trained_on_bars=100,
        up_rate=0.5,
    )


def test_predict_proba_up_is_the_f1_weighted_combination_with_calibrated_lightgbm():
    ens = _stub_ensemble(_StubCalibrator())
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [0.0, 0.0, 0.0], "c": [9.0, 9.0, 9.0]})
    weight = 0.6 / (0.6 + 0.55)
    expected = weight * (np.array([0.9, 0.2, 0.5]) * 0.5 + 0.1) + (1 - weight) * np.array([0.3, 0.6, 0.8])
    assert ens.weight_lgbm == pytest.approx(weight)
    np.testing.assert_allclose(ens.predict_proba_up(X), expected)


def test_predict_proba_up_uses_raw_lightgbm_without_calibrator_and_half_weight_on_zero_f1():
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [0.0, 0.0, 0.0]})
    no_calibrator = _stub_ensemble(None)
    weight = 0.6 / (0.6 + 0.55)
    expected = weight * np.array([0.9, 0.2, 0.5]) + (1 - weight) * np.array([0.3, 0.6, 0.8])
    np.testing.assert_allclose(no_calibrator.predict_proba_up(X), expected)

    zero = _stub_ensemble(None, f1_lgbm=0.0, f1_logistic=0.0)
    assert zero.weight_lgbm == 0.5
    equal_mix = 0.5 * np.array([0.9, 0.2, 0.5]) + 0.5 * np.array([0.3, 0.6, 0.8])
    np.testing.assert_allclose(zero.predict_proba_up(X), equal_mix)


def test_predict_proba_up_of_a_real_fit_matches_hand_computation():
    df = _frame()
    ens = fit_ensemble(df)
    assert ens is not None
    X = df[list(ens.features)].iloc[-30:]
    raw = ens.lgbm.predict_proba(X)[:, 1]
    lgbm_prob = ens.calibrator.predict(raw) if ens.calibrator is not None else raw
    logistic_prob = ens.logistic.predict_proba(X)[:, 1]
    weight = ens.cv_f1_lgbm / (ens.cv_f1_lgbm + ens.cv_f1_logistic)
    np.testing.assert_allclose(ens.predict_proba_up(X), weight * lgbm_prob + (1 - weight) * logistic_prob)
    assert ens.calibrator is not None and ens.holdout_brier is not None
    assert set(ens.holdout_brier) == {"lgbm", "lgbm_calibrated", "logistic", "ensemble"}
    assert ens.trained_on_bars == len(_cv_block(df)[0])


def test_fit_ensemble_returns_none_below_minimum_training_bars():
    df = _frame(n_labelled=MIN_TRAINING_BARS - 1)
    assert fit_ensemble(df) is None


def test_fit_ensemble_still_fits_both_models_when_the_gate_fails(monkeypatch):
    df = _frame()
    monkeypatch.setattr(ml_models, "_cross_validate", _fixed_f1([0.3, 0.7, 0.2, 0.8, 0.1]))
    ens = fit_ensemble(df)
    assert ens is not None
    assert ens.gate_passed is False
    X = df[list(ens.features)].iloc[-5:]
    assert ens.lgbm.predict_proba(X).shape == (5, 2)
    assert ens.logistic.predict_proba(X).shape == (5, 2)
    monkeypatch.setattr("aer.ml.predictor.blend_gate", lambda *a, **k: BlendGate((0.3, 0.7, 0.2, 0.8, 0.1)))
    result = train_and_predict(df, "TEST")
    assert result.prediction_skipped is True
    assert result.model_used == "none"


def test_fold_f1_scores_a_single_class_fold_as_half_not_one():
    score, single_class = _fold_f1(np.array([1, 1, 1]), np.array([1, 1, 1]))
    assert score == 0.5
    assert single_class is True


def test_fold_f1_matches_plain_macro_f1_on_two_class_folds():
    y_true = np.array([0, 1, 0, 1, 1, 0])
    y_pred = np.array([0, 1, 1, 1, 0, 0])
    score, single_class = _fold_f1(y_true, y_pred)
    assert score == pytest.approx(f1_score(y_true, y_pred, average="macro"))
    assert single_class is False


def test_fold_f1_is_not_single_class_when_predictions_add_the_second_class():
    score, single_class = _fold_f1(np.array([1, 1, 1]), np.array([1, 0, 1]))
    assert single_class is False
    assert score == pytest.approx(f1_score([1, 1, 1], [1, 0, 1], labels=[0, 1], average="macro", zero_division=0))


def test_cross_validate_scores_single_class_folds_at_half_and_counts_them():
    X = pd.DataFrame({"f": np.arange(12, dtype=float)})
    y = np.array([0, 1, 0, 1, 0, 1, 1, 1, 1, 0, 1, 0])
    train = np.arange(6)
    splits = [(train, np.array([6, 7, 8])), (train, np.array([9, 10, 11]))]
    pipe = _make_pipeline(DummyClassifier(strategy="constant", constant=1))
    result = _cross_validate(pipe, X, y, splits)
    two_class_expected = f1_score([0, 1, 0], [1, 1, 1], average="macro")
    assert result.f1_scores[0] == 0.5
    assert result.f1_scores[1] == pytest.approx(two_class_expected)
    assert result.single_class_folds == 1


def test_cross_validate_reports_zero_single_class_folds_when_every_fold_has_two_classes():
    X = pd.DataFrame({"f": np.arange(12, dtype=float)})
    y = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
    train = np.arange(6)
    splits = [(train, np.array([6, 7, 8])), (train, np.array([9, 10, 11]))]
    pipe = _make_pipeline(DummyClassifier(strategy="constant", constant=1))
    result = _cross_validate(pipe, X, y, splits)
    assert result.single_class_folds == 0


def test_gate_skips_on_a_high_fold_standard_deviation_alone(monkeypatch):
    monkeypatch.setattr(ml_models, "_cross_validate", _fixed_f1([0.80, 0.40, 0.80, 0.40, 0.80]))
    ens = fit_ensemble(_frame())
    assert ens is not None
    assert ens.cv_f1_logistic == pytest.approx(0.64)
    assert ens.cv_f1_std_logistic == pytest.approx(0.1960, abs=1e-3)
    assert ens.cv_f1_logistic >= CV_F1_MEAN_MINIMUM
    assert ens.gate_passed is False


def test_gate_skips_on_a_low_fold_mean_alone(monkeypatch):
    monkeypatch.setattr(ml_models, "_cross_validate", _fixed_f1([0.50] * 5))
    ens = fit_ensemble(_frame())
    assert ens is not None
    assert ens.cv_f1_std_logistic == pytest.approx(0.0)
    assert ens.cv_f1_logistic < CV_F1_MEAN_MINIMUM
    assert ens.gate_passed is False


def test_gate_passes_when_mean_and_standard_deviation_are_inside_the_limits(monkeypatch):
    monkeypatch.setattr(ml_models, "_cross_validate", _fixed_f1([0.55, 0.56, 0.54, 0.57, 0.55]))
    ens = fit_ensemble(_frame())
    assert ens is not None and ens.gate_passed is True


def test_changing_gap_and_holdout_rows_changes_nothing_that_is_fitted(monkeypatch):
    df = _frame()
    labelled = df.dropna(subset=["label"])
    cv_slice, _ = _split_cv_holdout(len(labelled))
    outside = labelled.index[cv_slice.stop :]
    perturbed = df.copy()
    rng = np.random.default_rng(99)
    perturbed.loc[outside, list(FEATURE_COLS)] = 50.0 + 25.0 * rng.normal(size=(len(outside), len(FEATURE_COLS)))
    assert not np.allclose(perturbed.loc[outside, list(FEATURE_COLS)], df.loc[outside, list(FEATURE_COLS)])

    real = ml_models._cross_validate

    def _fit(frame: pd.DataFrame):
        cvs = []

        def _spy(pipe, X, y, splits):
            cvs.append(real(pipe, X, y, splits))
            return cvs[-1]

        monkeypatch.setattr(ml_models, "_cross_validate", _spy)
        return fit_ensemble(frame), cvs

    base, base_cvs = _fit(df)
    other, other_cvs = _fit(perturbed)
    assert base is not None and other is not None
    assert len(base_cvs) == len(other_cvs) == 2
    for a, b in zip(base_cvs, other_cvs, strict=True):
        np.testing.assert_array_equal(a.f1_scores, b.f1_scores)
        np.testing.assert_allclose(a.oof_probs, b.oof_probs, atol=1e-12)
    assert base.oof_brier == other.oof_brier
    X_cv = labelled[list(base.features)].iloc[cv_slice]
    np.testing.assert_allclose(base.lgbm.predict_proba(X_cv), other.lgbm.predict_proba(X_cv), atol=1e-12)
    np.testing.assert_allclose(base.logistic.predict_proba(X_cv), other.logistic.predict_proba(X_cv), atol=1e-12)
    np.testing.assert_allclose(base.predict_proba_up(X_cv), other.predict_proba_up(X_cv), atol=1e-12)


def test_cross_validate_scores_an_all_zero_and_an_all_one_fold_at_half_each():
    y = np.array([0, 1, 0, 1, 0, 1, 0, 0, 0, 1, 1, 1])
    X = pd.DataFrame({"f": y.astype(float)})
    train = np.arange(6)
    splits = [(train, np.array([6, 7, 8])), (train, np.array([9, 10, 11]))]
    result = _cross_validate(_make_pipeline(DecisionTreeClassifier(random_state=0)), X, y, splits)
    np.testing.assert_array_equal(result.f1_scores, [0.5, 0.5])
    assert result.single_class_folds == 2


def test_a_writer_that_loses_the_lock_leaves_the_other_writers_temporary_file(tmp_path):
    model_path = tmp_path / "SYN_2026-01-01.joblib"
    holder_tmp = model_path.with_suffix(".tmp")
    with open(model_path.with_suffix(".lock"), "w") as holder_lock:
        assert ml_models._try_lock_file(holder_lock)
        try:
            joblib.dump({"writer": "holder"}, holder_tmp)
            assert ml_models._atomic_save_model("SYN", model_path, {"writer": "loser"}) is False
            assert holder_tmp.exists()
            os.replace(holder_tmp, model_path)
        finally:
            ml_models._unlock_file(holder_lock)
    assert joblib.load(model_path) == {"writer": "holder"}


def test_every_save_writes_through_its_own_temporary_file(tmp_path, monkeypatch):
    model_path = tmp_path / "SYN_2026-01-01.joblib"
    written: list[Path] = []
    real = joblib.dump

    def _spy(payload, path):
        written.append(Path(path))
        return real(payload, path)

    monkeypatch.setattr(ml_models.joblib, "dump", _spy)
    assert ml_models._atomic_save_model("SYN", model_path, 1)
    assert ml_models._atomic_save_model("SYN", model_path, 2)
    assert written[0] != written[1]
    assert all(p.parent == tmp_path and p.suffix == ".tmp" for p in written)
    assert not list(tmp_path.glob("*.tmp"))


def test_cleanup_removes_a_day_old_temp_file_and_keeps_a_live_one(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(ml_models, "MODEL_DIR", tmp_path)
    stale, live, other = (tmp_path / name for name in ("SYN_a.1.x.tmp", "SYN_a.2.y.tmp", "OTHER_a.1.x.tmp"))
    for path in (stale, live, other):
        path.write_bytes(b"partial")
    for path in (stale, other):
        os.utime(path, (0, 0))
    ml_models._cleanup_old_models("SYN")
    assert (stale.exists(), live.exists(), other.exists()) == (False, True, True)


def test_holdout_brier_scores_the_calibrated_lightgbm_member_under_its_own_key():
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [0.0, 0.0, 0.0]})
    y = np.array([1, 0, 1])
    scores = _holdout_brier(_stub_ensemble(_StubCalibrator()), X, y)
    assert scores is not None
    calibrated = np.array([0.9, 0.2, 0.5]) * 0.5 + 0.1
    assert scores["lgbm_calibrated"] == pytest.approx(float(np.mean((calibrated - y) ** 2)))
    assert scores["lgbm"] == pytest.approx(float(np.mean((np.array([0.9, 0.2, 0.5]) - y) ** 2)))


def test_holdout_brier_has_no_calibrated_key_without_a_calibrator():
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [0.0, 0.0, 0.0]})
    scores = _holdout_brier(_stub_ensemble(None), X, np.array([1, 0, 1]))
    assert scores is not None
    assert set(scores) == {"lgbm", "logistic", "ensemble"}


def test_logged_brier_diagnostic_compares_the_ensemble_with_the_calibrated_member(caplog, monkeypatch):
    df = _frame()
    ens = fit_ensemble(df)
    assert ens is not None
    scores = {"lgbm": 0.3, "lgbm_calibrated": 0.1, "logistic": 0.3, "ensemble": 0.2}
    monkeypatch.setattr(ml_models, "fit_ensemble", lambda *a, **k: dataclasses.replace(ens, holdout_brier=scores))
    monkeypatch.setattr("aer.ml.predictor.blend_gate", lambda *a, **k: BlendGate((0.6,) * 5))
    with caplog.at_level(logging.INFO, logger="aer.ml.models"):
        train_and_predict(df, "TEST")
    (line,) = [r.getMessage() for r in caplog.records if "Brier diagnostic, gates nothing |" in r.getMessage()]
    assert "brier_lgbm_calibrated=0.1000" in line
    assert line.endswith("ensemble_lowest=False")


def test_gate_fold_standard_deviation_is_the_population_one(monkeypatch):
    folds = (0.4, 0.7, 0.4, 0.7, 0.6)  # mean 0.56, squared deviations sum to 0.092
    gate = BlendGate(folds)
    assert gate.f1_std == pytest.approx(math.sqrt(0.092 / 5))
    assert gate.f1_std < CV_F1_STD_HARD_LIMIT < math.sqrt(0.092 / 4)
    assert gate.passed

    monkeypatch.setattr(ml_models, "_cross_validate", _fixed_f1(list(folds)))
    ens = fit_ensemble(_frame())
    assert ens is not None
    assert ens.cv_f1_std_logistic == pytest.approx(math.sqrt(0.092 / 5))
    assert ens.gate_passed is True
