"""The member diagnostics follow fit_ensemble's selection rule; the scored number is the blend either way."""

import dataclasses

import numpy as np
import pytest

import aer.ml.models as ml_models
from aer.demo.generate import synthetic_series
from aer.ml.features import build_feature_matrix
from aer.ml.models import fit_ensemble, train_and_predict
from aer.ml.predictor import BlendGate


@pytest.fixture(autouse=True)
def _gate_passes(monkeypatch) -> None:
    monkeypatch.setattr("aer.ml.predictor.blend_gate", lambda *a, **k: BlendGate((0.6,) * 5))


def _matrix(seed: int):
    return build_feature_matrix("SYN", prices=synthetic_series("SYN", 1500, seed, 0.3).prices)


def _fix_member_f1(monkeypatch, lightgbm: float, logistic: float) -> None:
    real = ml_models._cross_validate

    def _wrapped(pipe, X, y, splits):
        score = logistic if type(pipe.named_steps["clf"]).__name__ == "LogisticRegression" else lightgbm
        return dataclasses.replace(real(pipe, X, y, splits), f1_scores=np.full(5, score))

    monkeypatch.setattr(ml_models, "_cross_validate", _wrapped)


@pytest.mark.parametrize(
    "lightgbm,logistic,member", [(0.51, 0.56, "logistic"), (0.58, 0.55, "lightgbm"), (0.55, 0.55, "logistic")]
)
def test_the_higher_member_f1_wins_and_a_tie_goes_to_logistic(monkeypatch, lightgbm, logistic, member) -> None:
    _fix_member_f1(monkeypatch, lightgbm, logistic)
    assert train_and_predict(_matrix(0), "SYN").model_used == member


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_prediction_is_the_blend_of_the_fit_it_reports(seed: int) -> None:
    matrix = _matrix(seed)
    ens = fit_ensemble(matrix)
    assert ens is not None
    ml = train_and_predict(matrix, "SYN")
    assert ml.model_used == ens.model_used
    assert ml.prob_up == pytest.approx(float(ens.predict_proba_up(matrix.iloc[[-1]])[0]), abs=1e-12)
    assert ml.direction == ("UP" if ml.prob_up >= 0.5 else "DOWN")
