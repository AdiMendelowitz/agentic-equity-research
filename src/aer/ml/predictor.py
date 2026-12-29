"""The scored predictor: the two-model blend, its gate and the file that replays it.

prob_up is FittedEnsemble.predict_proba_up and direction follows it at DECISION_THRESHOLD. The gate is computed
on the blend by forward cross-fitting: the calibrator and weight used on fold k come from folds before k only.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from aer.ml import models
from aer.ml.constants import (
    CV_F1_MEAN_MINIMUM,
    CV_F1_STD_HARD_LIMIT,
    CV_TEST_SIZE_BARS,
    DECISION_THRESHOLD,
    FEATURE_COLS,
    N_CV_SPLITS,
    PREDICTOR_VERSION,
    PURGE_GAP_BARS,
)
from aer.ml.targets import ML_LABEL, Target

Folds = list[tuple[np.ndarray, np.ndarray]]
# Per fold: the LightGBM and logistic up probabilities on that fold's test rows.
Scores = list[tuple[np.ndarray, np.ndarray]]


@dataclass(frozen=True)
class BlendGate:
    fold_f1: tuple[float, ...]

    @property
    def f1_mean(self) -> float:
        return float(np.mean(self.fold_f1))

    @property
    def f1_std(self) -> float:
        return float(np.std(self.fold_f1))

    @property
    def passed(self) -> bool:
        return not (self.f1_mean < CV_F1_MEAN_MINIMUM or self.f1_std > CV_F1_STD_HARD_LIMIT)


def cv_block(feature_df: pd.DataFrame, holdout_fraction: float = models.HOLDOUT_FRACTION) -> tuple:
    """The labelled cross-validation block that fit_ensemble trains on."""
    features = [c for c in FEATURE_COLS if c in feature_df.columns]
    train_df = feature_df.dropna(subset=["label"])
    cv_slice, _ = models._split_cv_holdout(len(train_df), holdout_fraction=holdout_fraction)
    return train_df[features].iloc[cv_slice], train_df["label"].to_numpy(dtype=int)[cv_slice]


def cv_folds(X_cv: pd.DataFrame) -> Folds:
    splitter = TimeSeriesSplit(n_splits=N_CV_SPLITS, gap=PURGE_GAP_BARS, test_size=CV_TEST_SIZE_BARS)
    return list(splitter.split(X_cv))


def out_of_fold_scores(X_cv: pd.DataFrame, y_cv: np.ndarray, folds: Folds, *, deterministic: bool = False) -> Scores:
    # shortcut: refits what fit_ensemble already cross-validated, because FittedEnsemble does not keep the
    # per-member out-of-fold rows and is frozen by control v3. Share them when a new control version is cut.
    lgbm = models._make_pipeline(models._make_lgbm(deterministic=deterministic))
    logistic = models._make_pipeline(models._make_logistic())
    member = [models._cross_validate(pipe, X_cv, y_cv, folds).oof_probs for pipe in (lgbm, logistic)]
    cuts = np.cumsum([len(test) for _, test in folds])[:-1]
    return list(zip(np.split(member[0], cuts), np.split(member[1], cuts), strict=True))


def _fold_score(y_true: np.ndarray, probs: np.ndarray) -> float:
    # strictly above 0.5 is what a fitted classifier's predict() does with a tie
    return models._fold_f1(y_true, (probs > DECISION_THRESHOLD).astype(int))[0]


def _fit_past(rows: np.ndarray, lgbm_probs: np.ndarray, y: np.ndarray, f1_lgbm: list, f1_logistic: list) -> tuple:
    """Calibrator and LightGBM weight from earlier folds only; rows are the row positions they are fitted on."""
    calibrator = models._fit_platt_calibrator(lgbm_probs, y)
    total = np.mean(f1_lgbm) + np.mean(f1_logistic)
    return calibrator, float(np.mean(f1_lgbm) / total) if total > 0 else 0.5


def blend_gate(
    X_cv: pd.DataFrame,
    y_cv: np.ndarray,
    *,
    folds: Folds | None = None,
    oof: Scores | None = None,
    deterministic: bool = False,
) -> BlendGate:
    folds = cv_folds(X_cv) if folds is None else folds
    oof = out_of_fold_scores(X_cv, y_cv, folds, deterministic=deterministic) if oof is None else oof
    fold_f1: list[float] = []
    f1_lgbm: list[float] = []
    f1_logistic: list[float] = []
    for k, ((_, test), (lgbm, logistic)) in enumerate(zip(folds, oof, strict=True)):
        calibrator, weight = None, 0.5
        if k:
            rows = np.concatenate([past for _, past in folds[:k]])
            past_probs = np.concatenate([probs for probs, _ in oof[:k]])
            calibrator, weight = _fit_past(rows, past_probs, y_cv[rows], f1_lgbm, f1_logistic)
        calibrated = lgbm if calibrator is None else np.asarray(calibrator.predict(lgbm), dtype=float)
        blend = weight * calibrated + (1.0 - weight) * logistic
        fold_f1.append(models._fold_f1(y_cv[test], (blend >= DECISION_THRESHOLD).astype(int))[0])
        f1_lgbm.append(_fold_score(y_cv[test], lgbm))
        f1_logistic.append(_fold_score(y_cv[test], logistic))
    return BlendGate(tuple(fold_f1))


@dataclass(frozen=True)
class Predictor:
    """Both pipelines, calibrator, weight (from the member F1 scores), features and row count live in `ensemble`."""

    ensemble: models.FittedEnsemble
    gate: BlendGate
    threshold: float = DECISION_THRESHOLD
    version: str = PREDICTOR_VERSION
    target: Target = ML_LABEL

    def predict(self, X: pd.DataFrame) -> tuple[np.ndarray, list[Literal["UP", "DOWN"]]]:
        probs = self.ensemble.predict_proba_up(X)
        return probs, ["UP" if p >= self.threshold else "DOWN" for p in probs]

    def save(self, path: Path) -> bool:
        return models._atomic_save_model(path.stem.split("_")[0], path, self)

    @staticmethod
    def load(path: Path) -> "Predictor":
        """Test-only: call it only on an artefact this same process wrote. Production code never loads a model from a file."""
        loaded = joblib.load(path)
        if not isinstance(loaded, Predictor) or loaded.version != PREDICTOR_VERSION:
            found = getattr(loaded, "version", type(loaded).__name__)
            raise ValueError(f"{path} holds {found}, expected a {PREDICTOR_VERSION} predictor")
        # read the instance: an artefact with no stored target would otherwise show the class default
        target = vars(loaded).get("target")
        if target != ML_LABEL:
            found = "no target" if target is None else f"target {target}"
            raise ValueError(f"{path} holds {found}, expected {ML_LABEL.name}")
        return loaded
