"""The arms of the design, section 3. Every arm is fitted on rows whose label had resolved at the origin."""

from collections.abc import Callable, Mapping
from typing import NamedTuple

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from aer.bench import arms as first_bench
from aer.bench import protocol
from aer.bench.fits import FitCache
from aer.ml import models
from aer.ml.constants import CV_F1_MEAN_MINIMUM, CV_F1_STD_HARD_LIMIT, CV_TEST_SIZE_BARS, N_CV_SPLITS, PURGE_GAP_BARS
from aer.ml.panel import FittedPanel, PanelConfig, fit_panel, log_loss

PANEL_ARMS: dict[str, PanelConfig] = {
    "panel-v1": PanelConfig(),
    "panel-raw": PanelConfig(features="raw"),
    "panel-common": PanelConfig(own_strength=False),
    "panel-extended": PanelConfig(features="extended"),
    "panel-reweighted": PanelConfig(balanced=True),
}
ARMS = ("up-rate", "blend-v1", "pooled-lgbm", *PANEL_ARMS)


class Prediction(NamedTuple):
    """One arm at one origin. Everything per ticker except the losses."""

    prob: dict[str, np.ndarray]
    train_loss: float  # on the rows the final model was fitted on
    valid_loss: float = float("nan")
    loss_gate: dict[str, bool] | None = None
    f1_gate: dict[str, bool] | None = None


Frames = Mapping[str, pd.DataFrame]


def labelled(frame: pd.DataFrame, last: int) -> pd.DataFrame:
    return frame.loc[:last].dropna(subset=["label"])


def up_rate(train: Frames, score: Frames, last: int) -> Prediction:
    y = np.concatenate([labelled(f, last)["label"].to_numpy() for f in train.values()])
    rate = float(y.mean())
    return Prediction({t: np.full(len(f), rate) for t, f in score.items()}, log_loss(np.full(len(y), rate), y))


def blend_v1(train: Frames, score: Frames, last: int) -> Prediction:
    """The released predictor, one fit per ticker, as the live path makes it."""
    prob, fitted, truth = {}, [], []
    for ticker, frame in train.items():
        rows = labelled(frame, last)
        ensemble = models.fit_ensemble(rows, deterministic=True)
        if ensemble is None:
            raise ValueError(f"{ticker}: too few labelled rows up to {last}")
        prob[ticker] = ensemble.predict_proba_up(score[ticker])
        used = rows.iloc[: ensemble.trained_on_bars]
        fitted.append(ensemble.predict_proba_up(used))
        truth.append(used["label"].to_numpy())
    return Prediction(prob, log_loss(np.concatenate(fitted), np.concatenate(truth)))


def pooled_lgbm(train: Frames, score: Frames, last: int) -> Prediction:
    """Arm B5 of the first bench, whose code returns no training loss."""
    frames = {t: labelled(f, last) for t, f in train.items()}
    dates = np.unique(np.concatenate([f.index for f in frames.values()]))
    both = {t: pd.concat([frames[t], score[t].loc[score[t].index > last]]) for t in frames}
    context = first_bench.Context(("panel", 0), both, protocol.BENCH, FitCache(enabled=False))

    def pipeline():
        return models._make_pipeline(models._make_lgbm(deterministic=True))

    scores, truth = [], []
    splitter = TimeSeriesSplit(n_splits=N_CV_SPLITS, gap=PURGE_GAP_BARS, test_size=CV_TEST_SIZE_BARS)
    for fit_on, score_on in splitter.split(dates):
        X, y = first_bench._stack(context, dates[fit_on], dates[fit_on])
        X_test, y_test = first_bench._stack(context, dates[fit_on], dates[score_on])
        scores.append(pipeline().fit(X, y.astype(int)).predict_proba(X_test)[:, 1])
        truth.append(y_test.astype(int))
    calibrator = models._fit_platt_calibrator(np.concatenate(scores), np.concatenate(truth))
    X, y = first_bench._stack(context, dates, dates)
    model = pipeline().fit(X, y.astype(int))

    def predict(rows: pd.DataFrame) -> np.ndarray:
        raw = model.predict_proba(rows)[:, 1]
        return raw if calibrator is None else np.asarray(calibrator.predict(raw), dtype=float)

    ahead = np.unique(np.concatenate([f.index for f in score.values()]))
    stacked, _ = first_bench._stack(context, dates, ahead)
    cuts = np.cumsum([len(f) for f in score.values()])[:-1]
    return Prediction(dict(zip(score, np.split(predict(stacked), cuts), strict=True)), log_loss(predict(X), y))


def gates(fit: FittedPanel) -> tuple[dict[str, bool], dict[str, bool]]:
    """Per ticker, on out-of-fold rows: does the fit beat the up-rate, and does it pass the released F1 gate?"""
    by_loss, by_f1 = {}, {}
    for ticker, rows in fit.out_of_fold.groupby("ticker", sort=False):
        label = rows["label"].to_numpy()
        by_loss[str(ticker)] = log_loss(rows["prob"].to_numpy(), label) < log_loss(rows["base"].to_numpy(), label)
        f1 = [
            models._fold_f1(part["label"].to_numpy(), (part["prob"].to_numpy() >= 0.5).astype(int))[0]
            for _, part in rows.groupby("fold")
        ]
        by_f1[str(ticker)] = bool(np.mean(f1) >= CV_F1_MEAN_MINIMUM and np.std(f1) <= CV_F1_STD_HARD_LIMIT)
    return by_loss, by_f1


def panel(config: PanelConfig) -> Callable[[Frames, Frames, int], Prediction]:
    def predict(train: Frames, score: Frames, last: int) -> Prediction:
        fit = fit_panel(train, last, config)
        prob = {t: fit.predict_proba_up(t, f) for t, f in score.items()}
        return Prediction(prob, fit.train_loss, fit.valid_loss, *gates(fit))

    return predict


PREDICTORS: dict[str, Callable[[Frames, Frames, int], Prediction]] = {
    "up-rate": up_rate,
    "blend-v1": blend_v1,
    "pooled-lgbm": pooled_lgbm,
    **{name: panel(config) for name, config in PANEL_ARMS.items()},
}


def rows_of(arm: str, origin: int, score: Frames, made: Prediction) -> dict[str, np.ndarray]:
    """Long columns, one row per ticker and scored session."""
    parts: dict[str, list[np.ndarray]] = {}
    for ticker, frame in score.items():
        n = len(frame)
        for name, values in (
            ("arm", np.full(n, arm)),
            ("ticker", np.full(n, ticker)),
            ("session", frame.index.to_numpy().astype(np.int32)),
            ("origin", np.full(n, origin, dtype=np.int32)),
            ("prob", np.asarray(made.prob[ticker], dtype=np.float64)),
            ("label", frame["label"].to_numpy().astype(np.int8)),
            ("loss_gate", np.full(n, -1 if made.loss_gate is None else made.loss_gate[ticker], dtype=np.int8)),
            ("f1_gate", np.full(n, -1 if made.f1_gate is None else made.f1_gate[ticker], dtype=np.int8)),
            ("train_loss", np.full(n, made.train_loss)),
            ("valid_loss", np.full(n, made.valid_loss)),
        ):
            parts.setdefault(name, []).append(values)
    return {name: np.concatenate(values) for name, values in parts.items()}


def join(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    return {name: np.concatenate([p[name] for p in parts]) for name in parts[0]}
