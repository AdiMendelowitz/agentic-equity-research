"""The fitted arms of design section 4.

Every fit calls aer.ml unchanged, with LightGBM at one thread and deterministic. An arm is one ArmSpec; run_arm
returns its up probability for every session it predicts.
"""

from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from aer.bench import protocol
from aer.bench.fits import POOLED, FitCache, FitKey
from aer.bench.universe import CELLS
from aer.ml import models, predictor
from aer.ml.constants import CV_TEST_SIZE_BARS, FEATURE_COLS, N_CV_SPLITS, PURGE_GAP_BARS

ABLATION_CELL = "s03-hom"  # the only cell with the cadence arms and the ablations

FAMILIES: dict[str, tuple[str, ...]] = {
    "trend": (
        *("SMA_50", "SMA_200", "EMA_10", "EMA_20", "EMA_30", "EMA_50", "EMA_100", "EMA_200"),
        *("VWMA_20", "ITS_9", "IKS_26", "ADX_14", "DMP_14", "DMN_14"),
    ),
    "oscillators": (
        *("RSI_14", "MACD_12_26_9", "MACDs_12_26_9", "MACDh_12_26_9", "STOCHk_14_3_3", "STOCHd_14_3_3"),
        *("STOCHRSIk_14_14_3_3", "STOCHRSId_14_14_3_3", "WILLR_14", "CCI_20_0.015", "AO_5_34", "MOM_10", "ROC_10"),
    ),
    "volatility": ("BBU_20_2.0_2.0", "BBM_20_2.0_2.0", "BBL_20_2.0_2.0", "ATRr_14"),
    "volume": ("OBV", "vol_ratio"),
    "range": ("rolling_52w_high", "rolling_52w_low", "pct_from_high", "pct_from_low"),
}


class ArmSpec(NamedTuple):
    name: str
    kind: str  # "ensemble", "prevalence", "momentum" or "pooled"
    member: str = "blend"
    cadence: int = protocol.REFERENCE_CADENCE
    geometry: str = "allrows"
    features: str = "all"


B4 = ArmSpec("B4", "ensemble")  # blend-v1-allrows at the reference cadence
_EVERY_CELL = (
    ArmSpec("B0", "prevalence"),
    ArmSpec("B1", "momentum"),
    ArmSpec("B2", "ensemble", "logistic_raw"),
    ArmSpec("B3", "ensemble", "lgbm_cal"),
    B4,
    ArmSpec("B5", "pooled", "lgbm_cal"),
    ArmSpec("B6", "pooled", "logistic_raw"),
    ArmSpec("blend-v1@60", "ensemble", geometry="holdout"),
    ArmSpec("lgbm-raw", "ensemble", "lgbm_raw"),
    ArmSpec("logistic-cal", "ensemble", "logistic_cal"),
    ArmSpec("blend-raw", "ensemble", "blend_raw"),
)
_ABLATION_CELL_ONLY = (
    *(ArmSpec(f"blend-v1@{c}", "ensemble", cadence=c, geometry="holdout") for c in (20, 250)),
    *(ArmSpec(f"blend-v1-allrows@{c}", "ensemble", cadence=c) for c in (20, 250)),
    *(ArmSpec(f"B4-no-{family}", "ensemble", features=f"no-{family}") for family in FAMILIES),
)


def arm_specs(cell: str) -> tuple[ArmSpec, ...]:
    if cell not in CELLS:
        raise KeyError(cell)
    return _EVERY_CELL + (_ABLATION_CELL_ONLY if cell == ABLATION_CELL else ())


def origins_of(spec: ArmSpec, size: protocol.Size) -> tuple[int, ...]:
    """Only B4 is also fitted in the burn-in, whose scores seed the conformal policy."""
    window = protocol.window_origins(spec.cadence, size)
    return size.burn_in + window if spec == B4 else window


def _keys(universe: tuple[str, int], tickers: list[str], spec: ArmSpec, origin: int) -> list[FitKey]:
    if spec.kind == "prevalence":
        return []
    if spec.kind == "momentum":
        return [FitKey(universe, t, origin, "allrows", "ROC_10", "logistic") for t in tickers]
    if spec.kind == "pooled":
        family = "lightgbm" if spec.member == "lgbm_cal" else "logistic"
        return [FitKey(universe, POOLED, origin, "allrows", "all", family)]
    families = ["ensemble"] + (["oof"] if spec == B4 or spec.member == "logistic_cal" else [])
    return [FitKey(universe, t, origin, spec.geometry, spec.features, f) for t in tickers for f in families]


def plan_keys(cell: str, universe_seed: int, size: protocol.Size) -> set[FitKey]:
    """Every fit one universe and cell needs, without fitting."""
    tickers = [f"SYN{i + 1}" for i in range(size.n_tickers)]
    return {
        key
        for spec in arm_specs(cell)
        for origin in origins_of(spec, size)
        for key in _keys((cell, universe_seed), tickers, spec, origin)
    }


@dataclass
class Context:
    universe: tuple[str, int]
    frames: dict[str, pd.DataFrame]  # per ticker: features and label, indexed by session number
    size: protocol.Size
    cache: FitCache = field(default_factory=FitCache)


class ArmRows(NamedTuple):
    ticker: str
    sessions: np.ndarray
    prob: np.ndarray
    fit_age: np.ndarray  # sessions since the last training row of the fit used
    gate: np.ndarray  # 1 passed, 0 failed, -1 for arms other than B4


def training_rows(frame: pd.DataFrame, origin: int) -> pd.DataFrame:
    return frame.loc[: protocol.last_training_session(origin)]


def _prediction_rows(frame: pd.DataFrame, origin: int, end: int) -> pd.DataFrame:
    rows = frame.loc[origin : end - 1]
    if len(rows) != end - origin:
        raise ValueError(f"feature rows are missing between sessions {origin} and {end - 1}")
    return rows


def _fit_ensemble(ctx: Context, ticker: str, origin: int, spec: ArmSpec) -> dict:
    frame = ctx.frames[ticker]
    if spec.features != "all":
        frame = frame.drop(columns=list(FAMILIES[spec.features.removeprefix("no-")]))
    train = training_rows(frame, origin)
    holdout = models.HOLDOUT_FRACTION if spec.geometry == "holdout" else 0.0
    ens = models.fit_ensemble(train, holdout_fraction=holdout, deterministic=True)
    if ens is None:
        raise ValueError(f"{ticker}: too few labelled rows at origin {origin}")
    X = _prediction_rows(frame, origin, ctx.size.window_end)[list(ens.features)]
    lgbm_raw = ens.lgbm.predict_proba(X)[:, 1]
    calibrated = lgbm_raw if ens.calibrator is None else np.asarray(ens.calibrator.predict(lgbm_raw), dtype=float)
    logistic = ens.logistic.predict_proba(X)[:, 1]
    weight = ens.weight_lgbm
    return {
        "blend": ens.predict_proba_up(X),
        "lgbm_raw": lgbm_raw,
        "lgbm_cal": calibrated,
        "logistic_raw": logistic,
        "blend_raw": weight * lgbm_raw + (1.0 - weight) * logistic,
        "last_train": int(train.index[ens.trained_on_bars - 1]),
        "platt_failed": ens.calibrator is None,
    }


def _fit_oof(ctx: Context, ticker: str, origin: int) -> dict:
    """The gate of the all-rows blend and the Platt calibrator of its logistic member, from one set of fold fits."""
    X_cv, y_cv = predictor.cv_block(training_rows(ctx.frames[ticker], origin), holdout_fraction=0.0)
    folds = predictor.cv_folds(X_cv)
    oof = predictor.out_of_fold_scores(X_cv, y_cv, folds, deterministic=True)
    logistic = np.concatenate([probs for _, probs in oof])
    labels = np.concatenate([y_cv[test] for _, test in folds])
    return {
        "gate": predictor.blend_gate(X_cv, y_cv, folds=folds, oof=oof).passed,
        "calibrator": models._fit_platt_calibrator(logistic, labels),
    }


def _fit_momentum(ctx: Context, ticker: str, origin: int) -> np.ndarray:
    frame = ctx.frames[ticker]
    train = training_rows(frame, origin)
    pipe = models._make_pipeline(models._make_logistic())
    pipe.fit(train[["ROC_10"]], train["label"].to_numpy(dtype=int))
    return pipe.predict_proba(_prediction_rows(frame, origin, ctx.size.window_end)[["ROC_10"]])[:, 1]


def _stack(ctx: Context, fit_on: np.ndarray, rows: np.ndarray) -> tuple[pd.DataFrame, np.ndarray]:
    """Rows of every ticker, each feature standardised within ticker on the sessions in fit_on only."""
    features, labels = [], []
    for frame in ctx.frames.values():
        columns = [c for c in FEATURE_COLS if c in frame.columns]
        reference = frame.loc[frame.index.isin(fit_on), columns]
        selected = frame.loc[frame.index.isin(rows)]
        features.append((selected[columns] - reference.mean()) / reference.std(ddof=0).replace(0.0, 1.0))
        labels.append(selected["label"].to_numpy(dtype=float))
    return pd.concat(features, ignore_index=True), np.concatenate(labels)


def _fit_pooled(ctx: Context, origin: int, member: str) -> tuple[dict[str, np.ndarray], bool]:
    """Probabilities per ticker, and whether a Platt calibrator was wanted and returned None."""
    last = protocol.last_training_session(origin)
    dates = np.unique(np.concatenate([f.index[f.index <= last] for f in ctx.frames.values()]))

    def pipeline():
        if member == "lgbm_cal":
            return models._make_pipeline(models._make_lgbm(deterministic=True))
        return models._make_pipeline(models._make_logistic())

    calibrator = None
    if member == "lgbm_cal":
        splitter = TimeSeriesSplit(n_splits=N_CV_SPLITS, gap=PURGE_GAP_BARS, test_size=CV_TEST_SIZE_BARS)
        scores, truth = [], []
        for train, test in splitter.split(dates):
            X, y = _stack(ctx, dates[train], dates[train])
            X_test, y_test = _stack(ctx, dates[train], dates[test])
            scores.append(pipeline().fit(X, y.astype(int)).predict_proba(X_test)[:, 1])
            truth.append(y_test.astype(int))
        calibrator = models._fit_platt_calibrator(np.concatenate(scores), np.concatenate(truth))

    X, y = _stack(ctx, dates, dates)
    model = pipeline().fit(X, y.astype(int))
    end = ctx.size.window_end
    window = np.arange(origin, end)
    stacked, _ = _stack(ctx, dates, window)
    probs = model.predict_proba(stacked)[:, 1]
    if calibrator is not None:
        probs = np.asarray(calibrator.predict(probs), dtype=float)
    if len(probs) != len(window) * len(ctx.frames):
        raise ValueError(f"feature rows are missing between sessions {origin} and {end - 1}")
    per_ticker = dict(zip(ctx.frames, probs.reshape(len(ctx.frames), len(window)), strict=True))
    return per_ticker, member == "lgbm_cal" and calibrator is None


def _predict(ctx: Context, spec: ArmSpec, ticker: str, origin: int) -> tuple[np.ndarray, int, int]:
    """Probabilities for sessions origin to window end, the fit's last training session and the gate flag."""
    cache, last = ctx.cache, protocol.last_training_session(origin)
    keys = _keys(ctx.universe, [ticker], spec, origin)
    if spec.kind == "prevalence":
        rate = np.concatenate([training_rows(f, origin)["label"].to_numpy() for f in ctx.frames.values()]).mean()
        return np.full(ctx.size.window_end - origin, rate), last, -1
    if spec.kind == "momentum":
        return cache.get(keys[0], lambda: _fit_momentum(ctx, ticker, origin)), last, -1
    if spec.kind == "pooled":
        per_ticker, platt_failed = cache.get(keys[0], lambda: _fit_pooled(ctx, origin, spec.member))
        if platt_failed:
            cache.fallbacks.add(keys[0])
        return per_ticker[ticker], last, -1

    fit = cache.get(keys[0], lambda: _fit_ensemble(ctx, ticker, origin, spec))
    oof = cache.get(keys[1], lambda: _fit_oof(ctx, ticker, origin)) if len(keys) > 1 else {}
    if fit["platt_failed"]:
        cache.fallbacks.add(keys[0])
    if oof and oof["calibrator"] is None:
        cache.fallbacks.add(keys[1])
    if spec.member == "logistic_cal":
        raw, calibrator = fit["logistic_raw"], oof["calibrator"]
        probs = raw if calibrator is None else np.asarray(calibrator.predict(raw), dtype=float)
    else:
        probs = fit[spec.member]
    return probs, fit["last_train"], int(oof["gate"]) if spec == B4 else -1


def run_arm(ctx: Context, spec: ArmSpec) -> list[ArmRows]:
    out = []
    for ticker in ctx.frames:
        parts = []
        for origin, stop in protocol.segments(origins_of(spec, ctx.size), ctx.size.window_end):
            probs, last_train, gate = _predict(ctx, spec, ticker, origin)
            sessions = np.arange(origin, stop)
            parts.append((sessions, probs[: stop - origin], sessions - last_train, np.full(stop - origin, gate)))
        out.append(ArmRows(ticker, *(np.concatenate(column) for column in zip(*parts, strict=True))))
    return out
