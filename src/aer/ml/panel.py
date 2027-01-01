"""panel-v1: one shrunken model across tickers, on features that do not depend on the price level.

A fit takes every ticker's labelled rows up to its last training session. It holds a ridge logistic regression and a
small LightGBM, both without class weights. The ridge penalty and the number of trees come from purged splits on
session dates, as in the pooled arm of the first bench. Each ticker then gets its own multiple of the shared ridge
score, estimated on out-of-fold rows and pulled towards the common multiple. The up probability is the plain average of
the two members on the log-odds scale.

The live pipeline does not use this module: aer.ml.models.train_and_predict still reports blend-v1.
"""

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit

from aer.ml.constants import (
    CV_TEST_SIZE_BARS,
    FEATURE_COLS,
    N_CV_SPLITS,
    PREDICTION_HORIZON_DAYS,
    PURGE_GAP_BARS,
    SEED,
)
from aer.ml.features import build_feature_matrix

logger = logging.getLogger(__name__)

PANEL_VERSION = "panel-v1"
RIDGE_GRID = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
TREE_GRID = (0, 5, 10, 25, 50, 100, 150, 200, 300)  # 0 leaves the tree member at the training up-rate
CLIP_SD = 8.0
CLIP_PROB = 1e-6
MAX_LOSS_GAP = 0.05  # validation log loss minus training log loss above this is reported as overfitting
_INTERCEPT_PENALTY = 20.0
_SLOPE_PENALTY = 1e-3
_MIN_SPREAD = 1e-3

_LEVELS = ("SMA_50", "SMA_200", "EMA_10", "EMA_20", "EMA_50", "VWMA_20", "ITS_9", "IKS_26")
_UNCHANGED = (
    *("RSI_14", "STOCHk_14_3_3", "WILLR_14", "ADX_14", "STOCHRSIk_14_14_3_3"),
    *("ROC_10", "vol_ratio", "pct_from_high", "pct_from_low"),
)
SCALE_FREE = (
    *(f"close_over_{name}" for name in _LEVELS),
    *("macdh_over_close", "macd_over_close", "ao_over_close", "band_position", "band_width", "atr_over_close"),
    *("obv_change_20", "di_difference", "cci_20"),
    *_UNCHANGED,
)
EXTRA = (
    *("ret_5", "ret_21", "mom_12_1", "rel_5", "rel_10", "rel_21", "vol_20", "vol_ratio_5_60", "max_21"),
    *("illiq_21", "mkt_5", "mkt_vol_20"),
)
FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "scale_free": SCALE_FREE,
    "raw": tuple(FEATURE_COLS),
    "extended": (*SCALE_FREE, *EXTRA),
}


def _cci(prices: pd.DataFrame, length: int = 20) -> pd.Series:
    """Commodity channel index.

    The released column CCI_20_0.015 is something else: pandas-ta 0.4.71b0 divides only the moving average by the mean
    deviation, not the difference, so that column moves with the price level.
    """
    typical = (prices["High"] + prices["Low"] + prices["Close"]) / 3
    window = typical.rolling(length)
    deviation = window.apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    return (typical - window.mean()) / (0.015 * deviation)


def scale_free_features(raw: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """The 26 columns that keep their meaning when every price is multiplied by a constant."""
    close = prices["Close"].reindex(raw.index)
    out = {f"close_over_{name}": np.log(close / raw[name]) for name in _LEVELS}
    out["macdh_over_close"] = raw["MACDh_12_26_9"] / close
    out["macd_over_close"] = raw["MACD_12_26_9"] / close
    out["ao_over_close"] = raw["AO_5_34"] / close
    width = raw["BBU_20_2.0_2.0"] - raw["BBL_20_2.0_2.0"]
    out["band_position"] = (close - raw["BBL_20_2.0_2.0"]) / width
    out["band_width"] = width / raw["BBM_20_2.0_2.0"]
    out["atr_over_close"] = raw["ATRr_14"] / close
    volume = prices["Volume"].rolling(20).sum().reindex(raw.index)
    out["obv_change_20"] = (raw["OBV"] - raw["OBV"].shift(20)) / volume
    out["di_difference"] = raw["DMP_14"] - raw["DMN_14"]
    out["cci_20"] = _cci(prices).reindex(raw.index)
    return pd.DataFrame(out | {name: raw[name] for name in _UNCHANGED})[list(SCALE_FREE)]


def extra_features(prices: pd.DataFrame, market: pd.Series) -> pd.DataFrame:
    """Twelve further columns. market is the market's daily log return on the same dates."""
    close = prices["Close"]
    ret = np.log(close).diff()
    market = market.reindex(prices.index)
    relative = ret - market
    out = {
        "ret_5": ret.rolling(5).sum(),
        "ret_21": ret.rolling(21).sum(),
        "mom_12_1": ret.rolling(231).sum().shift(21),
        "rel_5": relative.rolling(5).sum(),
        "rel_10": relative.rolling(10).sum(),
        "rel_21": relative.rolling(21).sum(),
        "vol_20": ret.rolling(20).std(),
        "vol_ratio_5_60": ret.rolling(5).std() / ret.rolling(60).std(),
        "max_21": ret.rolling(21).max(),
        "illiq_21": np.log((ret.abs() / (close * prices["Volume"])).rolling(21).mean()),
        "mkt_5": market.rolling(5).sum(),
        "mkt_vol_20": market.rolling(20).std(),
    }
    return pd.DataFrame(out)[list(EXTRA)]


def panel_features(ticker: str, prices: pd.DataFrame, market: pd.Series) -> pd.DataFrame:
    """The released matrix with its label, plus the scale-free and extra columns, by date."""
    raw = build_feature_matrix(ticker, prices=prices)
    scaled = scale_free_features(raw, prices).drop(columns=list(_UNCHANGED))  # raw already holds these
    extra = extra_features(prices, market).reindex(raw.index)
    return pd.concat([raw, scaled, extra], axis=1).replace([np.inf, -np.inf], np.nan)


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, CLIP_PROB, 1 - CLIP_PROB)
    return np.log(p / (1 - p))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def log_loss(prob: np.ndarray, label: np.ndarray) -> float:
    p = np.clip(prob, CLIP_PROB, 1 - CLIP_PROB)
    return float(-np.mean(np.where(label == 1, np.log(p), np.log1p(-p))))


@dataclass(frozen=True)
class PanelConfig:
    features: str = "scale_free"
    own_strength: bool = True  # False gives every ticker the common multiple of the ridge score
    balanced: bool = False  # True restores the class weights that blend-v1 uses


@dataclass(frozen=True)
class _Scale:
    mean: pd.DataFrame  # one row per ticker
    sd: pd.DataFrame

    def apply(self, ticker: str, rows: pd.DataFrame) -> np.ndarray:
        z = (rows - self.mean.loc[ticker]) / self.sd.loc[ticker]
        return np.clip(np.nan_to_num(z.to_numpy(dtype=float)), -CLIP_SD, CLIP_SD)


@dataclass(frozen=True)
class FittedPanel:
    config: PanelConfig
    scale: _Scale
    ridge: LogisticRegression
    trees: Any | None
    up_rate: float
    centre: float  # mean out-of-fold ridge score, the point the multiples turn around
    strength: dict[str, float]
    ridge_c: float
    n_trees: int
    train_loss: float
    valid_loss: float  # out of fold; the penalty, tree count and multiples were chosen on the same rows
    out_of_fold: pd.DataFrame  # ticker, session, fold, prob, base (the fold's training up-rate) and label

    @property
    def loss_gap(self) -> float:
        return self.valid_loss - self.train_loss

    @property
    def overfitted(self) -> bool:
        return self.loss_gap > MAX_LOSS_GAP

    def predict_proba_up(self, ticker: str, rows: pd.DataFrame) -> np.ndarray:
        X = self.scale.apply(ticker, rows[list(FEATURE_SETS[self.config.features])])
        return _blend(self.ridge, self.trees, self.up_rate, self.centre, self.strength[ticker], X)


def _blend(ridge: Any, trees: Any, up_rate: float, centre: float, strength: Any, X: np.ndarray) -> np.ndarray:
    linear = centre + strength * (logit(ridge.predict_proba(X)[:, 1]) - centre)
    tree = logit(np.full(len(X), up_rate) if trees is None else trees.predict_proba(X)[:, 1])
    return sigmoid((linear + tree) / 2)


def _ridge(c: float, balanced: bool) -> LogisticRegression:
    return LogisticRegression(C=c, max_iter=1000, random_state=SEED, class_weight="balanced" if balanced else None)


def _trees(n: int, balanced: bool) -> Any:
    import lightgbm as lgb  # local import - heavy dep

    return lgb.LGBMClassifier(
        n_estimators=n,
        num_leaves=4,
        min_child_samples=300,
        learning_rate=0.03,
        reg_lambda=10.0,
        colsample_bytree=0.5,
        random_state=SEED,
        is_unbalance=balanced,
        verbose=-1,
        n_jobs=1,
        deterministic=True,
        force_col_wise=True,
    )


@dataclass(frozen=True)
class _Rows:
    X: np.ndarray
    y: np.ndarray
    code: np.ndarray  # position of the ticker
    session: np.ndarray


def _scale(train: Mapping[str, pd.DataFrame], columns: list[str], sessions: np.ndarray) -> _Scale:
    picked = {t: f.loc[f.index.isin(sessions), columns] for t, f in train.items()}
    mean = pd.DataFrame({t: x.mean() for t, x in picked.items()}).T
    sd = pd.DataFrame({t: x.std(ddof=0) for t, x in picked.items()}).T.replace(0.0, 1.0)
    return _Scale(mean, sd)


def _rows(train: Mapping[str, pd.DataFrame], columns: list[str], scale: _Scale, sessions: np.ndarray) -> _Rows:
    X, y, code, session = [], [], [], []
    for i, (ticker, frame) in enumerate(train.items()):
        part = frame.loc[frame.index.isin(sessions)]
        X.append(scale.apply(ticker, part[columns]))
        y.append(part["label"].to_numpy(dtype=int))
        code.append(np.full(len(part), i))
        session.append(part.index.to_numpy())
    return _Rows(np.concatenate(X), np.concatenate(y), np.concatenate(code), np.concatenate(session))


def _own_slope(score: np.ndarray, label: np.ndarray) -> tuple[float, float]:
    """Slope and variance of a logistic regression of label on the centred score, by damped Newton steps."""
    penalty = np.array([_INTERCEPT_PENALTY, _SLOPE_PENALTY])
    design = np.column_stack([np.ones(len(score)), score])
    start = np.array([0.0, 1.0])
    beta = start.copy()
    offset = float(logit(np.array([label.mean()]))[0]) if len(label) else 0.0
    hessian = np.diag(penalty)
    for _ in range(50):
        p = sigmoid(offset + design @ beta)
        gradient = design.T @ (label - p) - penalty * (beta - start)
        hessian = (design * (p * (1 - p))[:, None]).T @ design + np.diag(penalty)
        step = np.clip(np.linalg.solve(hessian, gradient), -1.0, 1.0)
        beta += step
        if np.max(np.abs(step)) < 1e-10:
            break
    return float(beta[1]), float(np.linalg.inv(hessian)[1, 1])


def _strengths(score: np.ndarray, label: np.ndarray, code: np.ndarray, n: int, own: bool) -> np.ndarray:
    """Each ticker's multiple of the ridge score, shrunk towards the common one by empirical Bayes.

    A label spans PREDICTION_HORIZON_DAYS sessions, so neighbouring rows repeat each other and every variance is
    multiplied by that number.
    """
    if not own:
        return np.ones(n)
    slopes, variances = np.array([_own_slope(score[code == i], label[code == i]) for i in range(n)]).T
    variances = variances * PREDICTION_HORIZON_DAYS
    precision = 1 / variances
    common = np.average(slopes, weights=precision)
    spread = max(float(np.average((slopes - common) ** 2 - variances, weights=precision)), _MIN_SPREAD)
    common = np.average(slopes, weights=1 / (variances + spread))
    return (slopes * precision + common / spread) / (precision + 1 / spread)


def fit_panel(frames: Mapping[str, pd.DataFrame], last_session: Any, config: PanelConfig | None = None) -> FittedPanel:
    """Fit on every labelled row up to and including last_session.

    frames holds, per ticker, the feature columns and "label", indexed by one shared session number or date. The
    caller leaves out rows whose label had not resolved when the prediction is made.
    """
    config = PanelConfig() if config is None else config
    columns = list(FEATURE_SETS[config.features])
    train = {t: f.loc[:last_session].dropna(subset=["label"]) for t, f in frames.items()}
    empty = [t for t, f in train.items() if f.empty]
    if empty:
        raise ValueError(f"no labelled rows for {', '.join(empty)}")
    sessions = np.unique(np.concatenate([f.index.to_numpy() for f in train.values()]))
    splitter = TimeSeriesSplit(n_splits=N_CV_SPLITS, gap=PURGE_GAP_BARS, test_size=CV_TEST_SIZE_BARS)

    folds = []
    for fit_on, score_on in splitter.split(sessions):
        scale = _scale(train, columns, sessions[fit_on])
        folds.append(tuple(_rows(train, columns, scale, sessions[part]) for part in (fit_on, score_on)))

    ridge_scores = {
        c: [_ridge(c, config.balanced).fit(a.X, a.y).predict_proba(b.X)[:, 1] for a, b in folds] for c in RIDGE_GRID
    }
    fold_trees = [_trees(max(TREE_GRID), config.balanced).fit(a.X, a.y) for a, _ in folds]
    tree_scores = {
        n: [
            np.full(len(b.y), a.y.mean()) if n == 0 else model.predict_proba(b.X, num_iteration=n)[:, 1]
            for model, (a, b) in zip(fold_trees, folds, strict=True)
        ]
        for n in TREE_GRID
    }

    def fold_loss(scores: list[np.ndarray]) -> float:
        return float(np.mean([log_loss(p, b.y) for p, (_, b) in zip(scores, folds, strict=True)]))

    ridge_c = min(RIDGE_GRID, key=lambda c: fold_loss(ridge_scores[c]))
    n_trees = min(TREE_GRID, key=lambda n: fold_loss(tree_scores[n]))

    held = [b for _, b in folds]
    y, code = (np.concatenate([getattr(b, name) for b in held]) for name in ("y", "code"))
    score = logit(np.concatenate(ridge_scores[ridge_c]))
    centre = float(score.mean())
    strength = _strengths(score - centre, y, code, len(train), config.own_strength)
    tree = logit(np.concatenate(tree_scores[n_trees]))
    prob = sigmoid((centre + strength[code] * (score - centre) + tree) / 2)
    names = np.array(list(train))
    out_of_fold = pd.DataFrame(
        {
            "ticker": names[code],
            "session": np.concatenate([b.session for b in held]),
            "fold": np.concatenate([np.full(len(b.y), k) for k, b in enumerate(held)]),
            "prob": prob,
            "base": np.concatenate([np.full(len(b.y), a.y.mean()) for a, b in folds]),
            "label": y,
        }
    )

    scale = _scale(train, columns, sessions)
    rows = _rows(train, columns, scale, sessions)
    ridge = _ridge(ridge_c, config.balanced).fit(rows.X, rows.y)
    trees = _trees(n_trees, config.balanced).fit(rows.X, rows.y) if n_trees else None
    up_rate = float(rows.y.mean())
    fitted = _blend(ridge, trees, up_rate, centre, strength[rows.code], rows.X)
    panel = FittedPanel(
        config=config,
        scale=scale,
        ridge=ridge,
        trees=trees,
        up_rate=up_rate,
        centre=centre,
        strength={t: float(s) for t, s in zip(train, strength, strict=True)},
        ridge_c=ridge_c,
        n_trees=n_trees,
        train_loss=log_loss(fitted, rows.y),
        valid_loss=log_loss(prob, y),
        out_of_fold=out_of_fold,
    )
    logger.info(
        "%s: %d tickers, %d rows, C %g, %d trees, training loss %.4f, validation loss %.4f",
        PANEL_VERSION,
        len(train),
        len(rows.y),
        ridge_c,
        n_trees,
        panel.train_loss,
        panel.valid_loss,
    )
    if panel.overfitted:
        logger.warning("%s: validation loss exceeds training loss by %.3f", PANEL_VERSION, panel.loss_gap)
    return panel
