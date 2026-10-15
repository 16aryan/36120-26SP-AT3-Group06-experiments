"""Splitting, baselines, metrics and LightGBM helpers for the Market Risk Index model.

All splits are made on calendar dates, not rows, because the eight tokens share the
same days and move together. A gap of ``HORIZON`` days separates every train/eval
boundary: a training row at day t is labelled with MRI at t+7, so without the gap the
last week of training labels would overlap the first week of evaluation features.
"""

from __future__ import annotations

from typing import Callable

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit

from .features import ANCHOR, HORIZON, MODEL_FEATURES, REQUIRED_INPUTS, derive_model_features, risk_band

SEED = 42
HIGH_RISK_THRESHOLD = 40.0  # "High" band and above

# Which required inputs disappear when a peer service is unreachable
PEER_OUTAGES: dict[str, list[str]] = {
    "all_peers_up": [],
    "student_a_down": [k for k, v in REQUIRED_INPUTS.items() if v == "student_a"],
    "student_c_down": [k for k, v in REQUIRED_INPUTS.items() if v == "student_c"],
    "student_a_and_c_down": list(REQUIRED_INPUTS),
}

# Optuna search space, kept next to the sampler so the notebook and train script agree
SEARCH_SPACE: dict[str, str] = {
    "objective": "categorical {regression (L2), huber, regression_l1 (L1)}",
    "alpha": "float [1, 15] (Huber transition point in MRI points; only when objective = huber)",
    "n_estimators": "int [100, 1500], step 50",
    "learning_rate": "float [0.005, 0.2], log",
    "num_leaves": "int [4, 64], log",
    "max_depth": "int [2, 10]",
    "min_child_samples": "int [10, 300], log",
    "subsample": "float [0.5, 1.0] (bagging every iteration)",
    "colsample_bytree": "float [0.5, 1.0]",
    "reg_alpha": "float [1e-4, 10], log",
    "reg_lambda": "float [1e-4, 10], log",
}


# --------------------------------------------------------------------------------------
# Splits
# --------------------------------------------------------------------------------------
def date_split(
    dates: pd.Series, val_frac: float = 0.15, test_frac: float = 0.15, gap: int = HORIZON
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Boolean masks for chronological train / validation / test with ``gap``-day embargoes."""
    days = np.sort(dates.unique())
    n = len(days)
    n_test, n_val = round(n * test_frac), round(n * val_frac)
    test_days = days[n - n_test :]
    val_days = days[n - n_test - gap - n_val : n - n_test - gap]
    train_days = days[: n - n_test - gap - n_val - gap]
    return dates.isin(train_days), dates.isin(val_days), dates.isin(test_days)


def date_folds(dates: pd.Series, n_splits: int = 5, gap: int = HORIZON) -> list[tuple[np.ndarray, np.ndarray]]:
    """Expanding-window CV folds over calendar dates (row indices), with an embargo gap."""
    days = np.sort(dates.unique())
    folds = []
    for tr_days, va_days in TimeSeriesSplit(n_splits=n_splits, gap=gap).split(days):
        folds.append(
            (np.flatnonzero(dates.isin(days[tr_days])), np.flatnonzero(dates.isin(days[va_days])))
        )
    return folds


# --------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------
def regression_report(y_true, y_pred, persistence=None) -> dict[str, float]:
    """MAE/RMSE/R2 plus business-facing band metrics for MRI forecasts."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    true_hi, pred_hi = y_true >= HIGH_RISK_THRESHOLD, y_pred >= HIGH_RISK_THRESHOLD
    report = {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": r2_score(y_true, y_pred),
        "Bias": float(np.mean(y_pred - y_true)),
        "BandAccuracy": float(np.mean(risk_band(y_true) == risk_band(y_pred))),
        "HighRiskRecall": float(pred_hi[true_hi].mean()) if true_hi.any() else np.nan,
        "HighRiskPrecision": float(true_hi[pred_hi].mean()) if pred_hi.any() else np.nan,
    }
    if persistence is not None:
        report["MAE_Skill_vs_Persistence"] = 1.0 - report["MAE"] / mean_absolute_error(y_true, persistence)
    return report


# --------------------------------------------------------------------------------------
# Baselines
# --------------------------------------------------------------------------------------
def persistence_forecast(frame: pd.DataFrame) -> np.ndarray:
    """Naive forecast: risk in 7 days equals risk today."""
    return frame["CurrentMRI"].to_numpy()


def token_mean_forecast(train: pd.DataFrame, frame: pd.DataFrame, target: str = "target_MRI") -> np.ndarray:
    """Climatology forecast: each token's average MRI over the training period."""
    means = train.groupby("token")[target].mean()
    return frame["token"].map(means).fillna(train[target].mean()).to_numpy()


# --------------------------------------------------------------------------------------
# Peer-outage simulation (LightGBM native missing-value handling)
# --------------------------------------------------------------------------------------
def mask_peer_inputs(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Blank the given required inputs and rebuild the derived features from what is left."""
    out = frame.copy()
    if columns:
        out[columns] = np.nan
        out = derive_model_features(out)
    return out


def augment_with_outages(frame: pd.DataFrame, frac: float = 0.25, seed: int = SEED) -> pd.DataFrame:
    """Append masked copies of a random ``frac`` of rows for every outage scenario.

    Without NaNs in training, LightGBM has no learned direction for a missing value and
    treats it as 0 at inference (e.g. Volatility20 = 0, i.e. "no risk"). Training on
    masked copies teaches each split where missing inputs should go.
    """
    rng = np.random.default_rng(seed)
    parts = [frame]
    for name, cols in PEER_OUTAGES.items():
        if not cols:
            continue
        sample = frame.iloc[rng.choice(len(frame), size=int(len(frame) * frac), replace=False)]
        parts.append(mask_peer_inputs(sample, cols))
    return pd.concat(parts, ignore_index=True)


# --------------------------------------------------------------------------------------
# LightGBM
# --------------------------------------------------------------------------------------
def make_lgbm(**params) -> lgb.LGBMRegressor:
    """LightGBM regressor with reproducible defaults; ``params`` override them."""
    base = {"random_state": SEED, "n_jobs": 4, "verbose": -1, "deterministic": True, "force_row_wise": True}
    if params.get("subsample", 1.0) < 1.0:
        base["subsample_freq"] = 1
    return lgb.LGBMRegressor(**{**base, **params})


def suggest_lgbm_params(trial) -> dict:
    """Optuna sampler for the space documented in ``SEARCH_SPACE``."""
    objective = trial.suggest_categorical("objective", ["regression", "huber", "regression_l1"])
    params = {"alpha": trial.suggest_float("alpha", 1.0, 15.0)} if objective == "huber" else {}
    return params | {
        "objective": objective,
        "n_estimators": trial.suggest_int("n_estimators", 100, 1500, step=50),
        "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.2, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 4, 64, log=True),
        "max_depth": trial.suggest_int("max_depth", 2, 10),
        "min_child_samples": trial.suggest_int("min_child_samples", 10, 300, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
    }


def predict_mri(model, frame: pd.DataFrame, features: list[str], anchor: str | None = ANCHOR) -> np.ndarray:
    """MRI forecast in [0, 100]; with an anchor the model output is a correction to it."""
    pred = model.predict(frame[features])
    if anchor is not None:
        pred = pred + frame[anchor].to_numpy()
    return np.clip(pred, 0.0, 100.0)


def fit_model(
    model, frame: pd.DataFrame, features: list[str], anchor: str | None = ANCHOR, target: str = "target_MRI"
):
    """Fit on the direct target, or on the residual ``target - anchor`` when an anchor is given."""
    y = frame[target] - frame[anchor] if anchor is not None else frame[target]
    return model.fit(frame[features], y)


def cv_mae(
    model_factory: Callable[[], object],
    frame: pd.DataFrame,
    features: list[str],
    folds: list[tuple[np.ndarray, np.ndarray]],
    anchor: str | None = ANCHOR,
    augment: bool = False,
    target: str = "target_MRI",
) -> tuple[float, list[float]]:
    """Mean and per-fold MAE over date folds (augmentation on the training folds only)."""
    scores = []
    for tr_idx, va_idx in folds:
        tr, va = frame.iloc[tr_idx], frame.iloc[va_idx]
        if augment:
            tr = augment_with_outages(tr)
        model = fit_model(model_factory(), tr, features, anchor, target)
        scores.append(mean_absolute_error(va[target], predict_mri(model, va, features, anchor)))
    return float(np.mean(scores)), scores


def block_bootstrap_mae_diff(
    dates: pd.Series, abs_err_a, abs_err_b, block_days: int = 14, n_boot: int = 2000, seed: int = SEED
) -> dict[str, float]:
    """Paired moving-block bootstrap of MAE(a) - MAE(b) over calendar dates.

    Days are resampled in blocks so the autocorrelation of overlapping 20-day windows
    (and the co-movement of tokens on the same day) is kept inside each block.
    """
    daily = pd.DataFrame({"date": dates.to_numpy(), "d": np.asarray(abs_err_a) - np.asarray(abs_err_b)})
    per_day = daily.groupby("date")["d"].agg(["sum", "count"])
    sums, counts = per_day["sum"].to_numpy(), per_day["count"].to_numpy()
    n_days = len(per_day)
    n_blocks = int(np.ceil(n_days / block_days))
    rng = np.random.default_rng(seed)
    stats = np.empty(n_boot)
    for b in range(n_boot):
        starts = rng.integers(0, n_days - block_days + 1, size=n_blocks)
        idx = (starts[:, None] + np.arange(block_days)).ravel()[:n_days]
        stats[b] = sums[idx].sum() / counts[idx].sum()
    return {
        "mae_diff": float(sums.sum() / counts.sum()),
        "ci_low": float(np.quantile(stats, 0.025)),
        "ci_high": float(np.quantile(stats, 0.975)),
        "share_below_zero": float(np.mean(stats < 0)),
    }


def normalised_gain_importance(model: lgb.LGBMRegressor, features: list[str]) -> dict[str, float]:
    """Total split gain per feature, scaled to sum to 1."""
    gain = model.booster_.feature_importance(importance_type="gain")
    total = gain.sum() or 1.0
    return {f: round(float(g / total), 4) for f, g in zip(features, gain)}


def mean_abs_shap(model: lgb.LGBMRegressor, X: pd.DataFrame) -> pd.Series:
    """Mean |TreeSHAP| contribution per feature (LightGBM's native pred_contrib)."""
    contrib = model.predict(X, pred_contrib=True)[:, :-1]
    return pd.Series(np.abs(contrib).mean(axis=0), index=X.columns).sort_values(ascending=False)


__all__ = [
    "HIGH_RISK_THRESHOLD",
    "MODEL_FEATURES",
    "PEER_OUTAGES",
    "SEARCH_SPACE",
    "SEED",
    "augment_with_outages",
    "block_bootstrap_mae_diff",
    "cv_mae",
    "date_folds",
    "date_split",
    "fit_model",
    "make_lgbm",
    "mask_peer_inputs",
    "mean_abs_shap",
    "normalised_gain_importance",
    "persistence_forecast",
    "predict_mri",
    "regression_report",
    "suggest_lgbm_params",
    "token_mean_forecast",
]
