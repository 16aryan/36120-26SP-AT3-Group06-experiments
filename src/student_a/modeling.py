"""Modeling, cross-validation, baseline comparisons, and outage simulations for Student A.

Group 06 · UTS 36120 Advanced Machine Learning Applications (Spring 2026).
Student Name: Aryan Goel (26040826) - Role: Student A (Asset Performance Analytics)

Key methodological safeguards:
1. Embargoed chronological splitting:
   Train, validation, and test splits are partitioned strictly on calendar dates,
   with a 7-day embargo gap (equal to HORIZON) placed before validation and test sets.
   This guarantees that labels at day t (predicting t+7) never overlap future feature windows.
2. Direct vs Anchor-Correction formulations:
   We evaluate both direct prediction of target_api_t7 and residual prediction
   relative to CurrentAPI (target_api_t7 - CurrentAPI).
3. Peer outage resilience:
   We evaluate model performance when peer services (Student B, C, D) are unreachable,
   leveraging XGBoost's native branch handling for missing values (NaN).
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb

from .features import CORE_MODEL_FEATURES, HORIZON, REQUIRED_INPUTS

logger = logging.getLogger(__name__)

SEED = 42
HIGH_PERFORMANCE_THRESHOLD = 65.0  # API score >= 65 represents "Strong" or "Outperforming"

PEER_OUTAGES: dict[str, list[str]] = {
    "all_peers_up": [],
    "student_b_down": ["TrendStrength"],
    "student_c_down": ["Volatility20"],
    "student_d_down": ["RelativeVolume"],
    "all_peers_down": ["TrendStrength", "Volatility20", "RelativeVolume"],
}

SEARCH_SPACE: dict[str, str] = {
    "n_estimators": "int [100, 600], step 50 - Capacity of boosted tree ensemble",
    "max_depth": "int [2, 6] - Tree depth limit to prevent overfitting on noisy crypto prices",
    "learning_rate": "float [0.008, 0.20], log - Shrinkage step size per gradient descent update",
    "subsample": "float [0.6, 1.0], step 0.1 - Stochastic row subsampling per boosting round",
    "colsample_bytree": "float [0.5, 1.0], step 0.1 - Feature subsampling ratio per tree",
    "min_child_weight": "int [1, 10] - Minimum sum of instance weight in leaf to curb outlier sensitivity",
    "reg_alpha": "float [1e-3, 10.0], log - L1 regularization encouraging feature weight sparsity",
    "reg_lambda": "float [1e-3, 10.0], log - L2 regularization penalizing extreme leaf weights",
}


def date_split(
    dates: pd.Series,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    gap: int = HORIZON,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Partition calendar dates into chronological train, validation, and test masks with embargo gaps."""
    unique_days = np.sort(pd.Series(dates).unique())
    n = len(unique_days)
    n_test = round(n * test_frac)
    n_val = round(n * val_frac)

    test_days = unique_days[n - n_test :]
    val_days = unique_days[n - n_test - gap - n_val : n - n_test - gap]
    train_days = unique_days[: n - n_test - gap - n_val - gap]

    train_mask = dates.isin(train_days)
    val_mask = dates.isin(val_days)
    test_mask = dates.isin(test_days)

    return train_mask, val_mask, test_mask


def evaluate_regression(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
    model_name: str = "Model",
) -> dict[str, float]:
    """Compute comprehensive performance metrics: RMSE, MAE, R², and High-Performance Recall."""
    y_t = np.asarray(y_true)
    y_p = np.clip(np.asarray(y_pred), 0.0, 100.0)

    rmse = float(np.sqrt(mean_squared_error(y_t, y_p)))
    mae = float(mean_absolute_error(y_t, y_p))
    r2 = float(r2_score(y_t, y_p))

    # Business metric: Recall on High-Performance assets (API >= 65)
    high_actual = y_t >= HIGH_PERFORMANCE_THRESHOLD
    if high_actual.sum() > 0:
        high_pred = y_p >= HIGH_PERFORMANCE_THRESHOLD
        recall_high = float((high_actual & high_pred).sum() / high_actual.sum())
    else:
        recall_high = 1.0

    return {
        "RMSE": round(rmse, 4),
        "MAE": round(mae, 4),
        "R2": round(r2, 4),
        "Recall_High": round(recall_high, 4),
    }


def fit_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    params: dict[str, Any] | None = None,
) -> xgb.XGBRegressor:
    """Train XGBoost Regressor with optimal or default hyperparameters."""
    base_params = {
        "random_state": SEED,
        "n_jobs": -1,
        "objective": "reg:squarederror",
    }
    if params:
        base_params.update(params)

    model = xgb.XGBRegressor(**base_params)
    model.fit(X_train, y_train)
    return model


def normalised_gain_importance(
    model: xgb.XGBRegressor,
    features: list[str],
) -> dict[str, float]:
    """Calculate normalized gain feature importances from trained XGBoost model."""
    booster = model.get_booster()
    score_dict = booster.get_score(importance_type="gain")
    total_gain = sum(score_dict.values()) if score_dict else 1.0

    importances = {}
    for feat in features:
        raw_val = score_dict.get(feat, 0.0)
        importances[feat] = round(raw_val / total_gain, 4) if total_gain > 0 else 0.0

    return importances


def simulate_outage_data(
    df: pd.DataFrame,
    outage_scenario: str,
) -> pd.DataFrame:
    """Mask specified peer features with NaN to simulate upstream API outages."""
    if outage_scenario not in PEER_OUTAGES:
        raise ValueError(f"Unknown outage scenario: {outage_scenario}")

    df_out = df.copy()
    dropped_cols = PEER_OUTAGES[outage_scenario]
    for col in dropped_cols:
        if col in df_out.columns:
            df_out[col] = np.nan
    return df_out
