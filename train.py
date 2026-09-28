"""Training and Hyperparameter Optimization Pipeline for Student A (Asset Performance Analytics).

Target: Asset Performance Index (API) at horizon t+7
Model: XGBoost Regressor
Optimization: Optuna with TimeSeriesSplit Cross-Validation
Evaluation: RMSE, MAE, R² against Naive Persistence Baseline
Artifacts: models/student_a_xgboost_api.joblib and models/metadata.json
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
import xgboost as xgb

from src.data_loader import get_crypto_data, validate_ohlcv_data
from src.features import (
    STUDENT_A_MODEL_FEATURES,
    STUDENT_A_OWNED_FEATURES,
    build_student_a_dataset,
)

# Suppress Optuna verbose logging
optuna.logging.set_verbosity(optuna.logging.WARNING)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray, model_name: str = "Model") -> dict[str, float]:
    """Compute regression metrics: RMSE, MAE, R²."""
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    logger.info("[%s] RMSE: %.4f | MAE: %.4f | R²: %.4f", model_name, rmse, mae, r2)
    return {"rmse": round(rmse, 4), "mae": round(mae, 4), "r2": round(r2, 4)}


def run_optuna_study(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    n_trials: int = 40,
    n_splits: int = 5,
    random_state: int = 42,
) -> dict[str, Any]:
    """Run Optuna study using TimeSeriesSplit to find optimal XGBoost hyperparameters."""
    logger.info("Starting Optuna study (%d trials, %d-fold TimeSeriesSplit)...", n_trials, n_splits)
    tscv = TimeSeriesSplit(n_splits=n_splits)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
            "max_depth": trial.suggest_int("max_depth", 2, 6),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0, step=0.1),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0, step=0.1),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 8),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "random_state": random_state,
            "n_jobs": -1,
        }

        fold_rmses = []
        for train_idx, val_idx in tscv.split(x_train):
            x_f_tr, x_f_val = x_train.iloc[train_idx], x_train.iloc[val_idx]
            y_f_tr, y_f_val = y_train.iloc[train_idx], y_train.iloc[val_idx]

            reg = xgb.XGBRegressor(**params)
            reg.fit(x_f_tr, y_f_tr)
            preds = reg.predict(x_f_val)
            fold_rmse = np.sqrt(mean_squared_error(y_f_val, preds))
            fold_rmses.append(fold_rmse)

        return float(np.mean(fold_rmses))

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials)

    logger.info("Optuna optimization completed.")
    logger.info("Best CV RMSE: %.4f", study.best_value)
    logger.info("Best Hyperparameters: %s", study.best_params)

    return {
        "best_params": study.best_params,
        "best_cv_rmse": round(float(study.best_value), 4),
        "search_space_description": {
            "n_estimators": "Integer [100, 600], controls ensemble capacity",
            "max_depth": "Integer [2, 6], limits tree depth to prevent overfitting on noisy financial data",
            "learning_rate": "Log-uniform [0.01, 0.2], shrinkage rate for gradient boosting steps",
            "subsample": "Uniform [0.6, 1.0], row sampling ratio per boosting round",
            "colsample_bytree": "Uniform [0.6, 1.0], feature subsampling ratio per tree",
            "min_child_weight": "Integer [1, 8], minimum sum of instance weight in a leaf",
            "reg_alpha": "Log-uniform [0.001, 10.0], L1 regularization to encourage feature sparsity",
            "reg_lambda": "Log-uniform [0.001, 10.0], L2 regularization on leaf weights",
        },
    }


def train_student_a_pipeline(
    token: str = "BTC",
    test_ratio: float = 0.20,
    n_trials: int = 40,
    models_dir: str = "models",
    data_dir: str = "data",
) -> dict[str, Any]:
    """Execute complete end-to-end training and serialization pipeline for Student A."""
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(data_dir, exist_ok=True)

    # 1. Ingest Data
    df_raw = get_crypto_data(token=token, data_dir=data_dir)
    data_quality = validate_ohlcv_data(df_raw)

    # 2. Build Features & Target (t+7)
    df_dataset, df_latest = build_student_a_dataset(df_raw, forecast_horizon=7)
    target_col = "target_api_t7"

    x = df_dataset[STUDENT_A_MODEL_FEATURES]
    y = df_dataset[target_col]
    raw_api = df_dataset["raw_api"]

    # 3. Chronological Time-Series Train/Test Split (No data leakage)
    split_idx = int(len(df_dataset) * (1.0 - test_ratio))
    x_train, x_test = x.iloc[:split_idx], x.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    raw_api_test = raw_api.iloc[split_idx:]

    logger.info("Chronological Split: %d training samples, %d test samples.", len(x_train), len(x_test))

    # 4. Benchmark 1: Naive Persistence Baseline (predict today's API as API in 7 days)
    # y_hat_t+7 = raw_api_t
    naive_metrics = evaluate_predictions(y_test, raw_api_test, model_name="Naive Persistence Baseline")

    # 5. Benchmark 2: Default XGBoost
    default_xgb = xgb.XGBRegressor(random_state=42, n_jobs=-1)
    default_xgb.fit(x_train, y_train)
    default_preds = default_xgb.predict(x_test)
    default_metrics = evaluate_predictions(y_test, default_preds, model_name="Default XGBoost")

    # 6. Optuna Hyperparameter Tuning
    tuning_res = run_optuna_study(x_train, y_train, n_trials=n_trials)
    best_params = tuning_res["best_params"]

    # 7. Final Model Training with Optimal Parameters
    final_model = xgb.XGBRegressor(**best_params, random_state=42, n_jobs=-1)
    final_model.fit(x_train, y_train)
    final_preds = final_model.predict(x_test)
    final_metrics = evaluate_predictions(y_test, final_preds, model_name="Tuned XGBoost (Optuna)")

    # 8. Compute Normalized Feature Importance
    raw_importances = final_model.feature_importances_
    norm_importances = raw_importances / np.sum(raw_importances)
    feature_importance_dict = {
        feat: round(float(imp), 4)
        for feat, imp in zip(STUDENT_A_MODEL_FEATURES, norm_importances)
    }
    logger.info("Feature Importances: %s", feature_importance_dict)

    # 9. Test Latest Prediction (Live inference sanity check)
    latest_features = df_latest[STUDENT_A_MODEL_FEATURES]
    sample_prediction = float(final_model.predict(latest_features)[0])
    logger.info("Sanity check - Live predicted API for %s (+7 days): %.2f", token, sample_prediction)

    # 10. Persist Model and Metadata
    model_path = Path(models_dir) / "student_a_xgboost_api.joblib"
    joblib.dump(final_model, model_path)
    logger.info("Saved trained model to %s", model_path)

    metadata = {
        "project": "Asset Performance Index API",
        "description": "Predicts the Asset Performance Index (API) of cryptocurrencies 7 days into the future.",
        "student": "Student A",
        "role": "Asset Performance Analytics",
        "target": "Asset Performance Index",
        "target_type": "Regression",
        "algorithm": "XGBoost Regressor",
        "forecast_horizon": 7,
        "token": token,
        "owned_features": STUDENT_A_OWNED_FEATURES,
        "features": STUDENT_A_MODEL_FEATURES,
        "feature_importance": feature_importance_dict,
        "best_hyperparameters": best_params,
        "search_space": tuning_res["search_space_description"],
        "evaluation_metrics": {
            "naive_baseline": naive_metrics,
            "default_xgboost": default_metrics,
            "tuned_xgboost": final_metrics,
        },
        "sample_prediction": {
            "prediction": round(sample_prediction, 2),
            "forecast_horizon": 7,
            "date": str(df_latest["date"].iloc[0]),
        },
        "data_summary": data_quality,
    }

    metadata_path = Path(models_dir) / "metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    logger.info("Saved model metadata to %s", metadata_path)

    return metadata


if __name__ == "__main__":
    train_student_a_pipeline(token="BTC", n_trials=40)
