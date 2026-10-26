"""Headless training, Optuna optimization, and artefact generation pipeline for Student A.

Group 06 · UTS 36120 Advanced Machine Learning Applications (Spring 2026).
Student Name: Aryan Goel (26040826) - Role: Student A (Asset Performance Analytics)
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error

if __package__ is None or __package__ == "":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.student_a.data import audit_ohlcv, load_raw_data
    from src.student_a.features import (
        ALL_CANDIDATE_FEATURES,
        CORE_MODEL_FEATURES,
        HORIZON,
        STUDENT_A_OWNED_FEATURES,
        build_panel_dataset,
        get_clean_supervised_dataset,
    )
    from src.student_a.modeling import (
        PEER_OUTAGES,
        SEARCH_SPACE,
        SEED,
        date_split,
        evaluate_regression,
        fit_xgboost,
        normalised_gain_importance,
        simulate_outage_data,
    )
else:
    from .data import audit_ohlcv, load_raw_data
    from .features import (
        ALL_CANDIDATE_FEATURES,
        CORE_MODEL_FEATURES,
        HORIZON,
        STUDENT_A_OWNED_FEATURES,
        build_panel_dataset,
        get_clean_supervised_dataset,
    )
    from .modeling import (
        PEER_OUTAGES,
        SEARCH_SPACE,
        SEED,
        date_split,
        evaluate_regression,
        fit_xgboost,
        normalised_gain_importance,
        simulate_outage_data,
    )

# Suppress Optuna info logs
optuna.logging.set_verbosity(optuna.logging.WARNING)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def run_optuna_study(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    n_trials: int = 40,
) -> optuna.Study:
    """Run Optuna study with TPE sampler minimizing validation RMSE."""
    sampler = optuna.samplers.TPESampler(seed=SEED)
    study = optuna.create_study(direction="minimize", sampler=sampler)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
            "max_depth": trial.suggest_int("max_depth", 2, 6),
            "learning_rate": trial.suggest_float("learning_rate", 0.008, 0.20, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0, step=0.1),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0, step=0.1),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        }

        model = fit_xgboost(X_train, y_train, params=params)
        val_preds = model.predict(X_val)
        rmse = float(np.sqrt(mean_squared_error(y_val, val_preds)))
        return rmse

    study.optimize(objective, n_trials=n_trials)
    logger.info("Optuna optimization completed. Best Val RMSE: %.4f", study.best_value)
    return study


def execute_pipeline(
    refresh: bool = False,
    n_trials: int = 40,
    output_dir: str = "models/student_a",
    processed_dir: str = "data/processed/student_a",
    reports_dir: str = "reports/student_a",
) -> dict[str, Any]:
    """Execute complete end-to-end data processing, tuning, evaluation, and serialization."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    Path(processed_dir).mkdir(parents=True, exist_ok=True)
    Path(reports_dir).mkdir(parents=True, exist_ok=True)

    # 1. Ingest Data & Audit
    raw_df = load_raw_data(refresh=refresh)
    audit_table = audit_ohlcv(raw_df)

    # 2. Engineer Features and Build Supervised Dataset
    panel_df = build_panel_dataset(raw_df)
    supervised_df = get_clean_supervised_dataset(panel_df)

    # 3. Chronological Embargoed Split (70% train, 15% val, 15% test, 7-day embargo)
    train_mask, val_mask, test_mask = date_split(supervised_df["date"], val_frac=0.15, test_frac=0.15, gap=HORIZON)

    train_data = supervised_df[train_mask].copy()
    val_data = supervised_df[val_mask].copy()
    test_data = supervised_df[test_mask].copy()

    logger.info(
        "Split sizes: Train=%d (%s to %s) | Val=%d (%s to %s) | Test=%d (%s to %s)",
        len(train_data), train_data["date"].dt.date.min(), train_data["date"].dt.date.max(),
        len(val_data), val_data["date"].dt.date.min(), val_data["date"].dt.date.max(),
        len(test_data), test_data["date"].dt.date.min(), test_data["date"].dt.date.max(),
    )

    # Save processed splits
    X_train = train_data[CORE_MODEL_FEATURES]
    y_train = train_data["target_api_t7"]
    X_val = val_data[CORE_MODEL_FEATURES]
    y_val = val_data["target_api_t7"]
    X_test = test_data[CORE_MODEL_FEATURES]
    y_test = test_data["target_api_t7"]

    X_train.to_csv(Path(processed_dir) / "X_train.csv", index=False)
    y_train.to_csv(Path(processed_dir) / "y_train.csv", index=False)
    X_val.to_csv(Path(processed_dir) / "X_val.csv", index=False)
    y_val.to_csv(Path(processed_dir) / "y_val.csv", index=False)
    X_test.to_csv(Path(processed_dir) / "X_test.csv", index=False)
    y_test.to_csv(Path(processed_dir) / "y_test.csv", index=False)

    # 4. Feature Ablation Experiment on Validation Set
    feature_sets = {
        "1. Owned Return20 Only": ["Return20"],
        "2. Return20 + TrendStrength": ["Return20", "TrendStrength"],
        "3. Core 4 Features (Assigned)": CORE_MODEL_FEATURES,
        "4. Core + CurrentAPI Anchor": CORE_MODEL_FEATURES + ["CurrentAPI"],
        "5. Core + Full Carry Window": ALL_CANDIDATE_FEATURES,
    }
    ablation_rows = []
    for set_name, feats in feature_sets.items():
        m = fit_xgboost(train_data[feats], y_train)
        preds_v = m.predict(val_data[feats])
        metrics_v = evaluate_regression(y_val, preds_v, set_name)
        metrics_v["Feature Set"] = set_name
        metrics_v["Features Count"] = len(feats)
        ablation_rows.append(metrics_v)

    ablation_df = pd.DataFrame(ablation_rows).set_index("Feature Set")
    ablation_df.to_csv(Path(reports_dir) / "d2_feature_set_ablation.csv")

    # 5. Model Benchmarking on Validation Set
    val_comparisons = []

    # Benchmark 1: Naive Persistence (predict CurrentAPI)
    val_comparisons.append({
        "Model": "Naive Persistence (CurrentAPI)",
        **evaluate_regression(y_val, val_data["CurrentAPI"]),
    })

    # Benchmark 2: Structural Carry-Forward (CarryAPI)
    val_comparisons.append({
        "Model": "Structural Carry-Forward (CarryAPI)",
        **evaluate_regression(y_val, val_data["CarryAPI"]),
    })

    # Benchmark 3: Ridge Regression (L2)
    ridge = Ridge(alpha=1.0)
    ridge.fit(X_train.fillna(0), y_train)
    val_comparisons.append({
        "Model": "Ridge Regression (L2)",
        **evaluate_regression(y_val, ridge.predict(X_val.fillna(0))),
    })

    # Benchmark 4: Default XGBoost
    default_xgb = fit_xgboost(X_train, y_train)
    val_comparisons.append({
        "Model": "Default XGBoost (Untuned)",
        **evaluate_regression(y_val, default_xgb.predict(X_val)),
    })

    # 6. Optuna Hyperparameter Optimization
    study = run_optuna_study(X_train, y_train, X_val, y_val, n_trials=n_trials)
    best_params = study.best_params

    # Save Optuna trial records
    trials_df = study.trials_dataframe()
    trials_df.to_csv(Path(reports_dir) / "j2_optuna_trials.csv", index=False)

    # Benchmark 5: Optuna Tuned XGBoost
    tuned_xgb = fit_xgboost(X_train, y_train, params=best_params)
    val_comparisons.append({
        "Model": "Optuna-Tuned XGBoost (Validation Best)",
        **evaluate_regression(y_val, tuned_xgb.predict(X_val)),
    })

    val_comparison_df = pd.DataFrame(val_comparisons).set_index("Model")
    val_comparison_df.to_csv(Path(reports_dir) / "j3_validation_comparison.csv")

    # 7. Evaluate on Out-Of-Sample Test Set
    test_metrics = []
    # Test Baseline 1: Naive Persistence
    test_metrics.append({
        "Model": "Naive Persistence (CurrentAPI)",
        **evaluate_regression(y_test, test_data["CurrentAPI"]),
    })
    # Test Baseline 2: Structural Carry-Forward
    test_metrics.append({
        "Model": "Structural Carry-Forward (CarryAPI)",
        **evaluate_regression(y_test, test_data["CarryAPI"]),
    })
    # Test Model 3: Ridge Regression
    test_metrics.append({
        "Model": "Ridge Regression (L2)",
        **evaluate_regression(y_test, ridge.predict(X_test.fillna(0))),
    })
    # Test Model 4: Default XGBoost
    test_metrics.append({
        "Model": "Default XGBoost",
        **evaluate_regression(y_test, default_xgb.predict(X_test)),
    })
    # Test Model 5: Tuned XGBoost
    test_preds = tuned_xgb.predict(X_test)
    test_metrics.append({
        "Model": "Optuna-Tuned XGBoost (Production)",
        **evaluate_regression(y_test, test_preds),
    })

    test_metrics_df = pd.DataFrame(test_metrics).set_index("Model")
    test_metrics_df.to_csv(Path(reports_dir) / "j4_test_metrics.csv")

    # 8. Peer Outage Resilience Test on Hold-Out Test Set
    outage_rows = []
    for scenario in PEER_OUTAGES:
        X_test_out = simulate_outage_data(X_test, scenario)
        preds_out = tuned_xgb.predict(X_test_out)
        res_out = evaluate_regression(y_test, preds_out)
        res_out["Scenario"] = scenario
        outage_rows.append(res_out)
    outage_df = pd.DataFrame(outage_rows).set_index("Scenario")
    outage_df.to_csv(Path(reports_dir) / "j4_outage_resilience.csv")

    # 9. Compute Normalized Feature Importance
    importances = normalised_gain_importance(tuned_xgb, CORE_MODEL_FEATURES)

    # 10. Refit on Combined Train+Val Partition for Production Deployment
    train_val_X = pd.concat([X_train, X_val], ignore_index=True)
    train_val_y = pd.concat([y_train, y_val], ignore_index=True)
    final_production_model = fit_xgboost(train_val_X, train_val_y, params=best_params)

    # Persist Final Artefacts
    model_path = Path(output_dir) / "student_a_xgboost_api.joblib"
    joblib.dump(final_production_model, model_path)
    logger.info("Saved serialized production model to %s", model_path)

    metadata = {
        "project": "Asset Performance Index API",
        "description": "Predicts the Asset Performance Index (API) of cryptocurrencies 7 days into the future.",
        "student": "Student A",
        "student_name": "Aryan Goel",
        "student_id": "26040826",
        "role": "Asset Performance Analytics",
        "target": "Asset Performance Index",
        "target_description": "Continuous composite index (0-100) combining 20-day return momentum, trend strength, trading volume participation, and price stability forecasted 7 days into the future (t+7).",
        "target_type": "Regression",
        "algorithm": "XGBoost Regressor",
        "forecast_horizon": HORIZON,
        "features": CORE_MODEL_FEATURES,
        "owned_features": STUDENT_A_OWNED_FEATURES,
        "feature_importance": importances,
        "best_hyperparameters": best_params,
        "search_space": SEARCH_SPACE,
        "evaluation_metrics": {
            "validation_comparison": val_comparison_df.to_dict(orient="index"),
            "test_metrics": test_metrics_df.to_dict(orient="index"),
            "outage_resilience": outage_df.to_dict(orient="index"),
        },
        "sample_prediction": {
            "token": "BTC",
            "prediction": round(float(final_production_model.predict(X_test.iloc[[-1]])[0]), 2),
            "forecast_horizon": HORIZON,
            "date": str(test_data["date"].iloc[-1].date()),
        },
        "data_summary": audit_table.to_dict(orient="index"),
    }

    metadata_path = Path(output_dir) / "metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    logger.info("Saved metadata to %s", metadata_path)

    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Student A training pipeline")
    parser.add_argument("--refresh", action="store_true", help="Download fresh candles from Kraken API")
    parser.add_argument("--trials", type=int, default=40, help="Number of Optuna tuning trials")
    parser.add_argument("--output-dir", type=str, default="models/student_a", help="Output directory for model artefacts")
    args = parser.parse_args()

    execute_pipeline(refresh=args.refresh, n_trials=args.trials, output_dir=args.output_dir)

