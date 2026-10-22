"""End-to-end training of the Student B Market Risk Index model.

Reproduces the final artefacts of notebooks/36120_26SP_AT3_Group06_25974991_experiment.ipynb:

    python -m src.student_b.train                # provided dataset + committed Kraken snapshot, 100 Optuna trials
    python -m src.student_b.train --refresh      # pull a fresh 720-day window from Kraken first
    python -m src.student_b.train --trials 30    # quicker study

Data design:
    train + validation  course-provided CoinMarketCap history (labels up to 2025-12-31)
    test                Kraken API data from 2026 (out of time and out of source), 7-day embargo
    deployed model      refitted on the provided history plus the labelled 2026 Kraken rows

Outputs:
    models/student_b_lgbm_mri.joblib   LightGBM correction model (predicts MRI_t+7 - CarryMRI_t)
    models/student_b_metadata.json     features, importance, hyperparameters, evaluation, bands
"""

from __future__ import annotations

import argparse
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import sklearn

from . import data as bdata
from . import features as bfeat
from . import modeling as bm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_SNAPSHOT = PROJECT_ROOT / "data" / "raw" / "student_b" / "kraken_ohlcv_daily.csv"
PROVIDED_DIR = PROJECT_ROOT / "data" / "raw" / "coinmarketcap"
SOURCE_SWITCH = pd.Timestamp("2026-01-01")  # provided history ends 2025-12-31; API data takes over
MODEL_PATH = PROJECT_ROOT / "models" / "student_b" / "student_b_lgbm_mri.joblib"
METADATA_PATH = PROJECT_ROOT / "models" / "student_b" / "student_b_metadata.json"
N_TRIALS = 100
INTERVAL_COVERAGE = 0.80


def load_sources(refresh: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(provided CoinMarketCap history on a daily calendar, closed Kraken candles)."""
    provided = bdata.reindex_daily(bdata.load_provided_dataset(PROVIDED_DIR))
    kraken = bdata.load_or_fetch_snapshot(RAW_SNAPSHOT, refresh=refresh)
    return provided, kraken


def labelled_dataset(raw: pd.DataFrame, source: str | None = None) -> pd.DataFrame:
    """Model table with warm-up rows, gap-affected rows and unlabelled (last 7 days) rows removed."""
    ds = bfeat.build_dataset(raw)
    needed = list(bfeat.REQUIRED_INPUTS) + bfeat.CARRY_FEATURES + ["target_MRI"]
    ds = ds.dropna(subset=needed).sort_values(["date", "token"]).reset_index(drop=True)
    if source:
        ds["source"] = source
    return ds


def evaluation_splits(provided_ds: pd.DataFrame, kraken_ds: pd.DataFrame, val_frac: float = 0.15) -> dict[str, pd.DataFrame]:
    """Train / validation from the provided history, test from 2026 API data.

    'development' (train + validation + the embargo between them) is what the test model
    is fitted on; 'deployment' adds the labelled 2026 API rows for the final model.
    """
    gap = pd.Timedelta(days=bfeat.HORIZON)
    dev = provided_ds[provided_ds["target_date"] < SOURCE_SWITCH].reset_index(drop=True)
    days = np.sort(dev["date"].unique())
    val_start = days[len(days) - round(len(days) * val_frac)]
    test = kraken_ds[kraken_ds["date"] >= SOURCE_SWITCH + gap].reset_index(drop=True)
    recent = kraken_ds[kraken_ds["date"] >= SOURCE_SWITCH].reset_index(drop=True)
    return {
        "train": dev[dev["date"] < val_start - gap].reset_index(drop=True),
        "val": dev[dev["date"] >= val_start].reset_index(drop=True),
        "test": test,
        "development": dev,
        "deployment": pd.concat([dev, recent], ignore_index=True),
    }


def run_study(
    train: pd.DataFrame,
    features: list[str] = bfeat.MODEL_FEATURES,
    anchor: str | None = bfeat.ANCHOR,
    n_trials: int = N_TRIALS,
    augment: bool = True,
) -> optuna.Study:
    """TPE search minimising 5-fold expanding-window CV MAE on the training period."""
    folds = bm.date_folds(train["date"])

    def objective(trial: optuna.Trial) -> float:
        params = bm.suggest_lgbm_params(trial)
        score, fold_scores = bm.cv_mae(lambda: bm.make_lgbm(**params), train, features, folds, anchor, augment)
        trial.set_user_attr("fold_mae", [round(s, 4) for s in fold_scores])
        return score

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=bm.SEED))
    study.optimize(objective, n_trials=n_trials)
    return study


def fit_lgbm(frame: pd.DataFrame, params: dict, augment: bool = True) -> lgb.LGBMRegressor:
    """Fit the anchored LightGBM correction model on ``frame`` (optionally outage-augmented)."""
    frame = bm.augment_with_outages(frame) if augment else frame
    return bm.fit_model(bm.make_lgbm(**params), frame, bfeat.MODEL_FEATURES, bfeat.ANCHOR)


def test_evaluation(splits: dict[str, pd.DataFrame], params: dict) -> dict:
    """Refit on the development period and score the untouched test period once.

    The prediction interval pools out-of-sample residuals from two regimes: validation
    (model fitted on train) and test (model fitted on train + validation).
    """
    model = fit_lgbm(splits["development"], params)
    test = splits["test"]
    pred = bm.predict_mri(model, test, bfeat.MODEL_FEATURES)
    val_model = fit_lgbm(splits["train"], params)
    val_pred = bm.predict_mri(val_model, splits["val"], bfeat.MODEL_FEATURES)
    residual = np.r_[test["target_MRI"].to_numpy() - pred, splits["val"]["target_MRI"].to_numpy() - val_pred]
    lo, hi = (1 - INTERVAL_COVERAGE) / 2, 1 - (1 - INTERVAL_COVERAGE) / 2
    return {
        "model": bm.regression_report(test["target_MRI"], pred, bm.persistence_forecast(test)),
        "persistence": bm.regression_report(test["target_MRI"], bm.persistence_forecast(test)),
        "carry_forward": bm.regression_report(test["target_MRI"], test["CarryMRI"]),
        "residual_quantiles": {"low": float(np.quantile(residual, lo)), "high": float(np.quantile(residual, hi))},
        "predictions": pred,
        "fitted_model": model,
    }


def _round(obj, ndigits: int = 4):
    if isinstance(obj, dict):
        return {k: _round(v, ndigits) for k, v in obj.items()}
    if isinstance(obj, (float, np.floating)):
        return round(float(obj), ndigits)
    return obj


def build_metadata(
    splits: dict[str, pd.DataFrame],
    model: lgb.LGBMRegressor,
    params: dict,
    study: optuna.Study,
    test_result: dict,
) -> dict:
    """Everything the FastAPI service and the report need to describe the model."""
    ds = splits["deployment"]
    shap = bm.mean_abs_shap(model, ds[bfeat.MODEL_FEATURES])
    span = lambda f: {"start": str(f["date"].min().date()), "end": str(f["date"].max().date()), "rows": len(f)}
    return {
        "project": "Market Risk Index API",
        "student": {"name": "Dhruv Sharma", "id": "25974991", "role": "Student B - Market Risk Analytics", "group": "Group 06"},
        "target": "Market Risk Index (MRI)",
        "target_description": (
            "0-100 composite of 20-day volatility (40%), drawdown from the 20-day high (30%), "
            "downside 20-day return (20%) and gap risk (10%), forecast for t+7."
        ),
        "target_formula": "MRI = 100 * (0.40*VRN + 0.30*DRN + 0.20*RRN + 0.10*GRN)",
        "algorithm": "LightGBM Regressor",
        "forecast_horizon": bfeat.HORIZON,
        "anchor": bfeat.ANCHOR,
        "prediction_formula": "MRI(t+7) = clip(CarryMRI(t) + LightGBM(features(t)), 0, 100)",
        "features": bfeat.MODEL_FEATURES,
        "required_inputs": bfeat.REQUIRED_INPUTS,
        "feature_sources": {
            "Return20": "Student A /features",
            "Volatility20": "Student C /features",
            "DrawdownRisk": "Student C MaxPrice20 + own Close",
            "GR": "Student C /features",
            "CurrentMRI": "MRI formula over the four required inputs",
            "Volatility13": "Student B (own Kraken OHLCV)",
            "Drawdown13": "Student B (own Kraken OHLCV)",
            "Return13": "Student B (own Kraken OHLCV)",
            "CarryMRI": "Student B (own Kraken OHLCV)",
        },
        "owned_features": bfeat.OWNED_FEATURES,
        "feature_importance": bm.normalised_gain_importance(model, bfeat.MODEL_FEATURES),
        "feature_importance_type": "normalised total split gain of the deployed LightGBM model",
        "shap_importance": _round((shap / shap.sum()).to_dict()),
        "risk_bands": {name: lower for lower, name in bfeat.RISK_BANDS},
        "hyperparameters": params,
        "hyperparameter_search": {
            "library": f"optuna {optuna.__version__}",
            "sampler": f"TPESampler(seed={bm.SEED})",
            "n_trials": len(study.trials),
            "objective": "mean MAE over 5 expanding-window date folds (7-day embargo) on the training period",
            "best_cv_mae": round(study.best_value, 4),
            "search_space": bm.SEARCH_SPACE,
        },
        "missing_value_strategy": (
            "Peer inputs that cannot be fetched are sent as NaN. The model was trained with 25% "
            "masked copies per outage scenario, so LightGBM's native missing-value splits route "
            "them; the CarryMRI anchor is computed from the service's own OHLCV and is always available."
        ),
        "evaluation": {
            "protocol": (
                "train/validation on the provided CoinMarketCap history (chronological, 7-day embargo); "
                "test on 2026 Kraken API data, scored once after refitting on train+validation"
            ),
            "train": span(splits["train"]),
            "validation": span(splits["val"]),
            "test": span(splits["test"]),
            "test_metrics": _round(test_result["model"]),
            "baselines_test": _round({"persistence": test_result["persistence"], "carry_forward": test_result["carry_forward"]}),
        },
        "prediction_interval": {
            "coverage": INTERVAL_COVERAGE,
            "method": "empirical quantiles of out-of-sample validation and test residuals",
            **_round(test_result["residual_quantiles"]),
        },
        "training_data": {
            "source": (
                "course-provided CoinMarketCap daily history (to 2025-12-31) plus Kraken public REST API "
                "/0/public/OHLC (interval=1440) for 2026; inference uses Kraken only"
            ),
            "tokens": sorted(ds["token"].unique().tolist()),
            **span(ds),
        },
        "library_versions": {
            "python": platform.python_version(),
            "lightgbm": lgb.__version__,
            "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "optuna": optuna.__version__,
        },
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def save_artifacts(model: lgb.LGBMRegressor, metadata: dict) -> None:
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    METADATA_PATH.write_text(json.dumps(metadata, indent=2))


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--refresh", action="store_true", help="re-download the Kraken snapshot")
    parser.add_argument("--trials", type=int, default=N_TRIALS)
    args = parser.parse_args(argv)

    provided, kraken = load_sources(refresh=args.refresh)
    splits = evaluation_splits(labelled_dataset(provided, "provided"), labelled_dataset(kraken, "kraken"))
    study = run_study(splits["train"], n_trials=args.trials)
    params = study.best_params
    result = test_evaluation(splits, params)
    final_model = fit_lgbm(splits["deployment"], params)
    metadata = build_metadata(splits, final_model, params, study, result)
    save_artifacts(final_model, metadata)
    print(json.dumps({"best_cv_mae": metadata["hyperparameter_search"]["best_cv_mae"], **metadata["evaluation"]["test_metrics"]}, indent=2))
    return metadata


if __name__ == "__main__":
    main()
