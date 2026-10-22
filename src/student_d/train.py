"""Reproduce Student D TOR results: python -m src.student_d.train --trials 20."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, f1_score

from src.student_b.data import load_provided_dataset  # shared raw-data adapter, not Student B model
from .features import LABELS, MODEL_FEATURES, build_dataset
from .modeling import chronological_splits, fit_model, metrics

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "models/student_d/student_d_lgbm_tor.joblib"
METADATA = ROOT / "models/student_d/student_d_metadata.json"
REPORT = ROOT / "reports/student_d"
FIGURES = ROOT / "reports/figures/student_d"
KRAKEN = ROOT / "data/raw/student_b/kraken_ohlcv_daily.csv"  # committed source snapshot
CMC = ROOT / "data/raw/coinmarketcap"


def labelled(raw: pd.DataFrame) -> pd.DataFrame:
    df = build_dataset(raw)
    df = df.dropna(subset=MODEL_FEATURES + ["target_class"])
    return df.sort_values(["date", "token"]).reset_index(drop=True)


def optuna_search(train: pd.DataFrame, trials: int) -> optuna.Study:
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    # Three forward validation windows, each with a seven-day target embargo.
    dates = np.sort(train.date.unique())
    folds = []
    for fraction in [.55, .68, .81]:
        start = pd.Timestamp(dates[int(len(dates) * fraction)])
        stop = pd.Timestamp(dates[min(len(dates) - 1, int(len(dates) * (fraction + .10)))])
        tr = train[train.target_date < start]
        va = train[(train.date >= start) & (train.date <= stop)]
        folds.append((tr, va))

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 120, 360, step=60),
            "learning_rate": trial.suggest_float("learning_rate", .02, .12, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 7, 31),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "min_child_samples": trial.suggest_int("min_child_samples", 40, 160, step=20),
            "reg_lambda": trial.suggest_float("reg_lambda", .1, 10, log=True),
        }
        scores = []
        for tr, va in folds:
            model = fit_model(tr, params)
            pred = model.predict(va[MODEL_FEATURES])
            scores.append(f1_score(va.target_class.astype(int), pred, average="macro", zero_division=0))
        trial.set_user_attr("fold_macro_f1", [float(v) for v in scores])
        return float(np.mean(scores))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=36120))
    study.optimize(objective, n_trials=trials)
    return study


def main(trials: int = 20) -> dict:
    REPORT.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    provided = load_provided_dataset(CMC)
    provided_ds = labelled(provided)
    kraken = pd.read_csv(KRAKEN, parse_dates=["date"])
    kraken_ds = labelled(kraken)
    # CMC ends 2025-12-31. No Kraken 2025 labels can enter the held-out test.
    dev = provided_ds[provided_ds.target_date < pd.Timestamp("2026-01-01")].copy()
    split = chronological_splits(dev, validation_fraction=.15, test_fraction=.0001)
    train = split["train"]
    validation = split["validation"]
    test = kraken_ds[kraken_ds.date >= pd.Timestamp("2026-01-08")].copy()
    if min(len(train), len(validation), len(test)) == 0:
        raise RuntimeError("A chronological partition is empty")

    study = optuna_search(train, trials)
    best = study.best_params
    candidate = fit_model(train, best)
    validation_metrics = metrics(candidate, validation)
    validation_metrics["majority_macro_f1"] = float(f1_score(
        validation.target_class.astype(int),
        np.repeat(train.target_class.mode().iloc[0], len(validation)), average="macro", zero_division=0))
    validation_metrics["persistence_macro_f1"] = float(f1_score(
        validation.target_class.astype(int), validation.current_class.fillna(2).astype(int),
        average="macro", zero_division=0))

    # Test only once after parameter selection. Then refit on all observed labels.
    test_model = fit_model(dev, best)
    test_metrics = metrics(test_model, test)
    test_metrics["majority_macro_f1"] = float(f1_score(
        test.target_class.astype(int),
        np.repeat(dev.target_class.mode().iloc[0], len(test)), average="macro", zero_division=0))
    test_metrics["persistence_macro_f1"] = float(f1_score(
        test.target_class.astype(int), test.current_class.fillna(2).astype(int),
        average="macro", zero_division=0))
    for peer, cols in {"student_a": ["Return20"], "student_b": ["MA5", "MA20"],
                       "student_c": ["Volatility20"], "all_peers": ["Return20", "MA5", "MA20", "Volatility20"]}.items():
        masked = test.copy()
        masked.loc[:, cols] = np.nan
        test_metrics[f"{peer}_outage_macro_f1"] = metrics(test_model, masked)["macro_f1"]

    predictions = test_model.predict(test[MODEL_FEATURES]).astype(int)
    cm = confusion_matrix(test.target_class.astype(int), predictions, labels=list(range(5)))
    pd.DataFrame(cm, index=LABELS, columns=LABELS).to_csv(REPORT / "test_confusion_matrix.csv")
    fig, ax = plt.subplots(figsize=(8, 6))
    ConfusionMatrixDisplay(cm, display_labels=LABELS).plot(ax=ax, cmap="Blues", xticks_rotation=35,
                                                              values_format="d", colorbar=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "test_confusion_matrix.png", dpi=160)
    plt.close(fig)
    study.trials_dataframe().to_csv(REPORT / "optuna_trials.csv", index=False)
    pd.DataFrame({"date": test.date, "token": test.token,
                  "target_date": test.target_date, "true": test.target_class.astype(int),
                  "predicted": predictions}).to_csv(REPORT / "test_predictions.csv", index=False)

    final_training = pd.concat([dev, test], ignore_index=True)
    final = fit_model(final_training, best)
    joblib.dump(final, MODEL)
    importance = dict(zip(MODEL_FEATURES, [int(x) for x in final.booster_.feature_importance(importance_type="gain")]))
    meta = {
        "student": "Kang Fu", "student_id": "24998534", "group_id": "06",
        "target": "Trading Opportunity Rating (TOR) at t+7", "forecast_horizon": 7,
        "algorithm": "LightGBM multiclass classifier", "labels": LABELS,
        "model_features": MODEL_FEATURES, "owned_features": ["SMA20Volume", "RelativeVolume"],
        "features": MODEL_FEATURES,
        "tor_formula": "OS=0.40*((Return20+0.20)/0.40)+0.30*(MA5/MA20)+0.20*(min(RelativeVolume,2)/2)-0.10*min(Volatility20/0.10,1)",
        "best_params": best, "optuna_trials": trials, "optuna_best_cv_macro_f1": float(study.best_value),
        "validation_metrics": validation_metrics, "test_metrics": test_metrics,
        "feature_importance_gain": importance,
        "feature_importance": {name: gain / sum(importance.values()) for name, gain in importance.items()},
        "data_sources": {"development": "course CoinMarketCap exports through 2025-12-31",
                         "held_out_test": "committed Kraken daily OHLCV snapshot, 2026 onward",
                         "deployment_training": "development and 2026 labelled Kraken rows"},
        "rows": {"train": len(train), "validation": len(validation), "test": len(test),
                 "final_training": len(final_training)},
        "date_ranges": {name: {"first": str(f.date.min().date()), "last": str(f.date.max().date())}
                        for name, f in [("train", train), ("validation", validation), ("test", test)]},
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "limitations": ["Classification is not an investment recommendation.",
                        "Peer outages are learned through missing-feature augmentation; confidence may be miscalibrated.",
                        "CoinMarketCap and Kraken volume definitions/exchange coverage differ."],
    }
    METADATA.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (REPORT / "metrics.json").write_text(json.dumps({"validation": validation_metrics, "test": test_metrics}, indent=2), encoding="utf-8")
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=20)
    args = parser.parse_args()
    print(json.dumps(main(args.trials)["test_metrics"], indent=2))
