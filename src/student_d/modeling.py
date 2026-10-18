"""Chronological evaluation and outage-aware LightGBM multiclass training."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, log_loss

from .features import HORIZON, LABELS, MODEL_FEATURES, PEER_FEATURES


def chronological_splits(frame: pd.DataFrame, validation_fraction=.15,
                         test_fraction=.15) -> dict[str, pd.DataFrame]:
    days = np.sort(pd.to_datetime(frame.date).unique())
    if len(days) < 30:
        raise ValueError("At least 30 unique dates are needed for chronological splits")
    test_start = pd.Timestamp(days[-max(1, round(len(days) * test_fraction))])
    validation_start = pd.Timestamp(days[-max(2, round(len(days) * (test_fraction + validation_fraction)))])
    target_dates = pd.to_datetime(frame.target_date)
    dates = pd.to_datetime(frame.date)
    return {
        "train": frame[target_dates < validation_start].copy(),
        "validation": frame[(dates >= validation_start) & (target_dates < test_start)].copy(),
        "test": frame[dates >= test_start].copy(),
    }


def outage_augment(x: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    """Make peer outages a learned missingness pattern, without inventing peer values."""
    xs = [x[MODEL_FEATURES].copy()]
    for columns in [*PEER_FEATURES.values(), sum(PEER_FEATURES.values(), [])]:
        masked = x[MODEL_FEATURES].copy()
        masked.loc[:, columns] = np.nan
        xs.append(masked)
    return pd.concat(xs, ignore_index=True), pd.concat([y] * len(xs), ignore_index=True)


def make_model(params: dict | None = None) -> lgb.LGBMClassifier:
    defaults = {"objective": "multiclass", "num_class": 5, "n_estimators": 250,
                "learning_rate": .05, "num_leaves": 15, "max_depth": 5,
                "min_child_samples": 80, "colsample_bytree": .9,
                "subsample": .9, "subsample_freq": 1, "reg_lambda": 2.0,
                "random_state": 36120, "n_jobs": 4, "verbosity": -1}
    defaults.update(params or {})
    return lgb.LGBMClassifier(**defaults)


def fit_model(frame: pd.DataFrame, params: dict | None = None,
              augment: bool = True) -> lgb.LGBMClassifier:
    x = frame[MODEL_FEATURES]
    y = frame.target_class.astype(int)
    if augment:
        x, y = outage_augment(x, y)
    return make_model(params).fit(x, y)


def metrics(model, frame: pd.DataFrame) -> dict:
    truth = frame.target_class.astype(int).to_numpy()
    probabilities = model.predict_proba(frame[MODEL_FEATURES])
    prediction = np.argmax(probabilities, axis=1)
    return {"rows": len(frame), "macro_f1": float(f1_score(truth, prediction, average="macro", zero_division=0)),
            "balanced_accuracy": float(balanced_accuracy_score(truth, prediction)),
            "log_loss": float(log_loss(truth, probabilities, labels=list(range(5)))),
            "per_class_f1": {name: float(score) for name, score in zip(
                LABELS, f1_score(truth, prediction, average=None, labels=list(range(5)), zero_division=0))}}
