"""Five-class XGBoost helpers with calendar purging and explicit label order."""

from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report,
    confusion_matrix, f1_score, log_loss,
)
from sklearn.model_selection import TimeSeriesSplit

from .features import CLASS_LABELS, CLASS_TO_ID, HORIZON, MODEL_FEATURES

SEED = 42
CLASS_IDS = np.arange(len(CLASS_LABELS))
SEARCH_SPACE = {
    "n_estimators": "int 100..500, step 50; ensemble capacity",
    "max_depth": "int 2..6; restrict regime-specific overfitting",
    "learning_rate": "float 0.01..0.20, log; boosting shrinkage",
    "min_child_weight": "float 1..20, log; minimum leaf Hessian mass",
    "subsample": "float 0.6..1.0; stochastic row sampling",
    "colsample_bytree": "float 0.7..1.0; retain at least two of three predictors per tree",
    "reg_alpha": "float 1e-4..10, log; L1 regularization",
    "reg_lambda": "float 1e-3..20, log; L2 regularization",
}
OUTAGES = {
    "all_available": [], "student_a_down": ["Return20"],
    "student_b_down": ["MA5", "MA20"], "both_down": list(MODEL_FEATURES),
}


def date_folds(frame: pd.DataFrame, n_splits: int = 5):
    """Expand over unique origin dates; purge by actual future label dates too.

    Returns positional indices into frame. All tokens sharing a date remain
    together; label equality at a validation origin is also purged.
    """
    days = np.sort(frame.date.unique())
    folds = []
    for tr_days, va_days in TimeSeriesSplit(n_splits=n_splits, gap=HORIZON).split(days):
        va = np.flatnonzero(frame.date.isin(days[va_days]))
        first_val = frame.iloc[va].date.min()
        tr = np.flatnonzero(frame.date.isin(days[tr_days]) & frame.target_date.lt(first_val))
        if not len(tr) or not len(va):
            raise ValueError("Empty purged fold")
        if frame.iloc[tr].target_date.max() >= first_val:
            raise ValueError("Future labels overlap validation")
        folds.append((tr, va))
    return folds


def class_distribution(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    counts = frame.target_class_id.value_counts().reindex(CLASS_IDS, fill_value=0)
    return pd.DataFrame({"partition": name, "class_id": CLASS_IDS,
                         "label": CLASS_LABELS, "count": counts.to_numpy(dtype=int),
                         "percent": counts.to_numpy(dtype=float) * 100 / len(frame)})


def require_class_coverage(frame: pd.DataFrame, name: str):
    observed = set(frame.target_class_id.dropna().astype(int))
    if observed != set(CLASS_IDS):
        raise ValueError(f"STOP: {name} class coverage {sorted(observed)}; required IDs 0..4. "
                         "Review temporal boundaries; never fabricate rows or change thresholds.")


def predictors(frame: pd.DataFrame) -> pd.DataFrame:
    """Select the ordered allowlist; metadata and labels cannot enter a model."""
    return frame.loc[:, MODEL_FEATURES].astype(float)


def make_model(params: dict | None = None) -> xgb.XGBClassifier:
    fixed = {"objective": "multi:softprob", "num_class": 5,
             "eval_metric": "mlogloss", "tree_method": "hist", "device": "cpu",
             "random_state": SEED, "n_jobs": 4}
    if params:
        forbidden = set(params) - set(SEARCH_SPACE)
        if forbidden:
            raise ValueError(f"Cannot override fixed model contract: {sorted(forbidden)}")
    return xgb.XGBClassifier(**fixed, **(params or {}))


def fit_model(frame: pd.DataFrame, params: dict | None = None):
    require_class_coverage(frame, "training")
    model = make_model(params)
    model.fit(predictors(frame), frame.target_class_id.to_numpy(dtype=int))
    return model


def probabilities(model, frame: pd.DataFrame) -> np.ndarray:
    p = np.asarray(model.predict_proba(predictors(frame)), dtype=float)
    if p.shape != (len(frame), 5) or not np.isfinite(p).all() or (p < 0).any():
        raise ValueError("Invalid five-class probabilities")
    if not np.allclose(p.sum(axis=1), 1, atol=1e-5):
        raise ValueError("Probabilities do not sum to one")
    # XGBoost emits float32 softmax. Normalize after float64 conversion so sklearn
    # log_loss does not mistake harmless rounding for invalid probabilities.
    return p / p.sum(axis=1, keepdims=True)


def majority_probabilities(train: pd.DataFrame, frame: pd.DataFrame) -> np.ndarray:
    """Training class-prior probabilities; argmax is the training-majority class."""
    counts = train.target_class_id.value_counts().reindex(CLASS_IDS, fill_value=0).to_numpy(float)
    return np.tile(counts / counts.sum(), (len(frame), 1))


def persistence_probabilities(frame: pd.DataFrame) -> np.ndarray:
    ids = frame.CurrentTC.map(CLASS_TO_ID)
    if ids.isna().any():
        raise ValueError("Persistence requires an observed current category")
    return np.eye(5)[ids.to_numpy(dtype=int)]


def metrics(frame: pd.DataFrame, p: np.ndarray) -> dict:
    y = frame.target_class_id.to_numpy(dtype=int)
    pred = p.argmax(axis=1)
    return {
        "macro_f1": float(f1_score(y, pred, labels=CLASS_IDS, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "accuracy": float(accuracy_score(y, pred)),
        "log_loss": float(log_loss(y, p, labels=CLASS_IDS)),
        "multiclass_brier": float(np.mean(np.sum((p - np.eye(5)[y]) ** 2, axis=1))),
    }


def per_class_report(frame: pd.DataFrame, p: np.ndarray) -> pd.DataFrame:
    report = classification_report(frame.target_class_id.to_numpy(dtype=int), p.argmax(axis=1),
                                   labels=CLASS_IDS, target_names=CLASS_LABELS,
                                   zero_division=0, output_dict=True)
    return pd.DataFrame(report).T.loc[CLASS_LABELS].rename_axis("label")


def confusion(frame: pd.DataFrame, p: np.ndarray) -> pd.DataFrame:
    cm = confusion_matrix(frame.target_class_id.to_numpy(dtype=int), p.argmax(axis=1), labels=CLASS_IDS)
    return pd.DataFrame(cm, index=pd.Index(CLASS_LABELS, name="actual"), columns=CLASS_LABELS)


def reliability(frame: pd.DataFrame, p: np.ndarray, n_bins: int = 10) -> tuple[pd.DataFrame, float]:
    """Top-label reliability, fixed-width bins; descriptive, not calibration."""
    conf = p.max(axis=1)
    correct = p.argmax(axis=1) == frame.target_class_id.to_numpy(dtype=int)
    rows = []
    for i in range(n_bins):
        lo, hi = i / n_bins, (i + 1) / n_bins
        mask = (conf >= lo) & ((conf < hi) if i < n_bins - 1 else (conf <= hi + 1e-6))
        n = int(mask.sum())
        rows.append({"bin_low": lo, "bin_high": hi, "count": n,
                     "mean_confidence": float(conf[mask].mean()) if n else np.nan,
                     "accuracy": float(correct[mask].mean()) if n else np.nan})
    table = pd.DataFrame(rows)
    ece = float((table["count"] / len(frame) *
                 (table.mean_confidence - table.accuracy).abs().fillna(0)).sum())
    return table, ece


def gain_importance(model) -> dict[str, float]:
    gain = model.get_booster().get_score(importance_type="gain")
    total = sum(gain.values())
    return {f: float(gain.get(f, 0) / total) if total else 0.0 for f in MODEL_FEATURES}


def prediction_table(frame: pd.DataFrame, p: np.ndarray) -> pd.DataFrame:
    out = frame[["date", "token", "target_date", "CurrentTC", "target_class_id"]].copy()
    out["predicted_class_id"] = p.argmax(axis=1)
    out["predicted_label"] = np.asarray(CLASS_LABELS)[p.argmax(axis=1)]
    out["confidence"] = p.max(axis=1)
    for i in CLASS_IDS:
        out[f"probability_{i}"] = p[:, i]
    return out


def suggest_params(trial) -> dict:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 100, 500, step=50),
        "max_depth": trial.suggest_int("max_depth", 2, 6),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.20, log=True),
        "min_child_weight": trial.suggest_float("min_child_weight", 1, 20, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 20, log=True),
    }
