"""Reproduce the frozen Student C experiment: preflight, CV, selection, test.

Run ``python -X utf8 -m src.student_c.train --trials 30`` from experiments.
No API calls, refreshes, peer code edits or test-based hyperparameter decisions.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import time
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import xgboost as xgb

from . import modeling as m
from .features import CLASS_LABELS, CLASS_TO_ID, HORIZON, MODEL_FEATURES, OWNED_FEATURES, TARGET
from .preflight import prepare, sha256

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "reports/student_c"
MODEL_PATH = ROOT / "models/student_c_xgboost_tc.json"
METADATA_PATH = ROOT / "models/student_c_metadata.json"


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run_study(train: pd.DataFrame, folds, n_trials: int = 30, output_dir: Path | None = None):
    """The signature accepts training data only, never holdout or validation."""
    if n_trials < 1:
        raise ValueError("Positive trial budget required")
    for k, (tr, va) in enumerate(folds, 1):
        m.require_class_coverage(train.iloc[tr], f"fold{k}_train")
        m.require_class_coverage(train.iloc[va], f"fold{k}_val")
        if train.iloc[tr].target_date.max() >= train.iloc[va].date.min():
            raise ValueError("CV label overlap")

    def objective(trial):
        params = m.suggest_params(trial)
        scores = []
        for tr, va in folds:
            model = m.fit_model(train.iloc[tr], params)
            p = m.probabilities(model, train.iloc[va])
            scores.append(m.metrics(train.iloc[va], p)["macro_f1"])
        trial.set_user_attr("fold_macro_f1", scores)
        return float(np.mean(scores))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=m.SEED))

    def progress(study, trial):
        if output_dir is not None:
            study.trials_dataframe().to_csv(output_dir / "optuna_trials.csv", index=False)
        print(f"trial {trial.number + 1}/{n_trials}: CV macro-F1={trial.value:.6f}; "
              f"best={study.best_value:.6f}", flush=True)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study.optimize(objective, n_trials=n_trials, n_jobs=1, callbacks=[progress])
    return study


def export_datasets(splits: dict, output: Path):
    output.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name, frame in splits.items():
        frame[MODEL_FEATURES].to_csv(output / f"X_{name}.csv", index=False)
        frame[TARGET].to_csv(output / f"y_{name}.csv", index=False)
        frame[["token", "date", "target_date", "CurrentTC", "target_class_id"]].to_csv(
            output / f"keys_{name}.csv", index=False)
        X, y = pd.read_csv(output / f"X_{name}.csv"), pd.read_csv(output / f"y_{name}.csv")
        if list(X.columns) != MODEL_FEATURES or list(y.columns) != [TARGET] or len(X) != len(y):
            raise ValueError("Export schema mismatch")
        if len(X) != len(frame) or X.isna().any().any() or y.isna().any().any():
            raise ValueError("Missing/truncated export")
        manifest[name] = {"rows": len(frame), "origin_start": str(frame.date.min().date()),
                          "origin_end": str(frame.date.max().date()),
                          "last_target_date": str(frame.target_date.max().date())}
    write_json(output / "split_manifest.json", manifest)


def baseline_cv(train, folds) -> pd.DataFrame:
    rows = []
    for k, (tr, va) in enumerate(folds, 1):
        a, b = train.iloc[tr], train.iloc[va]
        for name, p in [("Majority", m.majority_probabilities(a, b)),
                        ("Persistence", m.persistence_probabilities(b))]:
            rows.append({"fold": k, "model": name, **m.metrics(b, p)})
    return pd.DataFrame(rows)


def diagnostic_outages(model, frame, partition):
    rows = []
    for name, cols in m.OUTAGES.items():
        masked = frame.copy()
        masked[cols] = np.nan
        rows.append({"partition": partition, "scenario": name,
                     **m.metrics(frame, m.probabilities(model, masked))})
    return rows


def paired_block_interval(frame, model_p, persistence_p, n_boot=500, block_days=14):
    """Descriptive paired moving-day-block interval; keeps same-day tokens together."""
    days = np.sort(frame.date.unique())
    if len(days) < block_days:
        raise ValueError("Not enough dates for block bootstrap")
    idx_by_day = [np.flatnonzero(frame.date.eq(day)) for day in days]
    rng = np.random.default_rng(m.SEED)
    delta = []
    for _ in range(n_boot):
        starts = rng.integers(0, len(days) - block_days + 1,
                              size=int(np.ceil(len(days) / block_days)))
        sampled = (starts[:, None] + np.arange(block_days)).ravel()[:len(days)]
        idx = np.concatenate([idx_by_day[i] for i in sampled])
        f = frame.iloc[idx]
        delta.append(m.metrics(f, model_p[idx])["macro_f1"] -
                     m.metrics(f, persistence_p[idx])["macro_f1"])
    return {"metric": "model minus persistence macro_f1", "block_days": block_days,
            "replicates": n_boot, "ci_low": float(np.quantile(delta, .025)),
            "ci_high": float(np.quantile(delta, .975)),
            "interpretation": "Descriptive 95% percentile interval; not an IID significance test"}


def run(n_trials: int = 30) -> dict:
    start = time.monotonic()
    prepared = prepare(ROOT, save=True)  # mandatory fail-before-fit gate
    splits, folds = prepared["splits"], prepared["folds"]
    train, val, test = (splits[k] for k in ["train", "val", "test"])
    print("Preflight passed: fixed five-class mapping, exact date labels, purged folds.", flush=True)
    baseline_cv(train, folds).to_csv(REPORT / "baseline_cv.csv", index=False)
    export_datasets(splits, ROOT / "data/processed/student_c")

    study = run_study(train, folds, n_trials=n_trials, output_dir=REPORT)
    optuna_params = study.best_params
    candidates = {"XGBoost default": m.fit_model(train),
                  "XGBoost Optuna": m.fit_model(train, optuna_params)}
    val_rows = [
        {"model": "Majority", **m.metrics(val, m.majority_probabilities(train, val))},
        {"model": "Persistence", **m.metrics(val, m.persistence_probabilities(val))},
    ]
    val_probabilities = {}
    for name, model in candidates.items():
        val_probabilities[name] = m.probabilities(model, val)
        val_rows.append({"model": name, **m.metrics(val, val_probabilities[name])})
    validation = pd.DataFrame(val_rows).set_index("model")
    validation.to_csv(REPORT / "validation_comparison.csv")
    # Selection is frozen here, before any test probabilities are computed.
    selected = max(candidates, key=lambda name: validation.loc[name, "macro_f1"])
    params = optuna_params if selected == "XGBoost Optuna" else {}
    selection = {"selected": selected, "criterion": "highest validation macro_f1 among prescribed XGBoost candidates; ties prefer default",
                 "selected_params": params, "optuna_best_params": optuna_params,
                 "best_cv_macro_f1": study.best_value, "n_trials": len(study.trials),
                 "seed": m.SEED, "search_space": m.SEARCH_SPACE}
    write_json(REPORT / "model_selection.json", selection)
    development = prepared["provided_supervised"]
    development = development.loc[development.target_date.lt(pd.Timestamp("2026-01-01"))].reset_index(drop=True)
    if development.target_date.max() >= test.date.min():
        raise ValueError("Final development labels overlap test")
    final = m.fit_model(development, params)
    final_p = m.probabilities(final, test)
    base_p = {"Majority": m.majority_probabilities(development, test),
              "Persistence": m.persistence_probabilities(test)}
    test_rows = [{"model": name, **m.metrics(test, p)} for name, p in base_p.items()]
    test_rows.append({"model": selected, **m.metrics(test, final_p)})
    pd.DataFrame(test_rows).set_index("model").to_csv(REPORT / "test_metrics.csv")
    m.per_class_report(test, final_p).to_csv(REPORT / "test_per_class.csv")
    m.confusion(test, final_p).to_csv(REPORT / "test_confusion_matrix.csv")
    m.prediction_table(test, final_p).to_csv(REPORT / "test_predictions.csv", index=False)
    for name, p in base_p.items():
        m.prediction_table(test, p).to_csv(REPORT / f"test_predictions_{name.lower()}.csv", index=False)
    selected_val_p = val_probabilities[selected]
    m.prediction_table(val, selected_val_p).to_csv(REPORT / "validation_predictions.csv", index=False)
    reliability, ece = m.reliability(test, final_p)
    val_reliability, val_ece = m.reliability(val, selected_val_p)
    reliability.to_csv(REPORT / "test_reliability.csv", index=False)
    val_reliability.to_csv(REPORT / "validation_reliability.csv", index=False)
    confidence = {"test_ece_10_bins": ece, "validation_ece_10_bins": val_ece,
                  "test_mean_confidence": float(final_p.max(axis=1).mean()),
                  "test_accuracy": m.metrics(test, final_p)["accuracy"],
                  "calibrated": False,
                  "method": "Raw predicted-class probability; fixed-width top-label reliability bins. No post-hoc calibration or threshold changes.",
                  "limitation": "Overlapping targets and co-moving tokens make row-level IID confidence intervals inappropriate; bin counts are descriptive."}
    write_json(REPORT / "confidence_analysis.json", confidence)
    per_token = []
    for token in sorted(test.token.unique()):
        mask = test.token.eq(token).to_numpy()
        per_token.append({"token": token, "rows": int(mask.sum()), **m.metrics(test.loc[mask], final_p[mask])})
    pd.DataFrame(per_token).to_csv(REPORT / "test_per_token.csv", index=False)
    outages = diagnostic_outages(candidates[selected], val, "validation")
    outages += diagnostic_outages(final, test, "test")
    pd.DataFrame(outages).to_csv(REPORT / "outage_diagnostics.csv", index=False)
    # Diagnostics below cannot feed back into params, model choice or calibration.
    write_json(REPORT / "paired_block_bootstrap.json", paired_block_interval(test, final_p, base_p["Persistence"]))
    importance = m.gain_importance(final)
    pd.Series(importance, name="normalized_gain").rename_axis("feature").to_csv(REPORT / "feature_importance.csv")
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    final.save_model(MODEL_PATH)
    restored = xgb.XGBClassifier()
    restored.load_model(MODEL_PATH)
    np.testing.assert_allclose(m.probabilities(restored, test), final_p, rtol=0, atol=1e-7)
    schema = {"features": MODEL_FEATURES, "dtype": "float64", "order_required": True,
              "units": {"MA5": "USD", "MA20": "USD", "Return20": "fraction"},
              "feature_owners": {"MA5": "Student B", "MA20": "Student B", "Return20": "Student A"},
              "missing_value": "NaN; native routing, outage behavior measured separately"}
    write_json(ROOT / "models/student_c/feature_schema.json", schema)
    write_json(ROOT / "models/student_c/class_mapping.json", {"labels": CLASS_LABELS, "label_to_id": CLASS_TO_ID})
    write_json(ROOT / "models/student_c/training_sources.json", prepared["source_hashes"])
    versions = {p: importlib.metadata.version(p) for p in
                ["numpy", "pandas", "scikit-learn", "xgboost", "optuna", "joblib"]}
    versions["python"] = platform.python_version()
    metadata = {
        "student": {"name": "Malhar Bhavik Brahmbhatt", "id": "26150110", "group": "06"},
        "target": "Trend Category at t+7", "target_formula": "0.7*(MA5/MA20-1)+0.3*Return20 at target_date",
        "class_intervals": ["score < -0.10", "-0.10 <= score < -0.02", "-0.02 <= score <= 0.02",
                            "0.02 < score <= 0.10", "score > 0.10"],
        "forecast_horizon": HORIZON, "algorithm": "XGBoost Classifier", "objective": "multi:softprob",
        "features": MODEL_FEATURES, "owned_features": OWNED_FEATURES, "labels": CLASS_LABELS,
        "label_to_id": CLASS_TO_ID, "feature_importance": importance,
        "feature_importance_type": "normalized average split gain; correlated MA5/MA20 can share importance",
        "selection": selection, "test_metrics": m.metrics(test, final_p), "confidence": confidence,
        "training": {"source": "course-provided CoinMarketCap history; no Kraken test rows in fit",
                     "rows": len(development), "origin_start": str(development.date.min().date()),
                     "origin_end": str(development.date.max().date()),
                     "last_label_date": str(development.target_date.max().date())},
        "test": {"source": "committed Kraken public API snapshot", "rows": len(test),
                 "origin_start": str(test.date.min().date()), "origin_end": str(test.date.max().date())},
        "source_hashes_file": "student_c/training_sources.json (relative to models directory)",
        "data_assumptions": {"GR_window": "20 trailing days; unspecified in brief", "volatility_ddof": 1,
                             "as_of": "after UTC daily candle closes; no unfinished candles"},
        "production_requirement": "Future service must retrieve fresh public API data and peer features; no API implemented in Stage 2",
        "library_versions": versions, "required_python": "3.12.13",
        "runtime_deviation": "Experiment executed on available Python 3.12.14, not exact 3.12.13",
        "model_sha256": sha256(MODEL_PATH), "test_rows_used_for_training_or_selection": False,
    }
    write_json(METADATA_PATH, metadata)
    write_json(REPORT / "stage2_run.json", {"stage": 2, "selection": selection,
               "source_hashes": prepared["source_hashes"], "model_sha256": sha256(MODEL_PATH),
               "validation": validation.reset_index().to_dict(orient="records"), "test": test_rows,
               "confidence": confidence, "importance": importance,
               "development_rows": len(development), "elapsed_seconds": time.monotonic() - start,
               "versions": versions})
    print(json.dumps({"selected": selected, "test": test_rows, "confidence": confidence}, indent=2), flush=True)
    return metadata


def load_run(root: Path = ROOT) -> dict:
    """Replay guard: reject stale results if raw sources or model have changed."""
    summary = json.loads((root / "reports/student_c/stage2_run.json").read_text())
    for relative, digest in summary["source_hashes"].items():
        if sha256(root / relative) != digest:
            raise ValueError(f"Stale experiment source: {relative}; rerun training")
    if sha256(root / "models/student_c_xgboost_tc.json") != summary["model_sha256"]:
        raise ValueError("Model artifact does not match recorded experiment")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    if args.preflight_only:
        prepared = prepare(ROOT)
        print(prepared["partitions"].to_string(index=False))
    else:
        run(args.trials)


if __name__ == "__main__":
    main()
