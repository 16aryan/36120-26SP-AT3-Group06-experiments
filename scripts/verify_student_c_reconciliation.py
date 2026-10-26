"""Verification only: reconstruct fit rows and evaluate frozen-model outages.

No fit, optimizer, artifact replacement, dataset export or notebook execution.
Run from experiments with .venv/Scripts/python.exe -X utf8.
"""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import optuna
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.student_c import modeling as m
from src.student_c.features import CLASS_LABELS, MODEL_FEATURES, TARGET, get_supervised_dataset
from src.student_c.preflight import prepare, sha256
from src.student_c.train import load_run

OUT = ROOT / "reports/student_c"


def forbidden(*args, **kwargs):
    raise RuntimeError("Fitting and optimization are forbidden during reconciliation")


def write_json(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def dataframe_hash(frame):
    return hashlib.sha256(frame.to_csv(index=False, float_format="%.17g", lineterminator="\n").encode()).hexdigest()


# Hard guards are local to this verification process; test processes are separate.
m.fit_model = forbidden
xgb.XGBClassifier.fit = forbidden
optuna.study.Study.optimize = forbidden
summary = load_run(ROOT)
model_path = ROOT / "models/student_c_xgboost_tc.json"
model_digest = sha256(model_path)
meta = json.loads((ROOT / "models/student_c_metadata.json").read_text())
prepared = prepare(ROOT, save=False)
train, val, test = [prepared["splits"][k] for k in ["train", "val", "test"]]
panel = prepared["panels"][0]
provided = prepared["provided_supervised"]
fit_mask = provided.target_date.lt(pd.Timestamp("2026-01-01"))
source_positions = np.flatnonzero(fit_mask)
fit = provided.loc[fit_mask].reset_index(drop=True)
assert np.array_equal(source_positions, np.arange(28541))

def keys(frame):
    return set(zip(frame.token, frame.date))

train_keys, val_keys, test_keys, fit_keys = [keys(f) for f in [train, val, test, fit]]
restored_keys = fit_keys - train_keys - val_keys
restored_mask = np.array([(t, d) in restored_keys for t, d in zip(fit.token, fit.date)])
assert len(restored_keys) == 56
assert not (train_keys & val_keys or fit_keys & test_keys)
assert fit.target_date.max() < test.date.min()
assert train.target_date.max() < val.date.min()
assert fit[MODEL_FEATURES].notna().all().all()
assert fit[TARGET].notna().all()
assert len(fit) == meta["training"]["rows"] == summary["development_rows"]
assert str(fit.date.min().date()) == meta["training"]["origin_start"]
assert str(fit.date.max().date()) == meta["training"]["origin_end"]
calendar_positions = panel.set_index(["token", "date"]).index.get_indexer(pd.MultiIndex.from_frame(fit[["token", "date"]]))
assert (calendar_positions >= 0).all()
manifest = fit[["token", "date", "target_date", "target_class_id"]].copy()
manifest.insert(0, "calendar_panel_position", calendar_positions)
manifest.insert(0, "provided_supervised_position", source_positions)
manifest.insert(0, "final_fit_position", np.arange(len(fit)))
manifest["original_partition"] = ["train" if (t, d) in train_keys else "validation" if (t, d) in val_keys else "restored_embargo"
                                  for t, d in zip(fit.token, fit.date)]
manifest.to_csv(OUT / "reconciliation_final_fit_indices.csv", index=False)

bad_x = ~np.isfinite(panel[MODEL_FEATURES]).all(axis=1)
bad_y = panel[TARGET].isna()
counts = {
    "provided_observed_token_days": len(prepared["raws"][0]),
    "provided_calendar_rows": len(panel),
    "inserted_calendar_rows": len(panel) - len(prepared["raws"][0]),
    "rows_missing_required_predictors": int(bad_x.sum()),
    "rows_missing_future_label": int(bad_y.sum()),
    "rows_missing_both": int((bad_x & bad_y).sum()),
    "excluded_calendar_rows_union": int((bad_x | bad_y).sum()),
    "provided_supervised_rows": len(provided),
    "train": len(train), "validation": len(val), "restored_embargo": int(restored_mask.sum()),
    "final_refit": len(fit), "kraken_observed": len(prepared["raws"][1]),
    "kraken_supervised": len(get_supervised_dataset(prepared["panels"][1])),
    "kraken_test": len(test),
    "restored_origin_start": str(fit.loc[restored_mask, "date"].min().date()),
    "restored_origin_end": str(fit.loc[restored_mask, "date"].max().date()),
    "final_fit_position_first": int(source_positions[0]), "final_fit_position_last": int(source_positions[-1]),
}
assert counts["provided_calendar_rows"] - counts["excluded_calendar_rows_union"] == len(fit)
assert len(train) + len(val) + counts["restored_embargo"] == len(fit)
assert counts["provided_calendar_rows"] - counts["inserted_calendar_rows"] == counts["provided_observed_token_days"]

cv = []
for k, (tr, va) in enumerate(prepared["folds"], 1):
    a, b = train.iloc[tr], train.iloc[va]
    assert not keys(a) & test_keys and not keys(b) & test_keys
    assert not keys(a) & val_keys and not keys(b) & val_keys
    assert a.target_date.max() < b.date.min()
    cv.append({"fold": k, "training_rows": len(a), "validation_rows": len(b),
               "last_training_label": str(a.target_date.max().date()),
               "first_validation_origin": str(b.date.min().date()),
               "test_key_intersections": len((keys(a) | keys(b)) & test_keys),
               "outer_validation_key_intersections": len((keys(a) | keys(b)) & val_keys),
               "train_positions_sha256": hashlib.sha256(tr.astype('<i8').tobytes()).hexdigest(),
               "validation_positions_sha256": hashlib.sha256(va.astype('<i8').tobytes()).hexdigest()})
pd.DataFrame(cv).to_csv(OUT / "reconciliation_cv_boundaries.csv", index=False)

model = xgb.XGBClassifier()
model.load_model(model_path)
assert model.get_booster().feature_names == MODEL_FEATURES == meta["features"]
assert list(model.classes_) == list(range(5))
assert model_digest == meta["model_sha256"] == summary["model_sha256"]
p = m.probabilities(model, test)
recorded = pd.read_csv(OUT / "test_predictions.csv", parse_dates=["date", "target_date"])
pd.testing.assert_frame_equal(test[["token", "date", "target_date"]].reset_index(drop=True),
                              recorded[["token", "date", "target_date"]], check_dtype=False)
assert np.array_equal(recorded.target_class_id.to_numpy(), test.target_class_id.to_numpy(dtype=int))
saved_p = recorded[[f"probability_{i}" for i in range(5)]].to_numpy()
max_probability_delta = float(np.abs(p - saved_p).max())
np.testing.assert_allclose(p, saved_p, rtol=0, atol=1e-7)
actual_metrics = m.metrics(test, p)
for key, value in actual_metrics.items():
    assert np.isclose(value, meta["test_metrics"][key], rtol=0, atol=1e-12)
    assert np.isclose(value, pd.read_csv(OUT / "test_metrics.csv", index_col=0).loc[summary["selection"]["selected"], key])
selection = json.loads((OUT / "model_selection.json").read_text())
validation_scores = pd.read_csv(OUT / "validation_comparison.csv", index_col=0)
assert validation_scores.loc[["XGBoost default", "XGBoost Optuna"], "macro_f1"].idxmax() == selection["selected"]
trials = pd.read_csv(OUT / "optuna_trials.csv")
assert len(trials) == 30 and trials.state.eq("COMPLETE").all()
assert np.isclose(trials.value.max(), selection["best_cv_macro_f1"])

outages = []
for name, columns in m.OUTAGES.items():
    masked = test.copy()
    masked[columns] = np.nan  # real missing values, not zero/mean/fabricated values
    probability = m.probabilities(model, masked)
    predicted = probability.argmax(axis=1)
    conf = probability.max(axis=1)
    reliability, ece = m.reliability(test, probability)
    available_count = masked[MODEL_FEATURES].notna().sum(axis=1)
    valid = np.isfinite(probability).all(axis=1) & np.isclose(probability.sum(axis=1), 1, atol=1e-6)
    row = {"scenario": name, "rows": len(test), "available_predictors_per_row": int(available_count.iloc[0]),
           "feature_coverage_percent": float(available_count.sum() / (len(test) * 3) * 100),
           "prediction_coverage_percent": float(valid.mean() * 100),
           "valid_probability_rows": int(valid.sum()),
           "macro_f1": m.metrics(test, probability)["macro_f1"],
           "accuracy": m.metrics(test, probability)["accuracy"],
           "mean_confidence": float(conf.mean()), "min_confidence": float(conf.min()),
           "max_confidence": float(conf.max()), "ece_10_bins": ece,
           "unique_predicted_classes": int(len(np.unique(predicted))),
           "unique_probability_vectors_rounded_10dp": int(len(np.unique(np.round(probability, 10), axis=0)))}
    for i, label in enumerate(CLASS_LABELS):
        row[f"predicted_count_{i}"] = int((predicted == i).sum())
    outages.append(row)
pd.DataFrame(outages).to_csv(OUT / "reconciliation_missing_features.csv", index=False)
assert sha256(model_path) == model_digest
write_json("reconciliation_evidence.json", {
    "mode": "verification only; fit and optimization methods guarded against execution",
    "counts": counts, "final_fit_manifest_sha256": sha256(OUT / "reconciliation_final_fit_indices.csv"),
    "fit_predictor_matrix_sha256": dataframe_hash(fit[MODEL_FEATURES]),
    "fit_labels_sha256": dataframe_hash(fit[["target_class_id"]]),
    "model_sha256": model_digest, "model_unchanged": True,
    "recorded_probability_max_absolute_delta": max_probability_delta,
    "recomputed_test_metrics": actual_metrics,
    "test_keys_in_final_fit": len(fit_keys & test_keys),
    "last_fit_label_date": str(fit.target_date.max().date()),
    "first_test_origin_date": str(test.date.min().date()),
    "fit_lineage_evidence_limit": "Exact fit indices reconstructed from hashed inputs and the recorded pipeline filter. The original run did not persist a fit-row manifest, and native XGBoost JSON does not store row identities; no retrospective assertion of an embedded index audit trail is made.",
    "test_label_access": "Test labels were inspected for the explicitly requested preflight class-coverage audit and for scoring; they were not inputs to fitting, the Optuna objective, or validation candidate ranking.",
})
print(json.dumps(counts, indent=2))
print(pd.DataFrame(outages).to_string(index=False))
print("Model hash unchanged; metrics and all recorded test probabilities reproduced.")
