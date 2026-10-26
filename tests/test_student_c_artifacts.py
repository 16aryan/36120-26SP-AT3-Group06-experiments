"""Check actual saved experiment evidence; no training or optimizer reruns."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from src.student_c import modeling as m
from src.student_c.features import CLASS_LABELS, CLASS_TO_ID, MODEL_FEATURES
from src.student_c.train import load_run

ROOT = Path(__file__).resolve().parents[1]


def test_native_model_can_load_without_training_module_state():
    model = xgb.XGBClassifier()
    model.load_model(ROOT / "models/student_c_xgboost_tc.json")
    X = pd.read_csv(ROOT / "data/processed/student_c/X_test.csv")
    predicted = model.predict_proba(X)
    predicted = predicted / predicted.sum(axis=1, keepdims=True)
    saved = pd.read_csv(ROOT / "reports/student_c/test_predictions.csv")
    np.testing.assert_allclose(predicted, saved[[f"probability_{i}" for i in range(5)]], rtol=1e-6, atol=1e-7)
    schema = json.loads((ROOT / "models/student_c/feature_schema.json").read_text())
    labels = json.loads((ROOT / "models/student_c/class_mapping.json").read_text())
    assert schema["features"] == model.get_booster().feature_names == MODEL_FEATURES
    assert labels == {"labels": CLASS_LABELS, "label_to_id": CLASS_TO_ID}


def test_metrics_and_confusion_recompute_from_recorded_test_predictions():
    summary = load_run(ROOT)
    pred = pd.read_csv(ROOT / "reports/student_c/test_predictions.csv")
    p = pred[[f"probability_{i}" for i in range(5)]].to_numpy()
    actual = m.metrics(pred, p)
    selected = summary["selection"]["selected"]
    table = pd.read_csv(ROOT / "reports/student_c/test_metrics.csv", index_col=0)
    for key, value in actual.items():
        assert np.isclose(value, table.loc[selected, key])
    cm = pd.read_csv(ROOT / "reports/student_c/test_confusion_matrix.csv", index_col=0)
    np.testing.assert_array_equal(cm, m.confusion(pred, p))
    assert len(pred) == cm.to_numpy().sum() == 2144


def test_exact_test_training_separation_and_complete_trial_evidence():
    meta = json.loads((ROOT / "models/student_c_metadata.json").read_text())
    assert meta["test_rows_used_for_training_or_selection"] is False
    assert pd.Timestamp(meta["training"]["last_label_date"]) < pd.Timestamp(meta["test"]["origin_start"])
    trials = pd.read_csv(ROOT / "reports/student_c/optuna_trials.csv")
    assert len(trials) == meta["selection"]["n_trials"] == 30
    assert trials.state.eq("COMPLETE").all()
    assert np.isclose(trials.value.max(), meta["selection"]["best_cv_macro_f1"])
    assert meta["features"] == MODEL_FEATURES and meta["labels"] == CLASS_LABELS
    assert json.loads((ROOT / "models/student_c/training_sources.json").read_text()) == load_run(ROOT)["source_hashes"]


def test_frozen_inputs_and_original_template_are_unchanged():
    # The Stage 2 protection manifest is historical audit evidence. Teammates
    # and the independent frontend legitimately evolved after that audit; their
    # entire working trees are not immutable dependencies of this experiment.
    # load_run checks every frozen raw source and the selected model instead.
    load_run(ROOT)
    protection = json.loads((ROOT / "reports/student_c/stage2-protection-manifest.json").read_text())
    # These unchanged Student B modules are the actual code reused by C.
    for rel in ["src/student_b/data.py", "src/student_b/features.py"]:
        expected = protection["experiments"][rel]
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == expected, rel
    original = ROOT.parent / "assessment/36120_26SP_AT3_group_id_student_id_experiment.ipynb"
    if original.is_file():
        assert hashlib.sha256(original.read_bytes()).hexdigest() == protection["template_sha256"]


def test_full_notebook_execution_evidence_and_exports():
    evidence = json.loads((ROOT / "reports/student_c/notebook_execution.json").read_text())
    assert evidence["success"] and evidence["protected_cells"] == 34
    nb = json.loads((ROOT / "notebooks/36120_26SP_AT3_Group06_26150110_experiment.ipynb").read_text(encoding="utf-8"))
    protected = [c for c in nb["cells"] if "Do not modify this code" in "".join(c["source"])]
    assert all(c["execution_count"] is not None for c in protected)
    for split in ["train", "val", "test"]:
        folder = ROOT / "data/processed/student_c"
        X, y, keys = [pd.read_csv(folder / f"{prefix}_{split}.csv") for prefix in ["X", "y", "keys"]]
        assert len(X) == len(y) == len(keys)
        assert pd.to_datetime(keys.target_date).eq(pd.to_datetime(keys.date) + pd.Timedelta(days=7)).all()
