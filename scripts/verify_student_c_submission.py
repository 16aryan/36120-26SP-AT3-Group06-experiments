"""Verify frozen Student C submission inputs and results without fitting/tuning.

Run from the experiments root with the isolated Stage 2 environment.
Only reports/student_c/stage5a-evidence.json is written.
"""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import nbformat
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from src.student_c import modeling as m
from src.student_c.preflight import prepare
from src.student_c.train import load_run


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def forbidden(*args, **kwargs):
    raise RuntimeError("Submission verification must not train or tune")


def main():
    m.fit_model = forbidden
    xgb.XGBClassifier.fit = forbidden
    optuna.study.Study.optimize = forbidden
    summary = load_run(ROOT)
    prepared = prepare(ROOT, save=False)
    train, val, test = [prepared["splits"][s] for s in ["train", "val", "test"]]
    fit = prepared["provided_supervised"].loc[
        prepared["provided_supervised"].target_date.lt(pd.Timestamp("2026-01-01"))
    ]
    fit_keys = set(zip(fit.token, fit.date))
    assert fit_keys.isdisjoint(zip(test.token, test.date))
    assert fit.target_date.max() < test.date.min()
    assert len(fit) == summary["development_rows"] == 28541
    for tr, va in prepared["folds"]:
        assert train.iloc[tr].target_date.max() < train.iloc[va].date.min()
    trials = pd.read_csv(ROOT / "reports/student_c/optuna_trials.csv")
    assert len(trials) == 30 and trials.state.eq("COMPLETE").all()
    assert np.isclose(trials.value.max(), summary["selection"]["best_cv_macro_f1"])
    model = xgb.XGBClassifier()
    model.load_model(ROOT / "models/student_c_xgboost_tc.json")
    probabilities = m.probabilities(model, test)
    recorded = pd.read_csv(ROOT / "reports/student_c/test_predictions.csv")
    np.testing.assert_allclose(probabilities,
        recorded[[f"probability_{i}" for i in range(5)]], rtol=0, atol=1e-7)
    table = pd.read_csv(ROOT / "reports/student_c/test_metrics.csv", index_col=0)
    metrics = m.metrics(test, probabilities)
    for name, value in metrics.items():
        assert np.isclose(value, table.loc[summary["selection"]["selected"], name])
    nb = nbformat.read(ROOT / "notebooks/36120_26SP_AT3_Group06_26150110_experiment.ipynb", 4)
    nbformat.validate(nb)
    template = json.loads((ROOT / "reports/student_c/template_manifest.json").read_text())
    assert len(nb.cells) == template["cell_count"] == 162
    assert [c.cell_type for c in nb.cells] == template["cell_types"]
    assert [c.metadata["id"] for c in nb.cells] == template["cell_ids"]
    assert len(template["protected_cells"]) == 34
    for cell in template["protected_cells"]:
        actual = nb.cells[cell["index"]]
        assert hashlib.sha256(actual.source.encode()).hexdigest() == cell["sha256"]
        assert actual.execution_count is not None
    assert not any(o.output_type == "error" for c in nb.cells if c.cell_type == "code" for o in c.outputs)
    original = ROOT.parent / "assessment/36120_26SP_AT3_group_id_student_id_experiment.ipynb"
    if original.exists():
        assert digest(original) == template["template_sha256"]
    exports = {}
    for split, frame in prepared["splits"].items():
        folder = ROOT / "data/processed/student_c"
        X, y, keys = [pd.read_csv(folder / f"{prefix}_{split}.csv") for prefix in ["X", "y", "keys"]]
        pd.testing.assert_frame_equal(X, m.predictors(frame), check_exact=False, rtol=1e-12)
        assert y.iloc[:, 0].tolist() == frame["target_TC_t7"].tolist()
        assert keys.token.tolist() == frame.token.tolist()
        assert pd.to_datetime(keys.date).equals(frame.date)
        assert pd.to_datetime(keys.target_date).equals(frame.target_date)
        exports[split] = len(X)
    evidence = {
        "mode": "frozen-model verification; fitting and optimisation forbidden",
        "python": sys.version, "model_sha256": summary["model_sha256"],
        "source_files_verified": len(summary["source_hashes"]),
        "split_rows": exports, "final_fit_rows": len(fit),
        "test_keys_in_fit": 0, "purged_cv_folds": len(prepared["folds"]),
        "complete_optuna_trials": len(trials), "selected_metrics": metrics,
        "persistence_macro_f1": float(table.loc["Persistence", "macro_f1"]),
        "template_cells": len(nb.cells), "protected_cells": 34,
        "original_template_available": original.exists(),
        "notebook_stored_error_outputs": 0,
        "notebook_execution": json.loads((ROOT / "reports/student_c/notebook_execution.json").read_text()),
    }
    (ROOT / "reports/student_c/stage5a-evidence.json").write_text(
        json.dumps(evidence, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
