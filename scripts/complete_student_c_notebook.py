"""Populate editable Stage 2 cells while preserving official cell IDs and code.

This updates only Student C's existing working notebook. It never edits the
official template, teammate notebooks or any protected source cell.
"""

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if "--figures" in sys.argv:
    from src.student_c.preflight import prepare
    from src.student_c.plots import generate
    generate(ROOT, prepare(ROOT, save=False))
path = ROOT / "notebooks/36120_26SP_AT3_Group06_26150110_experiment.ipynb"
nb = json.loads(path.read_text(encoding="utf-8"))
manifest = json.loads((ROOT / "reports/student_c/template_manifest.json").read_text())
protected = {p["index"]: p["sha256"] for p in manifest["protected_cells"]}

def set_code(i, text):
    if i in protected:
        raise ValueError("Cannot edit protected source")
    nb["cells"][i]["source"] = ("# <Student to fill this section>\n" + text.strip() + "\n").splitlines(keepends=True)

set_code(10, '''
import sys, json, platform
from pathlib import Path
import numpy as np
import pandas as pd
import xgboost as xgb
from IPython.display import display, Image
PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from src.student_c import features as cf, modeling as cm
from src.student_c.preflight import prepare
from src.student_c.train import run as run_experiment, load_run, export_datasets
from src.student_c.plots import generate
REPORT = PROJECT_ROOT / "reports/student_c"
FIGURES = PROJECT_ROOT / "reports/figures/student_c"
RETRAIN = False  # True repeats the frozen 30-trial experiment, including final test scoring.
def show_figure(name):
    display(Image(filename=str(FIGURES / f"{name}.png")))
pd.DataFrame({"package": ["python", "pandas", "numpy", "xgboost"],
              "version": [platform.python_version(), pd.__version__, np.__version__, xgb.__version__]})
''')
set_code(20, '''
prepared = prepare(PROJECT_ROOT, save=False)  # fail-before-training gate
provided_raw, kraken_raw = prepared["raws"]
provided_panel, kraken_panel = prepared["panels"]
display(prepared["quality"])
''')
set_code(27, '''
target_name = cf.TARGET
splits = prepared["splits"]
train, val, test = (splits[k] for k in ["train", "val", "test"])
provided_ds = cf.get_supervised_dataset(provided_panel)
kraken_ds = cf.get_supervised_dataset(kraken_panel)
assert provided_panel.target_date.eq(provided_panel.date + pd.Timedelta(days=7)).all()
assert kraken_panel.target_date.eq(kraken_panel.date + pd.Timedelta(days=7)).all()
train[["token", "date", "MA5", "MA20", "Return20", "CurrentTC", "target_date", target_name]].head()
''')
set_code(29, '''
display(prepared["distributions"].query("partition in ['train','val','test']"))
display(prepared["distributions"].query("partition not in ['train','val','test']"))
show_figure("class_distribution")
show_figure("training_trend_score")
''')
set_code(34, '''
display(train.groupby("token")["MA5"].describe())
show_figure("training_predictors")
''')
set_code(52, '''
# Exploratory summaries use training labels only; arbitrary class IDs aren't regression outcomes.
train.groupby(target_name)[cf.MODEL_FEATURES].median().reindex(cf.CLASS_LABELS)
''')
set_code(57, '''
display(train[cf.MODEL_FEATURES].agg(["count", "min", "max"]))
# Official required predictors remain fixed. No holdout-driven feature selection.
train[cf.MODEL_FEATURES].corr(method="spearman")
''')
set_code(75, '''
display(prepared["quality"])
display(pd.read_csv(REPORT / "source_agreement.csv"))
show_figure("source_agreement")
''')
set_code(107, '''
assert train.target_date.max() < val.date.min()
assert val.target_date.max() < test.date.min()
for tr_idx, va_idx in prepared["folds"]:
    assert train.iloc[tr_idx].target_date.max() < train.iloc[va_idx].date.min()
display(prepared["partitions"])
show_figure("split_timeline")
''')
set_code(130, '''
data_final_path = str(PROJECT_ROOT / "data/processed/student_c")
Path(data_final_path).mkdir(parents=True, exist_ok=True)
X_train, y_train = train[features_list], train[target_name]
X_val, y_val = val[features_list], val[target_name]
X_test, y_test = test[features_list], test[target_name]
''')
# Previously blank editable cell verifies the protected save cell did not silently fail.
set_code(133, '''
for split_name in ["train", "val", "test"]:
    X = pd.read_csv(Path(data_final_path) / f"X_{split_name}.csv")
    y = pd.read_csv(Path(data_final_path) / f"y_{split_name}.csv")
    assert list(X.columns) == features_list and list(y.columns) == [target_name]
    assert len(X) == len(y) == len(splits[split_name])
    assert not X.isna().any().any() and not y.isna().any().any()
# Sidecars retain token/date identity discarded by the mandatory template X/y export.
export_datasets(splits, Path(data_final_path))
print("Verified all six protected-cell exports and three key sidecars.")
''')
set_code(138, '''
from xgboost import XGBClassifier
display(pd.Series(cm.make_model().get_params()).dropna().to_frame("fixed/default parameters"))
''')
set_code(142, '''
display(pd.Series(cm.SEARCH_SPACE, name="search space").to_frame())
if RETRAIN:
    run_experiment(n_trials=30)
    generate(PROJECT_ROOT, prepared)
run_summary = load_run(PROJECT_ROOT)  # verifies all raw source hashes and final model hash
selection = run_summary["selection"]
trials = pd.read_csv(REPORT / "optuna_trials.csv")
best_params = selection["optuna_best_params"]
display(trials[["number", "value", "state"]])
display(pd.Series(best_params, name="best CV hyperparameters").to_frame())
show_figure("optuna_history")
''')
set_code(146, '''
validation_table = pd.read_csv(REPORT / "validation_comparison.csv", index_col=0)
test_table = pd.read_csv(REPORT / "test_metrics.csv", index_col=0)
selected_name = selection["selected"]
metadata = json.loads((PROJECT_ROOT / "models/student_c_metadata.json").read_text())
model = XGBClassifier()
model.load_model(PROJECT_ROOT / "models/student_c_xgboost_tc.json")
assert model.get_booster().feature_names == features_list
display(validation_table)
display(pd.Series(metadata["training"], name="saved-model training provenance"))
print("Selected using validation only:", selected_name)
''')
set_code(148, '''
# Replay saved holdout results; do not retune after seeing these outcomes.
predictions = pd.read_csv(REPORT / "test_predictions.csv")
test_p = predictions[[f"probability_{i}" for i in range(5)]].to_numpy()
assert len(predictions) == len(test)
assert np.array_equal(predictions.target_class_id, test.target_class_id.to_numpy(dtype=int))
assert np.array_equal(predictions.token, test.token.to_numpy())
assert np.array_equal(pd.to_datetime(predictions.date), test.date)
computed_metrics = cm.metrics(test, test_p)
for metric, value in computed_metrics.items():
    assert np.isclose(value, test_table.loc[selected_name, metric])
display(test_table)
display(pd.read_csv(REPORT / "test_per_class.csv", index_col=0))
display(pd.read_csv(REPORT / "test_per_token.csv"))
show_figure("model_comparison")
show_figure("test_confusion_matrix")
show_figure("feature_importance")
show_figure("test_forecast_timeline")
''')
set_code(152, '''
confidence = json.loads((REPORT / "confidence_analysis.json").read_text())
bootstrap = json.loads((REPORT / "paired_block_bootstrap.json").read_text())
display(pd.Series(confidence, name="uncalibrated confidence diagnostics"))
display(pd.read_csv(REPORT / "test_reliability.csv"))
display(pd.read_csv(REPORT / "outage_diagnostics.csv"))
display(pd.Series(bootstrap))
show_figure("confidence_reliability")
actual_ids = predictions.target_class_id.to_numpy()
predicted_ids = predictions.predicted_class_id.to_numpy()
false_bullish = int(((predicted_ids >= 3) & (actual_ids <= 1)).sum())
false_bearish = int(((predicted_ids <= 1) & (actual_ids >= 3)).sum())
pd.Series({"upward forecast but downtrend realised": false_bullish,
           "downward forecast but uptrend realised": false_bearish})
''')
set_code(156, '''
selected_f1 = test_table.loc[selected_name, "macro_f1"]
baseline_f1 = test_table.loc[["Majority", "Persistence"], "macro_f1"].max()
experiment_outcome = ("Hypothesis Rejected" if selected_f1 <= baseline_f1 else
                      "Hypothesis Confirmed" if bootstrap["ci_low"] > 0 else
                      "Hypothesis Partially Confirmed")
''')

# Every conclusion below evaluates actual recorded values at notebook execution.
narratives = {
12: ('business_use_case_description', '''"Forecast the five-category cryptocurrency trend seven calendar days ahead using only MA5, MA20 and Return20 at the origin. This is a market-observation tool, not a university-student performance system or a promise of investment profit."'''),
14: ('business_objectives', '''"Hypothesis: the prescribed XGBoost classifier improves held-out macro-F1 over both majority and current-category persistence. Preserve all five brief categories, report class-specific errors and confidence reliability, and expose limitations before recommending any future deployment. Success is empirical, not assumed."'''),
16: ('stakeholders_expectations_explanations', '''"Investors and market observers need uncertainty and clear as-of dates; teammates need stable feature contracts; teaching staff need reproducible evidence. Wrong directional forecasts can cause poor timing and financial loss. Public OHLC data contain no individual demographic information, but this does not establish demographic fairness or exclude indirect effects on communities, including Indigenous peoples. Avoid unsupported cultural claims, document provenance and licensing responsibilities, and keep human oversight. AI assisted coding and documentation; the student remains responsible for understanding, checking and explaining the work."'''),
31: ('target_distribution_explanations', '''f"All five categories are present in every split and in both sides of all five CV folds. The training mix is {train[target_name].value_counts().reindex(cf.CLASS_LABELS).to_dict()}. Later periods have fewer extreme categories; macro-F1 weights them equally. Raw sample imbalance is moderate, so no synthetic observations or class weights are introduced. Support counts are shown above, and the five-class denominator is fixed in the objective."'''),
36: ('feature_1_insights', '''f"MA5 is the required Student B trailing five-close mean. Its training range is {train.MA5.min():.6g} to {train.MA5.max():.6g} USD. Large differences across tokens/time can make raw-price tree splits regime-dependent. Log scale is used only for the EDA display; the model receives raw values."'''),
40: ('feature_2_insights', '''f"MA20 is the required twenty-close mean; its training Spearman correlation with MA5 is {train.MA5.corr(train.MA20, method='spearman'):.4f}. This collinearity makes separate split-gain attribution unstable. No required feature is dropped; gain is not a causal contribution."'''),
45: ('feature_n_insights', '''f"Return20 is the required Student A fractional return. Training quantiles (1%, median, 99%) are {train.Return20.quantile([.01,.5,.99]).round(4).to_dict()}. It is scale-free but can be extreme in cryptocurrency history. No future returns or revised class thresholds are substituted."'''),
54: ('feature_selection_1_insights', '''"Class-conditional training medians describe differences without treating label IDs as a continuous outcome. The required MA5, MA20 and Return20 contract fixes production inputs; descriptive analysis does not silently remove a feature. No linear-only selection rule or target-leaking future score is used."'''),
59: ('feature_selection_2_insights', '''"Availability and training-only predictor correlation are examined separately. Correlated moving averages are retained because both are mandated and together express relative trend; Optuna feature subsampling explores regularization without changing the schema. Validation and test labels do not select new engineered inputs."'''),
66: ('feature_selection_explanations', '''"The ordered model schema is exactly MA5, MA20, Return20. CurrentTC, TrendScore, target dates/IDs, future labels and owned risk features are excluded. The current category is used only by the persistence benchmark."'''),
77: ('data_cleaning_2_explanations', '''f"The provided data contain {len(provided_raw):,} unique observed token-days, expanding to {len(provided_panel):,} calendar rows. The missing XLM interval contributes 332 inserted days and additional warm-up exclusions. No imputation bridges it. There are {len(provided_ds):,} supervised historical rows and {len(kraken_ds):,} supervised Kraken rows before temporal partitioning. Pre-2026 cross-source agreement is measured above; MRI agreement alone would not establish TC agreement."'''),
109: ('data_splitting_explanations', '''f"Training origins run {train.date.min().date()} to {train.date.max().date()}; validation {val.date.min().date()} to {val.date.max().date()}; test {test.date.min().date()} to {test.date.max().date()}. Future-label dates strictly precede each next origin period. Five expanding folds use unique dates with seven excluded origin dates and explicit label-date purging. All tokens on a date stay together. Final selected parameters are refitted on all labeled provided history (including the former train-validation embargo now inside training) before testing on Kraken. Test rows are never fit or used for selection."'''),
114: ('data_transformation_1_explanations', '''"IDs 0..4 have a fixed readable label mapping. They identify nominal classes, not regression distances. Every training and validation fold has all five categories; the gate would stop rather than fabricate observations if that changed. No class weights or oversampling are applied after reviewing support."'''),
119: ('data_transformation_2_explanations', '''"XGBoost hist trees use the raw three features with no scaler. MinMax scaling is not mandatory. Any later transformed-input experiment must be development-only and preserve required inputs; no such experiment was selected after seeing this test set."'''),
124: ('data_transformation_3_explanations', '''"Unknown future categories remain missing and are excluded from supervised fitting. Owned features are still available for later peer service use. Native NaN inference is tested and outage metrics are reported, but the clean-data model is not claimed to be trained for outages. API acquisition, fallback policies and dynamic-data freshness remain future work."'''),
134: ('performance_metrics_explanations', '''"Macro-F1 is the fixed Optuna objective across all five categories. Balanced accuracy, accuracy, per-class precision/recall/F1/support and confusion counts show complementary failure modes. Log loss and multiclass Brier score evaluate probability quality. Top-label ECE uses ten fixed-width bins. Confidence summaries are descriptive because overlapping horizons and co-moving assets invalidate IID-row assumptions. A paired 14-day block bootstrap retains same-day tokens. MAPE is unsuitable for arbitrary class IDs; AUROC is not used as the sole criterion."'''),
139: ('algorithm_selection_explanations', '''"The brief prescribes XGBoost Classifier. multi:softprob produces five probabilities; fixed seed 42, CPU hist trees and four threads control execution. Default and Optuna-tuned candidates are compared on the same validation origins. A model with poor benchmark performance is reported accurately instead of renamed LightXGBoost or given a different target."'''),
143: ('hyperparameters_selection_explanations', '''f"Thirty sequential TPE trials, seed 42, maximize unweighted mean macro-F1 across five purged expanding folds inside training. Search capacity (100-500 trees, depth 2-6), shrinkage, child Hessian mass, row/feature sampling and L1/L2 regularization. The ranges are shown above. Best mean CV macro-F1 is {selection['best_cv_macro_f1']:.6f}, with {selection['optuna_best_params']}. The final prescribed candidate is selected by validation macro-F1, with no test access. Thirty trials are the fixed initial budget; no extra trials are driven by test results."'''),
149: ('model_performance_explanations', '''f"Selected {selected_name}. Held-out macro-F1={test_table.loc[selected_name,'macro_f1']:.6f}, balanced accuracy={test_table.loc[selected_name,'balanced_accuracy']:.6f}, accuracy={test_table.loc[selected_name,'accuracy']:.6f}. Persistence macro-F1={test_table.loc['Persistence','macro_f1']:.6f}; majority={test_table.loc['Majority','macro_f1']:.6f}. These results describe 2026 Kraken data after historical-source training. Per-class and per-token tables above expose errors hidden by pooled accuracy. Gain importance is computed from the exact saved model. Raw MA price scale, regime changes and source shift limit generalization; no post-test retuning is performed."'''),
153: ('business_impacts_explanations', '''f"There are {false_bullish} upward forecasts when a downtrend category is realised and {false_bearish} downward forecasts when an upward category is realised. These are classification counts, not trading returns. Mean top-label confidence is {confidence['test_mean_confidence']:.4f} versus observed accuracy {confidence['test_accuracy']:.4f}; ECE is {confidence['test_ece_10_bins']:.4f}. Uncalibrated probabilities must not be presented as guaranteed success rates. Sparse bins and serial dependence limit reliability conclusions. Missing-peer diagnostics measure degradation rather than establish production robustness."'''),
158: ('experiment_results_explanations', '''f"{experiment_outcome}: the hypothesis is improvement over both baselines on macro-F1, not merely implementing XGBoost. Model minus persistence block interval is [{bootstrap['ci_low']:.4f}, {bootstrap['ci_high']:.4f}] and is descriptive. Preserve the current holdout; future changes need a new later test period or nested development evaluation. Candidate future work includes development-only scale-aware formulations, probability calibration using out-of-fold data, and explicit missing-peer training; no uplift is claimed. Source/model hashes, schema, label mapping, actual trials and metrics accompany the native JSON model. Current execution uses Python {platform.python_version()} against the required 3.12.13, a documented patch-version deviation. No FastAPI, Streamlit or deployment work is performed in Stage 2."'''),
}
for i, (name, expression) in narratives.items():
    set_code(i, f"{name} = {expression}")

nb["cells"][0]["source"] = [
    "# **Experiment Notebook**\n\n",
    "Malhar Bhavik Brahmbhatt — 26150110 — Group 06. Completed Stage 2 experiment.\n\n",
    "The original template remains unchanged. All 34 protected code cells, original cell IDs/types and section order are retained; seven conflicting AI-directed HTML comments were omitted.\n\n",
    "Default Run All replays actual hash-verified experiment artifacts, recomputes preparation and reported metrics, and verifies exports. It does not retune after seeing the test results. Set RETRAIN=True in the editable setup cell or use the documented CLI to reproduce the fixed 30-trial experiment.\n",
]
nb["metadata"]["student_c"].update(stage=2, training_status="completed; actual artifacts replayed by default")
for cell in nb["cells"]:
    if cell["cell_type"] == "code":
        cell["execution_count"] = None
        cell["outputs"] = []
for i, digest in protected.items():
    assert hashlib.sha256("".join(nb["cells"][i]["source"]).encode()).hexdigest() == digest
assert [c["metadata"]["id"] for c in nb["cells"]] == manifest["cell_ids"]
path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print("Updated editable Stage 2 cells; protected sources verified.")
