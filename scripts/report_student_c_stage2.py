"""Generate the Stage 2 report and inventory from actual saved evidence."""

import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import xml.etree.ElementTree as ET

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/student_c"


def table(df):
    def fmt(x):
        if isinstance(x, float):
            return f"{x:.6f}"
        return str(x).replace("|", "/").replace("\n", " ")
    return "\n".join(["| " + " | ".join(map(str, df.columns)) + " |",
                       "| " + " | ".join(["---"] * len(df.columns)) + " |"] +
                      ["| " + " | ".join(fmt(v) for v in row) + " |"
                       for row in df.itertuples(index=False, name=None)])


def read(name):
    return pd.read_csv(OUT / name)


run = json.loads((OUT / "stage2_run.json").read_text())
selection = run["selection"]
confidence = run["confidence"]
bootstrap = json.loads((OUT / "paired_block_bootstrap.json").read_text())
execution = json.loads((OUT / "notebook_execution.json").read_text())
suite = ET.parse(OUT / "stage2-test-results.xml").getroot().find("testsuite")
class_rows = []
dist = read("preflight_class_distribution.csv")
for partition in dist.partition.drop_duplicates():
    sub = dist[dist.partition.eq(partition)].sort_values("class_id")
    class_rows.append({"partition": partition, **{
        row.label: f"{int(row.count):,} ({row.percent:.2f}%)" for row in sub.itertuples()}})
environment = ["# Actual Stage 2 execution environment; required Python is 3.12.13.",
               "# Executed Python: " + platform.python_version()]
environment += [f"{d.metadata['Name']}=={d.version}" for d in
                sorted(importlib.metadata.distributions(), key=lambda d: d.metadata["Name"].lower())]
(OUT / "stage2-environment-lock.txt").write_text("\n".join(environment) + "\n", encoding="utf-8")

stage1 = {
    "src/student_c/__init__.py", "src/student_c/features.py", "src/student_c/data.py",
    "tests/test_student_c_features.py", "tests/test_student_c_data.py", "tests/test_student_c_notebook.py",
    "notebooks/36120_26SP_AT3_Group06_26150110_experiment.ipynb", "requirements-student-c-stage1.txt",
    *["reports/student_c/" + n for n in ["STAGE1.md", "template_manifest.json", "validation_environment.txt",
                                         "stage1-test-results.xml", "stage1-default-encoding-test-results.xml"]],
}
modified = {"src/student_c/features.py", "src/student_c/data.py", "tests/test_student_c_notebook.py",
            "notebooks/36120_26SP_AT3_Group06_26150110_experiment.ipynb"}
paths = subprocess.check_output(["git", "--no-optional-locks", "ls-files", "--others", "--exclude-standard"],
                                cwd=ROOT, text=True).splitlines()
paths += ["reports/student_c/STAGE2.md", "reports/student_c/stage2_file_inventory.csv"]
inventory = []
for rel in sorted(set(paths)):
    if rel in stage1 and rel not in modified:
        continue
    inventory.append({"path": rel, "stage2_action": "modified Student C Stage 1 file" if rel in modified else "created"})
pd.DataFrame(inventory).to_csv(OUT / "stage2_file_inventory.csv", index=False)

body = f'''# Student C Stage 2: actual experiment report

Malhar Bhavik Brahmbhatt — 26150110 — Group 06 — UTS 36120 AT3.
Branch: `feature/student-c-experiments`. No commit, push, merge, FastAPI,
Streamlit change or deployment is part of this stage.

## Result and decision

The prescribed {selection['selected']} was selected on validation, but its
held-out macro-F1 is below current-category persistence. The hypothesis that it
improves macro-F1 over both naive baselines is rejected. Retain these results
and the unchanged problem definition; do not present the model as superior to
persistence or as validated investment advice. No post-test optimization occurred.

## Sources, data quality and leakage checks

Historical training/development uses the course-provided CoinMarketCap exports:
28,784 unique token-days, 2014-11-27 through 2025-12-31, expanded to 29,116 daily
calendar rows and reduced to 28,541 supervised rows. The committed Kraken public
OHLC snapshot contains 5,760 observations, eight tokens x 720 days, from
2024-10-20 through 2026-10-09; it yields 5,544 supervised rows before the test cut.
Raw file SHA-256 values are in `source_hashes.json`, also packaged with the model.

Six empty pre-launch placeholders and 1,148 duplicate boundary observations are
handled by the existing B loader. The earlier audit found agreement in retained
OHLCV values among duplicates. XLM has 332 absent days between 2022-12-30 and
2023-11-28. Missing days are inserted, never filled; gap-affected predictor/target
windows are excluded. `preflight_data_quality.csv` records per-token missingness,
coverage and effective sample sizes. Every supplied positive OHLC row passed C's
validation of finite prices and consistent ranges. Warm-up/unobserved future
labels are excluded rather than imputed. A/B raw files were not refreshed.

The three and only predictors are MA5, MA20 and Return20 at t. Target TC is
looked up at exactly t+7 within each token before dropping missing rows. Tests
perturb future prices, compare isolated tokens and verify exact threshold floats.
Whole calendar dates are assigned together. Both partition and fold training
labels strictly precede their evaluation origins. The final refit restores the
former train-validation embargo, now internal to training, and uses 28,541
historical rows with last label date 2025-12-31. It never uses Kraken test rows.

Count reconciliation: 23,653 train + 4,832 validation = 28,485 development
selection rows, not the full final-fit dataset. The other 56 rows are eight
tokens on the seven excluded origins 2024-04-23 through 2024-04-29. They are
restored only after selection, giving 28,541 final-fit rows. The 2,144 Kraken
test rows are a separate source/period and are not added to this total.
The 29,116 calendar rows exclude 575 rows missing predictors or future labels
(512 predictor-missing + 512 label-missing - 449 missing both), leaving 28,541.
See `RECONCILIATION.md` and `reconciliation_final_fit_indices.csv` for the
reconstructed final-fit positions, source keys, inference-only verification and
the limitation that the original model does not retain training-row identities.

Historical CSV use supports reproducible experimentation. The snapshot itself
was retrieved from Kraken's public `/0/public/OHLC` API, interval 1440; it is
not a live feed. The eventual service must dynamically retrieve fresh closed
daily candles and peer features. No production data retrieval is implemented
here. Pre-2026 current-category source agreement is recorded in
`source_agreement.csv`; it is high but does not prove identical future data
distributions, exchange coverage or real-time service availability.

## Chronological periods and five-class coverage

Dates below are feature origin dates; `last_target` is the last future label date.
All five classes exist on each side of every proposed fold, so optimization is
feasible. The fixed ID order remains Strong Downtrend, Downtrend, Sideways,
Uptrend, Strong Uptrend, with the exact brief thresholds. In particular -0.10
is Downtrend, -0.02 and +0.02 are Sideways, and +0.10 is Uptrend.

{table(read('preflight_partitions.csv'))}

Counts and percentages in every split and fold:

{table(pd.DataFrame(class_rows))}

## Baselines, search and validation selection

Majority predicts the most common class in the relevant training period; its
probabilities are training class priors. Persistence predicts CurrentTC(t) at
t+7 and has deterministic one-hot probabilities. Their classification decisions
are meaningful baselines, but persistence's one-hot confidence is intentionally
not a calibrated probability forecast; its large log loss reflects that.

No weights or synthetic samples are used: train class shares are moderate, and
macro-F1 explicitly weights all five classes. TPE uses seed 42, sequential trials,
five expanding training folds and fixed macro-F1 across IDs 0..4. Fixed XGBoost
settings: CPU hist trees, four threads, `multi:softprob`, `num_class=5`,
`eval_metric=mlogloss`. No scaler, test-derived statistic or early stopping against
test data is used. No pruned trials or budget extension are mixed into the result.

{table(pd.DataFrame([{'parameter': k, 'space / rationale': v} for k,v in selection['search_space'].items()]))}

Completed trials: {selection['n_trials']}; best mean CV macro-F1:
{selection['best_cv_macro_f1']:.6f}. Best CV hyperparameters:

```json
{json.dumps(selection['optuna_best_params'], indent=2)}
```

The best trial is chosen by CV, then default and tuned prescribed classifiers
are compared on validation; final choice is validation macro-F1 (ties prefer
default). Baselines are not silently substituted for the assigned algorithm.

{table(read('validation_comparison.csv'))}

## Held-out evaluation

After freezing selection, the selected model is refit on all labeled historical
development rows. The saved native JSON is that exact evaluated model, not a
later refit including the holdout. Test origins are 2026-01-08 to 2026-10-02;
future truth extends through 2026-10-09. Notebook replay verifies saved results
rather than adapting the model to these outcomes.

{table(read('test_metrics.csv'))}

{table(read('test_per_class.csv'))}

Confusion matrix: actual rows and predicted columns, fixed class order.

{table(read('test_confusion_matrix.csv'))}

Sideways recall is only 45/596 (7.55%); most Sideways rows are classified as
Downtrend or Uptrend. This is a material weakness hidden by pooled accuracy.
The model also confuses adjacent strong/ordinary trends. Persistence benefits
from temporal stability and partly observed future moving-average windows;
that is legitimate forecasting structure, not a reason to discard the baseline.

Paired 14-day moving-date-block bootstrap (500 replicates, seed 42), keeping
same-day tokens together: model minus persistence macro-F1 interval
[{bootstrap['ci_low']:.6f}, {bootstrap['ci_high']:.6f}]. This is a descriptive 95%
percentile interval, not an IID significance test or a guarantee about other regimes.

## Feature importance and confidence

{table(read('feature_importance.csv'))}

Gain importance is not causal attribution, and correlated MA5/MA20 can share
credit. Raw USD averages differ drastically across tokens and years, making
price-scale and regime dependence plausible limitations. No new ratio predictor
or changed target was introduced after viewing test results.

Raw top-label mean confidence is {confidence['test_mean_confidence']:.6f}, versus
accuracy {confidence['test_accuracy']:.6f}; ten-bin top-label ECE is
{confidence['test_ece_10_bins']:.6f}. No probability calibration was fitted.
The model is mildly underconfident on average. Bins above 0.6 contain only
21 rows in total; no broad high-confidence reliability claim is justified.
Overlapping windows and co-moving assets further reduce effective independent
sample size. Log loss and multiclass Brier scores are in the metrics table.

{table(read('test_reliability.csv').dropna())}

Outage results are diagnostics after selection, not a new optimization objective:

{table(read('outage_diagnostics.csv'))}

When Return20 is absent, test macro-F1 falls to 0.028905. Native NaN routing
provides computable probabilities but does not establish useful fallback
performance. Do not claim production robustness. Explicit outage training or a
documented fallback design would need development-only work and a fresh later
holdout if the current test informed those changes.

## Business, ethical and privacy implications

Do not use this model alone to trigger trades or report classification metrics
as profitable trading performance. Users could mistake a weak directional class
or an uncalibrated probability for a reliable opportunity. Display as-of date,
source, horizon, uncertainty and degradation clearly in future UI/API work.
For stakeholders, honest benchmarking and service transparency matter more
than showing the assigned algorithm always wins. The model currently provides
no evidence of improvement over the simpler persistence decision rule.

Public aggregated OHLC data contain no individual student/demographic records.
This does not establish group fairness or eliminate indirect financial harm.
Consider accessibility, exclusion of people with limited financial literacy,
and possible community impacts, including Indigenous peoples, without inventing
demographic or cultural analyses unsupported by the dataset. Keep source and
licensing documentation and stakeholder consultation appropriate to future use.
AI assisted coding/documentation; Malhar remains responsible for understanding,
validation and explaining every submitted claim and artifact. No meeting minutes
or collaboration history are fabricated.

## Portable artifacts and notebook execution

- `models/student_c_xgboost_tc.json`: native XGBoost model, no experiment imports needed.
- `models/student_c_metadata.json`: task, intervals, ordered predictors, labels,
  hyperparameters, actual metrics, importance, training span and runtime versions.
- `models/student_c/feature_schema.json`, `class_mapping.json`,
  `training_sources.json`, `README.md`: service packaging and provenance.
- `data/processed/student_c/`: six X/y CSVs, three key sidecars, split manifest.
- `reports/student_c/`: preflight, trials, selection, metrics, probabilities,
  class/token reports, reliability, outages, source hashes, execution and tests.
- `reports/figures/student_c/`: eleven actual figures, including confusion,
  importance, reliability, source agreement and forecast timelines.

Notebook clean-kernel execution success: {execution['success']}. Executed
non-empty code cells: {execution.get('executed_code_cells')}; protected sources:
34, all unchanged and executed; stored error outputs: {execution.get('stored_error_outputs')}.
Mode is actual artifact replay with raw/model hash checks, recomputed preparation
and metrics, and verified six CSV exports. `RETRAIN=True` or the CLI repeats
the fixed study. The final outcome cell reports Hypothesis Rejected. Empty
official template code cells remain blank. The original template is unchanged.

Actual environment uses Python {platform.python_version()}, not required 3.12.13.
Exact 3.12.13 was not installed; this is an unresolved patch-version deviation,
not exact compliance. Used pinned packages include pandas 2.2.2, scikit-learn
1.6.1, XGBoost 3.3.0, Optuna 4.9.0, matplotlib 3.11.0, JupyterLab 4.6.1,
joblib 1.5.3 and utstd 0.1.9. No used package blocked final notebook execution.
The full actual installed environment is in `stage2-environment-lock.txt`.

Installing notebook tools initially upgraded NumPy beyond the repository's <2
constraint. That tuning attempt was interrupted after two completed trials,
before model selection or test evaluation. Its CSV/console evidence is retained
under `aborted-environment-*` / `stage2-aborted-environment-console.txt`.
NumPy 1.26.4 and compatible contourpy 1.3.3 were restored and the 30-trial study
restarted. Two sandbox kernel starts stalled before cells ran and were interrupted;
execution outside the sandbox then succeeded. Protected cells were not edited.

Final recorded tests: {suite.attrib['tests']} total, {suite.attrib['failures']}
failures, {suite.attrib['errors']} errors, {suite.attrib['skipped']} skipped.
Stage 1's prior encoding failure remains preserved separately; use `-X utf8`
for the existing B fixture on Windows. No A/B code/model artifact changes were
needed. Protection hashes also verify the original template and Streamlit files.

## Exact reproduction commands (PowerShell, experiments root)

Create the environment using the mandated Python 3.12.13 executable when
available; the current `.venv` uses the documented 3.12.14 runtime.

```powershell
python -m venv .venv
.\\.venv\\Scripts\\python.exe -m pip install -r requirements-student-c-stage2.txt
.\\.venv\\Scripts\\python.exe -X utf8 -m src.student_c.train --preflight-only
.\\.venv\\Scripts\\python.exe -X utf8 -m src.student_c.train --trials 30
.\\.venv\\Scripts\\python.exe -X utf8 scripts/complete_student_c_notebook.py --figures
.\\.venv\\Scripts\\python.exe -X utf8 scripts/execute_student_c_notebook.py
.\\.venv\\Scripts\\python.exe -X utf8 -m pytest tests -q -p no:cacheprovider --basetemp=.venv/pytest-tmp-stage2 --junitxml=reports/student_c/stage2-test-results.xml
.\\.venv\\Scripts\\python.exe -X utf8 scripts/report_student_c_stage2.py
```

For notebook replay alone, run only `scripts/execute_student_c_notebook.py`.
Any retraining repeats the frozen experiment; do not adapt it to the recorded
test results. A later methodological change requires a new evaluation plan.

## Files created/modified in Stage 2

The complete inventory below distinguishes Stage 2 additions from four modified
Student C Stage 1 files. Dependency/runtime caches under ignored `.venv/` are
not submission artifacts. Teammate tracked files were unchanged.

{table(pd.DataFrame(inventory))}

Stop for Stage 2 review. FastAPI, Render, Streamlit, commits and pushes remain
outside this completed stage.
'''
(OUT / "STAGE2.md").write_text(body, encoding="utf-8")
print(f"Wrote report and inventory of {len(inventory)} Stage 2 files.")
