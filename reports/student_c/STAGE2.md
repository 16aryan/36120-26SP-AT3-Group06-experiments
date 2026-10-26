# Student C Stage 2: actual experiment report

Malhar Bhavik Brahmbhatt — 26150110 — Group 06 — UTS 36120 AT3.
Branch: `feature/student-c-experiments`. No commit, push, merge, FastAPI,
Streamlit change or deployment is part of this stage.

## Result and decision

The prescribed XGBoost Optuna was selected on validation, but its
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

| partition | rows | days | start | end | last_target |
| --- | --- | --- | --- | --- | --- |
| train | 23653 | 3415 | 2014-12-17 | 2024-04-22 | 2024-04-29 |
| val | 4832 | 604 | 2024-04-30 | 2025-12-24 | 2025-12-31 |
| test | 2144 | 268 | 2026-01-08 | 2026-10-02 | 2026-10-09 |
| fold1_train | 3054 | 563 | 2014-12-17 | 2016-07-01 | 2016-07-08 |
| fold1_val | 3531 | 569 | 2016-07-09 | 2018-01-28 | 2018-02-04 |
| fold2_train | 6578 | 1132 | 2014-12-17 | 2018-01-21 | 2018-01-28 |
| fold2_val | 3983 | 569 | 2018-01-29 | 2019-08-20 | 2019-08-27 |
| fold3_train | 10561 | 1701 | 2014-12-17 | 2019-08-13 | 2019-08-20 |
| fold3_val | 4298 | 569 | 2019-08-21 | 2021-03-11 | 2021-03-18 |
| fold4_train | 14852 | 2270 | 2014-12-17 | 2021-03-04 | 2021-03-11 |
| fold4_val | 4552 | 569 | 2021-03-12 | 2022-10-01 | 2022-10-08 |
| fold5_train | 19404 | 2839 | 2014-12-17 | 2022-09-24 | 2022-10-01 |
| fold5_val | 4193 | 569 | 2022-10-02 | 2024-04-22 | 2024-04-29 |

Counts and percentages in every split and fold:

| partition | Strong Downtrend | Downtrend | Sideways | Uptrend | Strong Uptrend |
| --- | --- | --- | --- | --- | --- |
| train | 3,668 (15.51%) | 5,985 (25.30%) | 4,083 (17.26%) | 4,824 (20.39%) | 5,093 (21.53%) |
| val | 432 (8.94%) | 1,553 (32.14%) | 1,037 (21.46%) | 1,160 (24.01%) | 650 (13.45%) |
| test | 192 (8.96%) | 596 (27.80%) | 596 (27.80%) | 593 (27.66%) | 167 (7.79%) |
| fold1_train | 411 (13.46%) | 887 (29.04%) | 603 (19.74%) | 558 (18.27%) | 595 (19.48%) |
| fold1_val | 448 (12.69%) | 715 (20.25%) | 535 (15.15%) | 627 (17.76%) | 1,206 (34.15%) |
| fold2_train | 823 (12.51%) | 1,612 (24.51%) | 1,146 (17.42%) | 1,189 (18.08%) | 1,808 (27.49%) |
| fold2_val | 1,090 (27.37%) | 953 (23.93%) | 591 (14.84%) | 679 (17.05%) | 670 (16.82%) |
| fold3_train | 1,948 (18.45%) | 2,526 (23.92%) | 1,740 (16.48%) | 1,869 (17.70%) | 2,478 (23.46%) |
| fold3_val | 515 (11.98%) | 989 (23.01%) | 634 (14.75%) | 990 (23.03%) | 1,170 (27.22%) |
| fold4_train | 2,470 (16.63%) | 3,545 (23.87%) | 2,366 (15.93%) | 2,837 (19.10%) | 3,634 (24.47%) |
| fold4_val | 936 (20.56%) | 1,246 (27.37%) | 629 (13.82%) | 891 (19.57%) | 850 (18.67%) |
| fold5_train | 3,405 (17.55%) | 4,797 (24.72%) | 2,977 (15.34%) | 3,734 (19.24%) | 4,491 (23.14%) |
| fold5_val | 262 (6.25%) | 1,182 (28.19%) | 1,080 (25.76%) | 1,074 (25.61%) | 595 (14.19%) |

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

| parameter | space / rationale |
| --- | --- |
| n_estimators | int 100..500, step 50; ensemble capacity |
| max_depth | int 2..6; restrict regime-specific overfitting |
| learning_rate | float 0.01..0.20, log; boosting shrinkage |
| min_child_weight | float 1..20, log; minimum leaf Hessian mass |
| subsample | float 0.6..1.0; stochastic row sampling |
| colsample_bytree | float 0.7..1.0; retain at least two of three predictors per tree |
| reg_alpha | float 1e-4..10, log; L1 regularization |
| reg_lambda | float 1e-3..20, log; L2 regularization |

Completed trials: 30; best mean CV macro-F1:
0.356610. Best CV hyperparameters:

```json
{
  "n_estimators": 350,
  "max_depth": 2,
  "learning_rate": 0.021983555794639977,
  "min_child_weight": 4.511930698826521,
  "subsample": 0.8843065646930582,
  "colsample_bytree": 0.9397176176773707,
  "reg_alpha": 0.013609009796586833,
  "reg_lambda": 18.60340708038033
}
```

The best trial is chosen by CV, then default and tuned prescribed classifiers
are compared on validation; final choice is validation macro-F1 (ties prefer
default). Baselines are not silently substituted for the assigned algorithm.

| model | macro_f1 | balanced_accuracy | accuracy | log_loss | multiclass_brier |
| --- | --- | --- | --- | --- | --- |
| Majority | 0.097291 | 0.200000 | 0.321399 | 1.573560 | 0.785508 |
| Persistence | 0.425065 | 0.425350 | 0.426738 | 20.662442 | 1.146523 |
| XGBoost default | 0.333646 | 0.357404 | 0.357823 | 1.460838 | 0.751255 |
| XGBoost Optuna | 0.360949 | 0.380779 | 0.419081 | 1.366646 | 0.702396 |

## Held-out evaluation

After freezing selection, the selected model is refit on all labeled historical
development rows. The saved native JSON is that exact evaluated model, not a
later refit including the holdout. Test origins are 2026-01-08 to 2026-10-02;
future truth extends through 2026-10-09. Notebook replay verifies saved results
rather than adapting the model to these outcomes.

| model | macro_f1 | balanced_accuracy | accuracy | log_loss | multiclass_brier |
| --- | --- | --- | --- | --- | --- |
| Majority | 0.087007 | 0.200000 | 0.277985 | 1.576071 | 0.787208 |
| Persistence | 0.454623 | 0.456191 | 0.451026 | 19.787024 | 1.097948 |
| XGBoost Optuna | 0.387227 | 0.413906 | 0.419310 | 1.330448 | 0.692473 |

| label | precision | recall | f1-score | support |
| --- | --- | --- | --- | --- |
| Strong Downtrend | 0.522727 | 0.359375 | 0.425926 | 192.000000 |
| Downtrend | 0.395945 | 0.622483 | 0.484018 | 596.000000 |
| Sideways | 0.371901 | 0.075503 | 0.125523 | 596.000000 |
| Uptrend | 0.455274 | 0.575042 | 0.508197 | 593.000000 |
| Strong Uptrend | 0.356098 | 0.437126 | 0.392473 | 167.000000 |

Confusion matrix: actual rows and predicted columns, fixed class order.

| actual | Strong Downtrend | Downtrend | Sideways | Uptrend | Strong Uptrend |
| --- | --- | --- | --- | --- | --- |
| Strong Downtrend | 69 | 110 | 1 | 9 | 3 |
| Downtrend | 51 | 371 | 27 | 128 | 19 |
| Sideways | 8 | 292 | 45 | 218 | 33 |
| Uptrend | 4 | 133 | 38 | 341 | 77 |
| Strong Uptrend | 0 | 31 | 10 | 53 | 73 |

Sideways recall is only 45/596 (7.55%); most Sideways rows are classified as
Downtrend or Uptrend. This is a material weakness hidden by pooled accuracy.
The model also confuses adjacent strong/ordinary trends. Persistence benefits
from temporal stability and partly observed future moving-average windows;
that is legitimate forecasting structure, not a reason to discard the baseline.

Paired 14-day moving-date-block bootstrap (500 replicates, seed 42), keeping
same-day tokens together: model minus persistence macro-F1 interval
[-0.095656, -0.037969]. This is a descriptive 95%
percentile interval, not an IID significance test or a guarantee about other regimes.

## Feature importance and confidence

| feature | normalized_gain |
| --- | --- |
| MA5 | 0.092418 |
| MA20 | 0.088189 |
| Return20 | 0.819393 |

Gain importance is not causal attribution, and correlated MA5/MA20 can share
credit. Raw USD averages differ drastically across tokens and years, making
price-scale and regime dependence plausible limitations. No new ratio predictor
or changed target was introduced after viewing test results.

Raw top-label mean confidence is 0.371932, versus
accuracy 0.419310; ten-bin top-label ECE is
0.047428. No probability calibration was fitted.
The model is mildly underconfident on average. Bins above 0.6 contain only
21 rows in total; no broad high-confidence reliability claim is justified.
Overlapping windows and co-moving assets further reduce effective independent
sample size. Log loss and multiclass Brier scores are in the metrics table.

| bin_low | bin_high | count | mean_confidence | accuracy |
| --- | --- | --- | --- | --- |
| 0.200000 | 0.300000 | 270 | 0.289087 | 0.288889 |
| 0.300000 | 0.400000 | 1257 | 0.345232 | 0.418457 |
| 0.400000 | 0.500000 | 481 | 0.434918 | 0.442827 |
| 0.500000 | 0.600000 | 115 | 0.536949 | 0.539130 |
| 0.600000 | 0.700000 | 12 | 0.653756 | 0.916667 |
| 0.700000 | 0.800000 | 9 | 0.735664 | 1.000000 |

Outage results are diagnostics after selection, not a new optimization objective:

| partition | scenario | macro_f1 | balanced_accuracy | accuracy | log_loss | multiclass_brier |
| --- | --- | --- | --- | --- | --- | --- |
| validation | all_available | 0.360949 | 0.380779 | 0.419081 | 1.366646 | 0.702396 |
| validation | student_a_down | 0.047428 | 0.200000 | 0.134520 | 2.534262 | 1.313336 |
| validation | student_b_down | 0.347084 | 0.361086 | 0.424255 | 1.349911 | 0.697415 |
| validation | both_down | 0.047428 | 0.200000 | 0.134520 | 2.428963 | 1.279584 |
| test | all_available | 0.387227 | 0.413906 | 0.419310 | 1.330448 | 0.692473 |
| test | student_a_down | 0.028905 | 0.200000 | 0.077892 | 2.720508 | 1.400374 |
| test | student_b_down | 0.355361 | 0.351496 | 0.439366 | 1.279918 | 0.678082 |
| test | both_down | 0.028905 | 0.200000 | 0.077892 | 2.135295 | 1.104806 |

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

Notebook clean-kernel execution success: True. Executed
non-empty code cells: 92; protected sources:
34, all unchanged and executed; stored error outputs: 0.
Mode is actual artifact replay with raw/model hash checks, recomputed preparation
and metrics, and verified six CSV exports. `RETRAIN=True` or the CLI repeats
the fixed study. The final outcome cell reports Hypothesis Rejected. Empty
official template code cells remain blank. The original template is unchanged.

Actual environment uses Python 3.12.14, not required 3.12.13.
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

Final recorded tests: 95 total, 0
failures, 0 errors, 0 skipped.
Stage 1's prior encoding failure remains preserved separately; use `-X utf8`
for the existing B fixture on Windows. No A/B code/model artifact changes were
needed. Protection hashes also verify the original template and Streamlit files.

## Exact reproduction commands (PowerShell, experiments root)

Create the environment using the mandated Python 3.12.13 executable when
available; the current `.venv` uses the documented 3.12.14 runtime.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-student-c-stage2.txt
.\.venv\Scripts\python.exe -X utf8 -m src.student_c.train --preflight-only
.\.venv\Scripts\python.exe -X utf8 -m src.student_c.train --trials 30
.\.venv\Scripts\python.exe -X utf8 scripts/complete_student_c_notebook.py --figures
.\.venv\Scripts\python.exe -X utf8 scripts/execute_student_c_notebook.py
.\.venv\Scripts\python.exe -X utf8 -m pytest tests -q -p no:cacheprovider --basetemp=.venv/pytest-tmp-stage2 --junitxml=reports/student_c/stage2-test-results.xml
.\.venv\Scripts\python.exe -X utf8 scripts/report_student_c_stage2.py
```

For notebook replay alone, run only `scripts/execute_student_c_notebook.py`.
Any retraining repeats the frozen experiment; do not adapt it to the recorded
test results. A later methodological change requires a new evaluation plan.

## Files created/modified in Stage 2

The complete inventory below distinguishes Stage 2 additions from four modified
Student C Stage 1 files. Dependency/runtime caches under ignored `.venv/` are
not submission artifacts. Teammate tracked files were unchanged.

| path | stage2_action |
| --- | --- |
| data/processed/student_c/X_test.csv | created |
| data/processed/student_c/X_train.csv | created |
| data/processed/student_c/X_val.csv | created |
| data/processed/student_c/keys_test.csv | created |
| data/processed/student_c/keys_train.csv | created |
| data/processed/student_c/keys_val.csv | created |
| data/processed/student_c/split_manifest.json | created |
| data/processed/student_c/y_test.csv | created |
| data/processed/student_c/y_train.csv | created |
| data/processed/student_c/y_val.csv | created |
| models/student_c/README.md | created |
| models/student_c/class_mapping.json | created |
| models/student_c/feature_schema.json | created |
| models/student_c/training_sources.json | created |
| models/student_c_metadata.json | created |
| models/student_c_xgboost_tc.json | created |
| notebooks/36120_26SP_AT3_Group06_26150110_experiment.ipynb | modified Student C Stage 1 file |
| reports/figures/student_c/class_distribution.png | created |
| reports/figures/student_c/confidence_reliability.png | created |
| reports/figures/student_c/feature_importance.png | created |
| reports/figures/student_c/model_comparison.png | created |
| reports/figures/student_c/optuna_history.png | created |
| reports/figures/student_c/source_agreement.png | created |
| reports/figures/student_c/split_timeline.png | created |
| reports/figures/student_c/test_confusion_matrix.png | created |
| reports/figures/student_c/test_forecast_timeline.png | created |
| reports/figures/student_c/training_predictors.png | created |
| reports/figures/student_c/training_trend_score.png | created |
| reports/student_c/STAGE2.md | created |
| reports/student_c/aborted-environment-optuna-trials.csv | created |
| reports/student_c/baseline_cv.csv | created |
| reports/student_c/confidence_analysis.json | created |
| reports/student_c/feature_importance.csv | created |
| reports/student_c/model_selection.json | created |
| reports/student_c/notebook-execution-console.txt | created |
| reports/student_c/notebook_execution.json | created |
| reports/student_c/optuna_trials.csv | created |
| reports/student_c/outage_diagnostics.csv | created |
| reports/student_c/paired_block_bootstrap.json | created |
| reports/student_c/preflight_class_distribution.csv | created |
| reports/student_c/preflight_data_quality.csv | created |
| reports/student_c/preflight_partitions.csv | created |
| reports/student_c/source_agreement.csv | created |
| reports/student_c/source_hashes.json | created |
| reports/student_c/stage2-aborted-environment-console.txt | created |
| reports/student_c/stage2-environment-lock.txt | created |
| reports/student_c/stage2-protection-manifest.json | created |
| reports/student_c/stage2-test-results.xml | created |
| reports/student_c/stage2-training-console.txt | created |
| reports/student_c/stage2_file_inventory.csv | created |
| reports/student_c/stage2_run.json | created |
| reports/student_c/test_confusion_matrix.csv | created |
| reports/student_c/test_metrics.csv | created |
| reports/student_c/test_per_class.csv | created |
| reports/student_c/test_per_token.csv | created |
| reports/student_c/test_predictions.csv | created |
| reports/student_c/test_predictions_majority.csv | created |
| reports/student_c/test_predictions_persistence.csv | created |
| reports/student_c/test_reliability.csv | created |
| reports/student_c/validation_comparison.csv | created |
| reports/student_c/validation_predictions.csv | created |
| reports/student_c/validation_reliability.csv | created |
| requirements-student-c-stage2.txt | created |
| scripts/complete_student_c_notebook.py | created |
| scripts/execute_student_c_notebook.py | created |
| scripts/report_student_c_stage2.py | created |
| src/student_c/data.py | modified Student C Stage 1 file |
| src/student_c/features.py | modified Student C Stage 1 file |
| src/student_c/modeling.py | created |
| src/student_c/plots.py | created |
| src/student_c/preflight.py | created |
| src/student_c/train.py | created |
| tests/test_student_c_artifacts.py | created |
| tests/test_student_c_modeling.py | created |
| tests/test_student_c_notebook.py | modified Student C Stage 1 file |

Stop for Stage 2 review. FastAPI, Render, Streamlit, commits and pushes remain
outside this completed stage.
