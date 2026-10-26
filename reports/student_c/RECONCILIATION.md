# Student C verification and reconciliation (no retraining)

Branch: feature/student-c-experiments. This pass reconstructs datasets and
performs inference only with the selected native model. The verification script
replaces fit/Optuna methods with guards that raise if called. No API, Streamlit,
model change, tuning, commit, push or merge is included.

## Exact count reconciliation

- CoinMarketCap loader: 28,784 unique observed token-days (data/raw/coinmarketcap).
- Calendar reindex: add 332 missing XLM days -> 29,116 panel rows.
- Supervised filter: all three required predictors finite and future TC known.
  There are 512 predictor-missing and 512 label-missing rows, including 449 in
  both groups. Exclude their union: 512 + 512 - 449 = 575 rows.
- 29,116 - 575 = 28,541 supervised historical rows. Equivalently, 243 observed
  rows are excluded along with the 332 inserted empty days.
- Selection train: 23,653 origins 2014-12-17..2024-04-22. Last label 2024-04-29.
- Selection validation: 4,832 origins 2024-04-30..2025-12-24. Last label 2025-12-31.
- The 56 rows on 2024-04-23..2024-04-29 (seven dates x eight tokens) are the
  train/validation embargo. They enter neither selection partition.
- Final refit: 23,653 + 4,832 + 56 = 28,541. After selection, all historical
  supervised rows with target_date < 2026-01-01 are passed to fit. These are
  zero-based provided-supervised positions **0..28,540 inclusive**, with origins
  2014-12-17..2025-12-24 and labels ending 2025-12-31.
- Kraken is separate: 5,760 observed rows -> 5,544 supervised rows. The test
  filter origin >= 2026-01-08 retains 2,144 rows through 2026-10-02, with labels
  through 2026-10-09. These test rows are NOT added to the historical refit total.

`reconciliation_final_fit_indices.csv` contains each reconstructed matrix
position, source supervised position, source calendar position, token, origin,
target date, class ID and former partition. It describes input rows passed to
fit, not per-tree stochastic subsampling indices. Numerical counts were
consistent; STAGE2.md and its report generator now explain the omitted 56-row
relationship explicitly.

## Model lineage and test isolation

The pipeline calls run_study only with the 23,653-row train dataset and its
five purged expanding folds. `reconciliation_cv_boundaries.csv` verifies zero
outer-validation/test key intersections and future-label dates strictly before
fold validation origins. Candidate selection ranks default and tuned XGBoost
on outer validation macro-F1 only. Preflight inspected test class coverage as
explicitly requested; test labels were not used for fitting, the CV objective,
or numerical candidate ranking. Scoring uses the separate Kraken test period.

The final-fit and test token/date key intersection is zero. Last fit label is
2025-12-31, before first test origin 2026-01-08. The ordered predictor schema
remains MA5, MA20, Return20; no labels, dates, risk features or current TC enter it.

Model SHA-256: `69270e23a67d0c963cc308d5622f59f63ca24aaebe06baf15f25cc216dc936f5`. It matches stage2_run.json and model metadata
and remains unchanged. Loaded-model inference reproduces every recorded test
probability (maximum absolute delta 9.71e-17)
and all saved metrics: macro-F1 0.3872274086, balanced accuracy 0.4139058968,
accuracy 0.4193097015, log loss 1.3304479350. Thus the portable model is the one
represented by the evaluated predictions and metrics.

Evidence limitation: the original run did not save a fit-row manifest and
XGBoost JSON does not contain row identities. The exact input indices are now
reconstructed from unchanged hashed sources, deterministic preparation/filter,
pipeline ordering and recorded fit metadata. This is consistent lineage evidence,
not an independent immutable historical trace of the in-memory fit. Future
explicitly authorized training should persist a fit manifest before fitting.

## Frozen-model missing-feature evaluation

Each scenario masks only the relevant required predictors with numpy.nan.
No invented/zero/mean feature values or hidden current-category fallback are
used. All 2,144 test rows in every scenario yield finite nonnegative five-class
probabilities summing to one: 100% **numerical prediction coverage**. This is not
100% usable feature coverage or evidence of useful production fallback.

| scenario | available_predictors_per_row | feature_coverage_percent | prediction_coverage_percent | macro_f1 | accuracy | mean_confidence | min_confidence | max_confidence | ece_10_bins |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all_available | 3 | 100.000000 | 100.000000 | 0.387227 | 0.419310 | 0.371932 | 0.269072 | 0.743038 | 0.047428 |
| student_a_down | 2 | 66.666667 | 100.000000 | 0.028905 | 0.077892 | 0.783642 | 0.596199 | 0.823245 | 0.705750 |
| student_b_down | 1 | 33.333333 | 100.000000 | 0.355361 | 0.439366 | 0.412636 | 0.339795 | 0.621417 | 0.026729 |
| both_down | 0 | 0.000000 | 100.000000 | 0.028905 | 0.077892 | 0.596457 | 0.596457 | 0.596457 | 0.518565 |

Student A unavailable: every row is predicted Strong Uptrend, despite mean
confidence 78.36% and only 7.79% accuracy. This is severe overconfidence, not
reliable degradation. Student B unavailable retains Return20, with macro-F1
0.355361; its higher pooled accuracy than the complete-input model is not a
reason to remove required features after seeing the holdout. Both unavailable:
all rows receive exactly one identical probability vector and Strong Uptrend,
with constant 59.65% confidence. It contains no asset-specific input information.
No model, threshold or confidence calibration changed as a result.

## Proposed production handling (not implemented)

`reconciliation_production_handling.json` records a proposal for Stage 3.
Response metadata should include degraded, quality_status, missing_features,
feature_sources, peer_status, as_of_date, prediction_date, forecast_horizon,
confidence_calibrated=false, warning and prediction_basis. Input availability,
not a test-tuned confidence threshold, determines degraded status.

Missing peer features must travel as JSON null and become numpy.nan in the
ordered numeric model matrix. Never emit nonstandard JSON NaN/Infinity or
substitute fabricated values. Validate token, currency/units, finite numbers,
closed-candle dates and matching as-of dates before accepting peer values.
If current observed trend cannot be computed, display unknown, not Sideways
or the future forecast. Keep raw confidence and disclose its lack of calibration.

The service can remain operational as the brief requires while clearly marking
missing-peer outputs as degraded and non-actionable. With all predictors absent,
warn that the model output is featureless/native routing rather than a normal
asset-specific forecast. Agree the precise user presentation before Stage 3;
native NaN tolerance alone is not a production reliability claim.

## Exact Python version and verification

No Python 3.12.13 was found in the checked local installations. System Python
is 3.11.9; the bundled runtime and experiments/.venv are 3.12.14. `py -0p`
found no registered interpreters; offline uv inventory found 3.11.9 and no
managed 3.12.13. Checked paths/results and scope are recorded in
`reconciliation_python_environment.json`. No interpreter was downloaded.

Exact-version validation needs a trusted 3.12.13 executable, a separate clean
virtual environment, installation of the Stage 2 requirements, dependency
comparison against stage2-environment-lock.txt, frozen-model probability/metric
comparison, all tests and full notebook artifact replay with RETRAIN=False.
The notebook runner currently uses the existing .venv paths: use a scratch
checkout or explicitly configure the exact-version environment rather than
silently replacing the working one. Full training reproducibility on that
interpreter remains a separately authorized task; no retraining was attempted.

The 95-test suite was rerun: **95 passed, 0 failed,
0 errors, 0 skipped**. Existing tests fit tiny
synthetic unit-test models only; the selected final model is never fitted.
The current model/dataset/notebook hashes and A/B/Streamlit/template preservation
are checked against the before-state. Evidence is in reconciliation-test-results.xml.

Run this verification without training:

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts/verify_student_c_reconciliation.py
.\.venv\Scripts\python.exe -X utf8 -m pytest tests -q -p no:cacheprovider --basetemp=.venv/pytest-tmp-reconciliation --junitxml=reports/student_c/reconciliation-test-results.xml
```

Files changed in this pass are enumerated in reconciliation_changed_files.csv.
Unresolved before Stage 3: exact Python validation; agreement on explicit degraded
presentation for unreliable missing-input predictions; historical fit-index audit
limitation. The model also remains worse than persistence on the recorded test.
Stop for review; no Stage 3 implementation has started.
