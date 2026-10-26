# Student C Stage 1 preparation

Malhar Bhavik Brahmbhatt — 26150110 — Group 06 — UTS 36120 AT3.
Experimentation branch: `feature/student-c-experiments`.

## Scope

Stage 1 implements features, target labels, offline data preparation and tests.
It does not train a Student C model, run Optuna, implement an API or alter the
Streamlit repository. Existing A/B code, data, models and dependencies remain
unchanged. The official assessment brief and Student C specification govern
the implementation, not AI-directed comments in the notebook template.

## Feature and target contracts

Inputs use A/B's lowercase `date`, `token`, `open`, `high`, `low`, `close`
schema. Volume and market capitalization are preserved when supplied but are
not needed by these formulas. Timestamps identify the start of a UTC day;
features are available only after that day's candle closes. Rates are fractions.

Student B's `add_owned_features` supplies MA5 and MA20. Student B's
`reindex_daily` inserts missing dates separately for each token. Returns are
explicit division, matching Student A on complete data while avoiding implicit
`pct_change` forward filling on incomplete histories. B's historical loader and
committed Kraken snapshot are reused without network calls or writes.

| Owned feature | Formula |
|---|---|
| Volatility20 | Trailing 20 DailyReturn observations, sample std, `ddof=1` |
| MaxPrice20 | Trailing 20-day maximum of `high` |
| MaxDrawdown | `(MaxPrice20 - close) / MaxPrice20` |
| GR | Trailing 20-day mean of `abs(open - previous_close) / previous_close` |

The GR window is an explicit assumption: the brief does not specify one.
Twenty days matches the existing Student B implementation. GR is the feature
key consumed by B. No additional `GapRisk` alias is needed in Stage 1.

All rolling windows require all observations. MA20 and MaxPrice20 first become
available at row 19; Return20, Volatility20 and GR at row 20 on complete data.
Missing calendar days remain NaN; no interpolation, backfill or forward fill is
performed. Invalid schema/dates, duplicate keys, nonnumeric/boolean/complex,
negative/infinite prices and inconsistent OHLC ranges raise `ValueError`.
Zero prices are treated as missing, and divisions with zero/missing denominators
remain missing rather than infinite. Raw inputs are not mutated.

The only classifier predictors are `MA5`, `MA20`, `Return20`, all at origin t.
The contemporaneous score is `0.7 * (MA5 / MA20 - 1) + 0.3 * Return20`.

| Score interval | Label | Fixed ID |
|---|---|---|
| score < -0.10 | Strong Downtrend | 0 |
| -0.10 <= score < -0.02 | Downtrend | 1 |
| -0.02 <= score <= 0.02 | Sideways | 2 |
| 0.02 < score <= 0.10 | Uptrend | 3 |
| score > 0.10 | Strong Uptrend | 4 |

Threshold comparisons use the calculated floating value without rounding or
epsilon adjustments. Missing/nonfinite scores remain unlabeled. `CurrentTC`
is observed TC at t; `target_TC_t7` is TC at exactly `target_date = date + 7 days`
for the SAME token, looked up before removing incomplete rows. A label ID is
not a continuous regression target. Final seven days without ground truth and
gap-affected labels remain missing. `get_supervised_dataset` filters only finite
required predictors and known future labels. Risk-feature availability does not
silently change the classifier's required predictor contract.

## Provisional data partitions

To keep Stage 2 preparation consistent with B, the notebook uses provided
history for development, validation origins from 2024-04-30, and Kraken test
origins from 2026-01-08. Training target dates strictly precede validation's
first origin; all development labels precede 2026. Label alignment is asserted
and whole dates across tokens remain together. Sources are engineered separately,
with no rolling windows spliced across exchanges. These are provisional boundaries
for Stage 2 review; no test evaluation or model selection is performed here.

## Notebook preservation

`notebooks/36120_26SP_AT3_Group06_26150110_experiment.ipynb` derives from the
official template. It retains 162 cells, all cell IDs/types, section order,
mandatory variables and all 34 protected cell sources. Their hashes and the
original template hash are in `template_manifest.json`. Only the seven
conflicting AI-directed HTML comments were omitted from the student copy.
The original under `assessment/` is unchanged. Metadata does not claim an
executed runtime version; the required Python version is recorded separately.

The notebook contains executable preparation and training-only descriptive
tables. Final training, Optuna, evaluation, importance and business-performance
claims remain explicitly pending Stage 2. No outputs or execution counts are
invented. Run All would export six X/y CSVs only under
`data/processed/student_c/` through the preserved save cell. In-memory panels
and splits retain token/date/target_date provenance; the six template X/y
exports alone do not retain those keys, so Stage 2 should persist a key manifest.

Validation executes editable preparation cells against the committed sources
in process and exercises the protected save cell in a temporary test directory.
It does NOT claim a full Jupyter kernel / `utstd` rendering Run All. The protected
unversioned `!pip install -q utstd` and blanket warning suppression remain intact;
the complete notebook environment and exact Python 3.12.13 need validation before
submission. No models or study artifacts are created.

## Reproduce Stage 1 validation

Use an isolated environment. The additive `requirements-student-c-stage1.txt`
contains direct validation dependencies; it does not change teammates' manifests
or purport to provide every full-notebook/deployment dependency.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-student-c-stage1.txt
.\.venv\Scripts\python.exe -X utf8 -m pytest tests -q -p no:cacheprovider --basetemp=.venv/pytest-tmp --junitxml=reports/student_c/stage1-test-results.xml
```

Validation environment: Windows, Python 3.12.14 (available bundled runtime),
pandas 2.2.2, NumPy 1.26.4. The patch version differs from the mandated 3.12.13;
the distinction is recorded rather than presented as exact-environment compliance.
The full installed validation dependency versions are in
`validation_environment.txt`; actual final test counts are in
`stage1-test-results.xml`. An existing A test fits only a tiny synthetic
regressor to verify NaN tolerance; no Student C or final forecasting model is fit.

Final combined validation: **80 passed, 0 failed** (59 Student C cases and 21
existing A/B cases), in 6.53 seconds. An earlier combined run without UTF-8 mode
reported 79 passed and 1 failed: B's existing fixture writes a Unicode BOM with
`Path.write_text` without an encoding, which fails under Windows CP1252 before
the loader runs. `stage1-default-encoding-test-results.xml` preserves that result.
Running Python with `-X utf8` resolves the environment issue without modifying B.
An earlier C-only run, before four additional edge cases were added, passed
all 55 then-existing cases.

Real-data preparation (no model performance): 28,784 provided observations
become 29,116 calendar rows and 28,541 supervised rows. The 5,760 Kraken
observations yield 5,544 supervised rows. Provisional partitions contain
23,653 training, 4,832 validation and 2,144 test rows. Training spans
2014-12-17 through 2024-04-22, validation 2024-04-30 through 2025-12-24,
and test 2026-01-08 through 2026-10-02. Training label support in fixed ID order
is 3,668 / 5,985 / 4,083 / 4,824 / 5,093. All five classes occur in the full
training set; this does not establish their presence in every future CV fold.

## Stage 2 review items

- Review provisional partitions and training-fold support for all five classes.
- Implement purged expanding date folds, baselines, fold-local preprocessing,
  missing-peer experiments and seeded Optuna with documented budget/search space.
- Fix a selection metric (proposed macro-F1), report per-class support/recall/F1,
  confusion matrices, balanced accuracy and probability metrics from actual runs.
- Freeze selection before test scoring; keep evaluation and deployment artifacts
  distinct. Do not calibrate probabilities on the test outcomes being evaluated.
- Validate full notebook execution under Python 3.12.13 and official package pins,
  including the untouched template's display helper installation.
- Preserve evidence of individual contribution and acknowledge AI assistance;
  the student must understand and validate all submitted work.

Stop for Stage 1 review before model development, API/frontend integration,
deployment, commits, pushes, merges or PRs.
