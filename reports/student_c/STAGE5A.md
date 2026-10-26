# Student C experiments submission preparation

Malhar Bhavik Brahmbhatt · 26150110 · Group 06 · UTS 36120 AT3.

This is the current submission guide. STAGE1.md, STAGE2.md and RECONCILIATION.md
are historical evidence, including the documented failed/aborted attempts.
Their references to excluded local console/XML inventories do not make those
files submission dependencies. The completed 30-trial study and actual metrics
are preserved independently in the included CSV/JSON evidence.

## Git status and safe integration

Working branch: `feature/student-c-experiments`.
HEAD: `0452c6a` (unchanged). Fetched main:
`9759cf45b72b7498a02158ca731f428a5c76600f`.
All Student C work is currently untracked, with no staged changes and no
tracked teammate modifications. Main contains newer A/B/D work, standardized
A/B/D notebook names, moved A/B model directories and shared dependency changes.
Main currently has no C notebook or C module, despite intermediate commits
mentioning a C notebook. No C submission path collides with latest main.

No merge, fast-forward, rebase, commit, push or deployment was performed.
The current branch was not reconciled in place because this stage explicitly
forbids merging. Instead, a `git archive origin/main` snapshot with only the
proposed C allowlist overlaid is used to validate integration without altering
branch history or teammate files.

Recovery backup: `.venv/stage5a-recovery/original-student-c.zip`, plus
`tracked-before.json` and `untracked-before.json`. It captures the original
untracked Student C files before preparation changes (including the initial test
XML). Keep it until reviewed changes are safely committed and backed up; it is
local and excluded from the PR. `.venv/stage5a-current-main` is a scratch audit
copy, not a replacement for the real branch. Neither sibling repository is edited.

After a separate reconciliation authorisation, the safe procedure is: refresh
refs and reassess movement, create a fresh external/recoverable backup, stash
all current tracked/untracked work, verify HEAD is an ancestor of main, then
fast-forward only the feature branch. Restore only allowlisted C files from
the immutable stash's untracked parent, checking for new path collisions first.
Do not restore obsolete A/B/D files or pop the complete stash. Rerun tests and
inspect all differences against the integrated main before staging/committing.

## Explicit submission boundaries

`STAGE5A_ALLOWLIST.txt` is the exact newline-delimited file allowlist. It includes:

- All seven `src/student_c` modules: data/schema reuse, exact owned features,
  five-category t+7 target, chronological splits, purged expanding CV, fixed
  XGBoost/Optuna training and actual result plots.
- The five Student C test modules and five notebook/report/verification scripts.
- The completed `notebooks/36120_26SP_AT3_Group06_26150110_experiment.ipynb`.
- Native model, metadata, schema, five-class mapping and training-source hashes.
- Both isolated C requirements files; shared requirements are unchanged.
- Ten split CSV/manifest files, including token/date/target-date sidecars.
  They total only a few MB and are needed for independent loading/export tests;
  these are justified submission datasets, not live production data.
- Eleven real figures and curated evidence for class counts, data quality,
  source agreement, five CV folds, 30 trials, selection, baselines, predictions,
  held-out metrics, reliability, feature importance and missing-peer diagnostics.
- Reconstructed final-fit indices and the explicit historical lineage limitation.
  Native XGBoost JSON does not contain the original row identities.

`STAGE5A_EXCLUDE.txt` lists exact local untracked evidence exclusions. Also
exclude `.venv/`, bytecode/caches, credentials, keys, local environments,
recovery archives and scratch snapshots. No additional raw dataset copy is
needed: all 87 hashed sources are already tracked and unchanged on current main.
Do not use `git add .` or broadly stage another student's files.

## Frozen model and results

Model: `models/student_c_xgboost_tc.json`.
SHA256: `69270e23a67d0c963cc308d5622f59f63ca24aaebe06baf15f25cc216dc936f5`.
The API repository's native model and metadata are byte-for-byte identical.
Prediction requires only XGBoost plus the recorded ordered numeric schema,
without importing experiment modules. Schema: MA5, MA20, Return20 at t.
Labels and boundaries remain exactly those in the official brief; target is t+7
calendar days within each token, not seven rows across missing dates/tokens.

Observed provided data: 28,784 token-days; calendar panel: 29,116 including 332
missing days; supervised: 28,541. Selection train: 23,653 origins
2014-12-17..2024-04-22, labels through 2024-04-29. Validation: 4,832 origins
2024-04-30..2025-12-24, labels through 2025-12-31. Seven origin days (56 token
rows) are excluded between them. The final refit uses all 28,541 historical
supervised rows, including those 56 former embargo rows, with no test inputs.
Test: 2,144 separate Kraken origins 2026-01-08..2026-10-02, labels through
2026-10-09. Historical snapshots are for reproducible evaluation; the deployed
API retrieves current data dynamically and does not use these as live observations.

Held-out XGBoost macro-F1: **0.3872274086**; persistence: **0.4546233760**.
Balanced accuracy: 0.4139058968; accuracy: 0.4193097015.
The model underperforms persistence, probabilities are uncalibrated and outages
can cause severe overconfidence. No model or result was changed to improve these
findings. See included confusion matrix, class/token metrics and outage evidence.

## Reproduction and limitations

Use a separate Python 3.12.13 environment when available. The tested isolated
environment uses Python 3.12.14 and NumPy 1.26.4. Current shared main instead pins
NumPy 2.5.4; do not install shared and C frozen requirements into one environment.
The compatibility snapshot checks current-main code using C's isolated historical
environment; it does not establish identical results under main's NumPy pin.
`pip check` on the actual C environment reports no broken dependencies.
Linux and exact Python 3.12.13 notebook reproduction remain unverified locally.
The API's verified serving interpreter does not prove experiment reproduction.

PowerShell, experiments repository root (no selected-model fitting):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-student-c-stage2.txt
.\.venv\Scripts\python.exe -X utf8 scripts/verify_student_c_submission.py
.\.venv\Scripts\python.exe -X utf8 -m pytest tests -q -p no:cacheprovider --basetemp=.venv/pytest-submission
.\.venv\Scripts\python.exe -X utf8 scripts/execute_student_c_notebook.py
```

The last command executes all official cells in a fresh kernel, defaulting to
artifact replay with `RETRAIN=False`; it verifies hashes, preparation, metrics
and real CSV exports. It writes refreshed notebook outputs. Back up first if
preserving byte-identical submitted notebook outputs matters. The protected
`!pip install -q utstd` cell is retained unchanged; ensure pip resolves to the
intended environment. No protected cell was altered to work around tooling.

Training reproduction is separate from artifact replay. Only with explicit
future authorisation, `python -X utf8 -m src.student_c.train --trials 30` or
`RETRAIN=True` repeats the fixed study. It overwrites artifacts and is not a
submission verification command. Do not retune in response to the held-out results.

The previous historical protection test was corrected to verify frozen sources,
model, reused B modules and original template rather than reject legitimate
later changes to the entire unrelated Streamlit repository. The original
historical manifest is retained unmodified; before/after hashes independently
check this audit did not alter tracked teammates or frozen C data/results.

## Staging proposal (not executed)

Only after the separately reviewed main reconciliation:

```powershell
$studentCFiles = @(Get-Content reports/student_c/STAGE5A_ALLOWLIST.txt)
git add -- $studentCFiles
git diff --cached --check
git diff --cached --stat origin/main
git diff --cached origin/main
git status --short
```

Check exact staged names equal the allowlist, run all relevant tests again, then
request/review commit authorisation. No commit command was executed in Stage 5A.

## Actual Stage 5A validation results

- Current branch suite after the scoped protection-test correction: **95 passed,
  zero failed/errors/skipped, no pytest warnings, 15.27 seconds**.
- Isolated latest main plus the exact allowlist: **100 passed, zero
  failed/errors/skipped, no pytest warnings, 25.67 seconds**. This includes current
  A/B/D regression tests; the five additional tests come from updated main.
- Initial working-branch run: 94 passed, one obsolete protection-check failure.
  An early snapshot run using the old test had 99 passes and the same historical
  manifest failure. Both are resolved by the documented Student C test correction.
  A first attempt to copy the corrected test used the wrong relative destination;
  the subsequent exact-allowlist snapshot was built from the correct root files.
- Exact-allowlist notebook replay on current main: **success**, 92 executed
  nonempty code cells, 162 cells total, all 34 protected sources unchanged and
  executed, zero error outputs, **12.688 seconds**, `RETRAIN=False`.
  There is a nonfatal Windows zmq Proactor/selector-thread warning. The protected
  pip cell emitted only pip-update notices, not an installation error.
- The selected model and all ten exported dataset/manifest files remain
  byte-identical after notebook replay. The submitted notebook itself retains
  its original successful outputs; fresh replay happened only in scratch copies.
- `scripts/verify_student_c_submission.py` succeeds both on the working branch
  and exact-allowlist main snapshot, with fit/optimisation methods guarded.
  It verifies 87 raw source hashes, five purged folds, 30 completed trials,
  model/prediction equivalence, zero test-key intersections and all split exports.
  The included `stage5a-evidence.json` records working-branch verification and its
  stored original notebook execution record; the newer snapshot replay timing is
  reported here. Original-template hashes are additionally checked on the working
  branch, where the supplied assessment directory is available.
- No tracked file changed (179 before/after SHA256 comparisons). Among original
  Student C untracked files only `tests/test_student_c_artifacts.py` changed.
  Additional Stage 5A files are this guide, allowlist/exclusion manifests,
  verification script, its evidence JSON and excluded local test XMLs.
- Exactly **88 allowlisted files**, approximately **9.65 MB total**; largest is
  the reconstructed final-fit index CSV at **1,508,586 bytes**. There is no need
  for LFS or extra raw data. All allowlisted paths are nonignored, and a heuristic
  scan found no private-key, GitHub-token or AWS-access-key patterns. The
  **13 exact local evidence exclusions** remain untracked; recovery/runtime
  directories remain ignored. Nothing has been staged.
- Git divergence after fetching: feature HEAD is **0 ahead / 27 behind main**.
  No file-path collisions were found. Actual integration is still pending the
  separate authorisation described above; do not open a PR carrying reversals of
  current-main work from this older base.

The working C requirements were not replaced by main's newer NumPy pin. These
are successful artifact and code compatibility checks in the original isolated
environment, not a claim that full model training was repeated or exact-version
Python/Linux reproducibility has been established.
