# Student C Stage 5B: reconciled experiments commit preparation

Malhar Bhavik Brahmbhatt · 26150110 · Group 06 · UTS 36120 AT3.

This report updates the historical Stage 5A integration status and NumPy
compatibility limitation without rewriting its original evidence.

## Branch, recovery and exact restoration

- Branch: `feature/student-c-experiments`.
- Original HEAD: `0452c6a83ba0cbdc4062033fd3c2dae8423f0458`.
- Fetched main and new HEAD:
  `9759cf45b72b7498a02158ca731f428a5c76600f`.
- Main had not changed since Stage 5A. The feature branch fast-forwarded across
  27 upstream commits with `git merge --ff-only origin/main`. No merge commit,
  merge into main, rebase, commit, push, PR or deployment was performed.
- Complete original tracked/untracked state is retained in stash
  `74ca241d7c0dab878fbc8fe151de133ca84d48c1`. The starting index had no changes.
- External backup:
  `D:\uni - advml\advml at3\student-c-experiments-backup-20261026-stage5b`.
  It contains `all-untracked.zip` (101 files), `all-untracked-sha256.json`,
  `allowlist-sha256.json` (88 files), the allowlist/exclusion lists, original Git
  status, empty tracked-work patch and stash identity. Ignored local environments
  and prior scratch/recovery directories remained untouched in `.venv/`.
- No path collisions or conflicts occurred. Only the approved 88 files were
  restored from the hash-verified external archive, preserving exact file bytes
  rather than allowing Git checkout line-ending conversion to alter them.
  None of the 13 excluded files was restored. All remain recoverable from the
  stash and external archive. Do not pop/drop that stash or delete the backups.
- Stage 5A's earlier untracked-file hash baseline differs only for the explicitly
  documented protection-test correction made during Stage 5A. The approved
  end-of-Stage-5A 88-file state was hashed again before stashing, and every restored
  file matches those hashes. No existing allowlisted file was edited in Stage 5B.

## Tests and frozen model integrity

Complete A/B/C/D suite on the reconciled branch:

| Environment | Passed | Failed/errors/skipped | Warnings | Seconds |
| --- | ---: | ---: | ---: | ---: |
| Frozen NumPy 1.26.4 | 100 | 0 | 0 | 14.20 |
| Isolated NumPy 2.5.4 overlay | 100 | 0 | 94 | 10.24 |

The 94 warnings are generic-timedelta deprecations raised by pandas/NumPy date
arithmetic in existing B/C/D source, tests and editable notebook code. They are
not ignored by the comparison pytest run and are not treated as evidence of
future-version compatibility. No teammate or protected code was changed to hide
them. Synthetic unit-test fits are separate from the frozen selected classifier;
the selected classifier was never fitted, retuned, calibrated or replaced.

Native model SHA256:
`69270e23a67d0c963cc308d5622f59f63ca24aaebe06baf15f25cc216dc936f5`.
The model and metadata still match the API repository byte-for-byte. All 87
frozen raw-source hashes verify on current main. Original model, notebook,
source, split exports and recorded evaluation evidence retain their approved
pre-stash hashes. A/B/D files, notebooks, models, tests and dependency manifests
are taken directly from main and have no Student C modifications.

Both NumPy versions reproduce every selected class. The maximum absolute
probability difference from the recorded CSV is `9.71445146547012e-17` in both
environments. Recomputed macro-F1 is `0.38722740858189103`, balanced accuracy
`0.4139058968400445`, accuracy `0.4193097014925373`, and log loss
`1.330447934973143`. Persistence macro-F1 remains `0.4546233760145896`.
These results were verified, not changed. Source/target definitions, five classes,
seven-calendar-day horizon, chronological partitions and purged folds are intact.

The actual submitted notebook retains all 162 cells and all 34 protected source
hashes/execution counts, with the supplied original template hash verified.
NumPy 2.5.4 clean-kernel replay additionally succeeded in the existing Stage 5A
exact-allowlist main scratch snapshot: 92 nonempty code cells executed, zero
stored errors, all 34 protected cells intact, 10.578 seconds, `RETRAIN=False`.
The executed version-table output explicitly reports NumPy 2.5.4. A nonfatal
Windows zmq Proactor/selector-thread warning and pip-update notices occurred.
All ten split export/manifest files remained byte-identical after replay.
Fresh outputs stayed in scratch; the submitted notebook's recorded outputs were
not replaced. The Stage 5A NumPy 1.26.4 replay evidence remains historical.

## NumPy compatibility interpretation and reproduction

The difference is an environment declaration conflict, not an observed frozen
inference failure on this machine. Main's `requirements.txt` pins NumPy 2.5.4;
`requirements-student-c-stage1.txt` intentionally pins the historical training
environment's NumPy 1.26.4. Installing both manifests together is contradictory.
Neither manifest nor any team pin was changed. Use separate environments for
historical training reproduction and shared requirements; do not silently let
one installation overwrite the other's NumPy version.

The comparison downloaded only the NumPy 2.5.4 Windows wheel with `--no-deps`
into `.venv/stage5b-numpy2-site`. A process-local `PYTHONPATH` selected that copy.
All other installed packages were kept fixed, including pandas 2.2.2, SciPy
1.17.1, scikit-learn 1.6.1, XGBoost 3.3.0 and matplotlib 3.11.0. A later process
without the overlay still imports NumPy 1.26.4. Thus the check isolates NumPy
compatibility; it is not a new clean installation of every shared-main package.

Commands from the experiments root (PowerShell):

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
.\.venv\Scripts\python.exe -X utf8 -m pytest tests -q -p no:cacheprovider --basetemp=.venv/pytest-tmp-stage5b-frozen --junitxml=.venv/stage5b-tests-frozen.xml

# Install only into an isolated directory; do not replace .venv's NumPy.
python -m pip --python .\.venv\Scripts\python.exe install --target .\.venv\stage5b-numpy2-site --no-deps numpy==2.5.4
$env:PYTHONPATH = (Resolve-Path .venv/stage5b-numpy2-site).Path
.\.venv\Scripts\python.exe -X utf8 -c "import numpy; print(numpy.__version__, numpy.__file__)"
.\.venv\Scripts\python.exe -X utf8 -m pytest tests -q -p no:cacheprovider --basetemp=.venv/pytest-tmp-stage5b-numpy2 --junitxml=.venv/stage5b-tests-numpy2.xml
Remove-Item Env:PYTHONPATH
```

The actual installer was the bundled Python pip with `--python` selecting the
experiment interpreter; use a pip version supporting that option. The comparison
wheel is already installed locally; do not repeatedly install into that same
target. To repeat notebook verification, use a scratch copy of main plus the
approved allowlist and run `scripts/execute_student_c_notebook.py` there with the
same process-local overlay. The script uses `RETRAIN=False`; do not enable model
training for a submission check. Exact Python 3.12.13 and Linux reproduction are
still unverified: all these checks used Windows Python 3.12.14. Testing frozen
inference and notebook replay is not a claim of bit-identical retraining under
NumPy 2.5.4 or future NumPy versions.

## Approved staged scope and remaining review

The intended stage is exactly **90 new files**: all 88 paths in
`STAGE5A_ALLOWLIST.txt`, plus `reports/student_c/STAGE5B.md` and `.gitattributes`.
Both additional paths were explicitly reported before staging; the original
allowlist and all 88 working files were kept unchanged. No runtime JSON/XML, environments, secrets,
temporary snapshots or recovery backups are part of the staged set. Only the
curated JSON/CSV evidence already approved in Stage 5A is included.

Before committing, inspect `git diff --cached --check`, the exact path list and
the full staged diff against `origin/main`. Preserve the stash and both Stage 5A
and Stage 5B recovery backups. The historical Stage 5A guide's pending-integration
language is superseded by this report. No outstanding merge conflict or observed
NumPy inference incompatibility prevents a clean Student C commit. Exact-version
reproduction and the documented deprecations remain disclosed limitations.

The initial staged-index audit found automatic CRLF-to-LF conversion in 54
approved files. Although contents were semantically unchanged and the model JSON
hash was intact, staged metadata no longer matched the API bytes. New C-scoped
`.gitattributes` rules disable newline conversion for C's frozen exports,
JSON artifacts, notebook and reports. They do not affect A/B/D files. Re-adding
only the allowlist with `git add --renormalize -- <allowlist>` preserves every
original byte in the index, including documented evidence hashes, while leaving
normal text diffs available. No frozen file content or protected cell was edited.
Git's default whitespace checker initially reported the preserved CR terminators
as trailing whitespace. The same C-scoped rules explicitly recognize CR-at-EOL
while retaining blank-at-EOL, blank-at-EOF and space-before-tab checks. This
permits original CRLF bytes without hiding actual trailing-space errors.
