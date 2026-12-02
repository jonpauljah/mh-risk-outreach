# Milestone 3 — Verification Results

This page records the evidence for
[#43](https://github.com/jonpauljah/mh-risk-outreach/issues/43): the commands
that were run, the results, the data volume, the observed runtimes, and the
remaining limits. It was produced on 2026-12-02 from branch
`43-validate-and-document-milestone-3`, based on `main` at `5960663`.

## Environment

| Item | Value |
| --- | --- |
| Machine | Windows 11 Home laptop (10.0.26300), 16 logical CPUs |
| Python | 3.12 (pinned in `.python-version`, installed by uv) |
| Key packages | Streamlit 1.64.0, scikit-learn, SHAP, XGBoost 3.4.1, pandas (exact versions in `uv.lock`) |
| Dataset | `data/mental_health.csv`, 10,000 rows, 50 source features plus the target |
| Populations | 8,000 training members, 2,000 held-out members (the outreach population) |
| Database | SQLite `patients.db`, 3.85 MB after import, training, and scoring |

## Fresh-clone reproduction

A clean clone of `main` was set up in an empty folder and every documented
command was run in order, from the
[quick start](../../getting-started.md#quick-start-fresh-computer). Every
step exited with code 0.

| Step | Command | Result |
| --- | --- | --- |
| Clone | `git clone https://github.com/jonpauljah/mh-risk-outreach.git` | Commit `5960663` |
| Install | `uv sync` | Python 3.12 environment created from `uv.lock` |
| Import | `uv run python -m mh_risk_outreach.etl.pipeline` | `Loaded 10000 rows, 50 features -> patients.db` |
| Identical rerun | same command again | `Skipped import: table 'patients' … already contains 10000 rows.` |
| Train | `models.train --model logistic_regression` / `random_forest` / `xgboost` | Three versioned artifacts and three results rows |
| Comparison scoring | `scoring --model all` | 2,000 rows each in `logistic_regression_scores`, `random_forest_scores`, `xgboost_scores` |
| Operational scoring | `scoring --operational` | `Operational model: logistic_regression, version: logistic_regression_20261202T…`, 2,000 rows |
| Audit | `scoring --audit-operational` | `Imported: 10,000 | Training: 8,000 | Held out: 2,000 | Published operational scores: 2,000`, 0 out-of-scope assessments and cases |

Operational band counts for the 2,000 held-out members (logistic regression):
Very High 685, High 631, Medium 423, Low 201, Very Low 60.

Held-out results at the 0.5 threshold from the same run:

| Measure | Logistic regression | Random Forest | XGBoost |
| --- | ---: | ---: | ---: |
| Recall | 1.000 | 1.000 | 0.890 |
| Precision | 0.921 | 0.921 | 0.936 |
| Accuracy (baseline 0.921) | 0.921 | 0.921 | 0.843 |
| Brier (lower is better) | 0.071 | 0.078 | 0.125 |

These match the published reevaluation in the
[ML spec](../ml-spec.md#safety-flag-free-model-reevaluation-issue-33).

## Observed runtimes

These are single measurements on the machine above. They describe what was
observed, not an approved performance target. The `uv sync` time used a warm
package cache; on a new computer it also downloads the dependencies first.

| Step | Data volume | Time |
| --- | --- | ---: |
| `git clone` | repository with the 1.7 MB CSV | 1.0 s |
| `uv sync` (warm cache) | 50+ packages | 3.0 s |
| ETL import | 10,000 rows | 6.2 s |
| ETL identical rerun (skip) | — | 1.1 s |
| Train logistic regression | 8,000 training / 2,000 held-out | 12.5 s |
| Train Random Forest | same | 4.3 s |
| Train XGBoost | same | 4.6 s |
| Comparison scoring, logistic regression | 2,000 members with SHAP | 3.5 s |
| Comparison scoring, Random Forest | 2,000 members with SHAP | 226.7 s¹ |
| Comparison scoring, XGBoost | 2,000 members with SHAP | 4.3 s |
| Comparison scoring, all three (`--model all`) | 6,000 scored rows | 218.3 s |
| Operational scoring | 2,000 members with SHAP and recommendations | 4.0 s |
| Operational audit | 10,000 members | 3.4 s |

¹ Measured while the test suite ran on the same machine. The uncontended
all-three run (218.3 s) implies about 210 s for Random Forest alone.

Streamlit Outreach Management on the same database, driven through
Streamlit's `AppTest` with capacity K = 100 (342 members in Safety Review,
100 offered in Standard Outreach):

| Interaction | Time |
| --- | ---: |
| First page load (includes importing the libraries) | 3.7 s |
| Refresh outreach | 0.06 s |
| Create Outreach Cases (one member, saves the baseline) | 0.14 s |
| Reassess Member → Find Member | 0.08 s |
| Save Operational Reassessment (rescores and republishes 2,000 members) | 0.59 s |
| History & Reporting → Look Up Member | 0.07 s |

Random Forest SHAP explanations dominate comparison scoring. Operational
scoring and every reassessment save rescore the whole cohort, so setting
`MH_RISK_OUTREACH_OPERATIONAL_MODEL=random_forest` is expected to make them
similarly slow. That configuration was not timed. The logistic regression
default keeps a save under a second.

## Automated tests

| Command | Result |
| --- | --- |
| `uv run pytest` | 289 passed in 114 s (282 unit and page tests, 7 integration tests) |
| `uv run pytest -m integration` | 7 passed in 15.6 s |
| `uv run ruff check src tests` | All checks passed |
| `uv run ruff format --check` (changed files) | Formatted |
| `uv run mypy src --disable-error-code import-untyped` | No issues in 40 source files |

`uv run mypy src` without that flag reports 21 `import-untyped` errors for the
missing pandas stubs. `main` reports the same 21, as noted in earlier pull
requests.

`tests/integration/test_milestone3_end_to_end.py` imports the real CSV,
trains real models, and scores with SHAP in a temporary folder. It uses no
mocks and never touches the developer's `patients.db` or `artifacts/`.

| Test | What it proves |
| --- | --- |
| `test_import_populations_and_operational_worklist` | 10,000 members with IDs 1–10,000; an 8,000/2,000 split; 2,000 published scores for one model version and cohort; bands equal the frozen artifact cut points; contact order is safety first, then score descending, then Member ID |
| `test_rescoring_keeps_bands_versions_and_member_scores_stable` | Rescoring gives identical scores, bands, ranks, and explanations. A single member scored alone matches the batch. |
| `test_full_case_lifecycle_reassessment_and_reporting` | The full flow from recommendation to manual selection, acceptance with an override, outcome, completion, repeat outreach, reassessment, rescoring, and reporting. Details below. |
| `test_identical_changed_and_reordered_imports_do_not_touch_history` | With cases on record, identical, changed, and reordered CSVs are all skipped and the whole database dump is unchanged |
| `test_recommendations_are_outreach_actions_not_diagnoses` | Every recommendation is a supported outreach action, and no action or reason uses diagnostic wording |
| `test_streamlit_walkthrough_on_full_dataset` | The demo steps in the real page: worklists, case creation, accept, outcome, complete, reassessment with the **Risk change** summary, and Member History with **Change from previous** |
| `test_all_three_models_are_evaluated_on_the_same_holdout` | All three models are trained, carry five frozen bands, and are evaluated on the same 2,000 held-out members |

## Requirement-by-requirement evidence

| #43 requirement | Automated evidence | Manual evidence |
| --- | --- | --- |
| Import → retraining/evaluation → operational scoring → recommendation → manual case → acceptance/override → outcome → completion → history | `test_full_case_lifecycle_reassessment_and_reporting` steps 1–11; `test_streamlit_walkthrough_on_full_dataset` | Fresh-clone run above; [demo script](demo-script.md) |
| Deliberate reassessment and before/after comparison | Lifecycle step 9 (saved inputs, score equal to an independent preview, versions, cohort size); walkthrough **Risk change** metrics | Demo step 4 |
| Safety visibility independent of band and shared K | Lifecycle step 4: at full standard capacity, Safety Review still lists selectable members, including ones outside High/Very High, and a Low/Medium safety case is created above K | Demo step 2 |
| Standard capacity limits | Lifecycle steps 2 and 4: over-selection is rejected with "at capacity", and the standard list empties at K | Demo step 2 |
| Duplicate-active-case protection | Lifecycle steps 2–3: the same member twice in one batch, reselecting an active member, and a direct SQLite insert are all rejected | Unit tests in `test_outreach_policy.py` |
| Invalid-transition protection | Lifecycle steps 5–7: an outcome or completion while Pending, an override without justification, a second acceptance, completion without an outcome or with a stale outcome, and editing a Completed case are all rejected, leaving the case unchanged | Demo step 3 (override without justification) |
| Repeat outreach after a qualifying assessment | Lifecycle step 8: a completed member is absent from Standard Outreach until a newer reassessment, then offered and selectable again | Demo step 4.5 |
| Identical ETL rerun preserves history; changed or reordered snapshot rejected | `test_identical_changed_and_reordered_imports_do_not_touch_history` | Fresh-clone identical rerun |
| Model, band, and rule versions | Import test (one `model_version`, bands from frozen cut points); lifecycle steps 1, 2, and 9 (`outreach-rules-v1`, model version on each assessment) | Operational scoring output; **All assessment fields** expander |
| Historical rank and assessment preservation | Lifecycle step 10: after a reassessment and a full rescore, baseline assessments and completed cases are byte-for-byte unchanged | History tab |
| All-three-model comparison | `test_all_three_models_are_evaluated_on_the_same_holdout` | Fresh-clone training table above; Model evaluation page |
| Explanation and recommendation consistency | Lifecycle step 1 (worklist score, rank, and explanation equal the published row; the case copies the recommendation); step 9 (saved score and recommendation equal an independent preview) | Demo step 2 |
| No clinical-diagnosis framing | `test_recommendations_are_outreach_actions_not_diagnoses` | Page captions and docs state that scores are model estimates, not diagnoses |
| Read-only reporting | Lifecycle step 11: the database dump is identical before and after every reporting call | History tab |
| 10,000-row dataset and runtimes | All integration tests run on the full dataset | [Observed runtimes](#observed-runtimes) |

## Manual checks

| Check | Result |
| --- | --- |
| Fresh clone from GitHub to a running worklist using only the documented commands | Passed |
| Outreach Management page loads on the full database with K = 100 | Passed; 342 safety rows, 100 standard rows |
| Reassessment on the full database shows the previous and new score, band, rank, recommendation, and changed responses | Passed (example: `99.4 (+0.1 from 99.3)`, band `Very High (was Very High)`, rank `343 of 2000`) |
| Model evaluation page compares all three models | Covered by the existing page tests and the demo script |

## Remaining limitations

See [open decisions and limitations](limitations-and-decisions.md). In short:
the contract difference awaits sponsor approval, the recommendation thresholds
are unvalidated, the data is synthetic with a 92% positive label, a skipped
import does not report whether the CSV differed, and runtimes come from a
single machine with no approved target.

Return to the [Milestone 3 plan](README.md).
