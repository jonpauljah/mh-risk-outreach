# Risk Scoring and Prioritization

## Operational worklist and comparison

Run `uv run python -m mh_risk_outreach.scoring --operational` to replace the
SQLite `operational_scores` worklist for the fixed 2,000 held-out members. The
stratified 80/20 split (seed 42) is reproduced from the original `patients`
rows in member ID order. All 10,000 rows stay in SQLite. The other 8,000
provide the training rows, risk-band fitting scores, and SHAP background.
Model evaluation uses the original inputs for the same 2,000 held-out IDs.
Outreach capacity K limits standard selections under the shared capacity
policy and is configured independently of the size of the operational cohort.

Logistic regression is the default. Set `MH_RISK_OUTREACH_OPERATIONAL_MODEL` to
`logistic_regression`, `random_forest`, or `xgboost` to select the operational
model. Scoring loads its latest trained version. See the
[model selection rationale](ml-spec.md#operational-model-selection-issue-34).

For comparison, `uv run python -m mh_risk_outreach.scoring --model all` refreshes
all three independent `<model>_scores` tables on the held-out rows.
`--model <name>` selects one model, and `--scope all` scores every imported
member in comparison mode. The Model evaluation and Risk scoring pages
continue to compare the three models. The Risk scoring page shows safety
review separately from the model band. Rerun comparison scoring to refresh
older tables.

## Saved bands and contact order

When publishing a model version, training fits seeded K-means with five
centers on scores from the same rows used to fit the model. It saves the four
adjacent midpoints alongside the ordered labels Very Low, Low, Medium,
High, and Very High. The artifact's `metadata.json` records these cut points
and their provenance under `risk_bands` in
`artifacts/<model>/versions/<version>/`. Batch and individual scoring reuse
the saved cut points from the same version used to calculate the score. A
score at a cut point belongs to the higher band. On the 0–100 scale, a
positive score less than `1e-12` below a cut point is treated as equality
to absorb prediction round-off. Retrain legacy
artifacts that lack saved cut points. The Model evaluation page can report
metrics even when the predictions have too few distinct values for five bands.

Band fitting and scoring use the same probability calculation. Logistic
regression uses the same arithmetic for each row at any batch size. Random
Forest adds tree probabilities in a fixed order. Refresh worklists generated
before this scoring change to use the same calculation for the whole cohort.

Either self-harm or suicidal-thought flags set `safety_review_required`. The
score, band, and SHAP reason stay model-derived. Contact rank starts at 1
and orders members requiring safety review first, then by descending score
rounded to 10 decimal places for comparison, then by ascending `Member_ID`.
The comparison precision groups nearly equal scores for tie-breaking. Stored
scores keep their full precision.

## Assessment scoring and historical ranks

A population refresh uses each held-out member's latest finalized assessment
inputs when available, otherwise their imported inputs. A pending reassessment
supplies the latest safety flags. The worklist marks `inputs_pending_scoring`
and records `score_assessment_id` and `safety_assessment_id` when those inputs
come from history. Population scoring leaves assessment history unchanged.
If another refresh publishes while scoring is in progress, the earlier run
leaves that published worklist in place and asks for a rerun.

`mh_risk_outreach.operational.score_operational_member` takes a member ID
and the complete survey input snapshot. It evaluates those inputs with the
worklist's model version and computes the candidate's rank by substituting
the candidate row in the 2,000-member cohort. It returns score, band, rank,
explanation, model, version, cohort rank context, and the recommendation fields
for the persistence API. This calculation leaves the published worklist and
assessment history unchanged. The context records the worklist ID,
scope, size, calculation times, safety-review status, and ordering policy.
Refresh the worklist before ranking with a different operational model
or a new version.

When creating a member's first case without a supplied score,
`mh_risk_outreach.db.outreach.create_case` copies the member's published score,
explanation, and cohort rank context into a baseline assessment. The baseline,
current assessment reference, and case are saved together. The case action
and any supplied recommendation reason and rule version are saved in the
baseline and the case. The member must already have a published worklist score.

The manager form uses
`mh_risk_outreach.operational.submit_operational_reassessment` for a scored
manual save. It checks the assessment ID loaded in the form and recalculates
the held-out cohort with the configured model artifact and its saved bands.
After rechecking the inputs, cohort, and model version, it saves the scored
snapshot, current reference, and updated worklist in one SQLite transaction.
Demo preset edits stay in the form.

Backend callers that save a pending reassessment can call
`mh_risk_outreach.operational.finalize_operational_reassessment` with the latest
pending assessment ID. It reruns scoring and ranking for the 2,000 held-out
members and uses the pending snapshot for that member's score and
recommendation. It archives the score, exact rank context, and recommendation
and publishes the new cohort in one transaction. If supplied, precomputed
recommendation fields must match the
generated values before the transaction can write. The published cohort must
match the configured operational model and current artifact version before the
run. An overlapping
assessment submission, worklist refresh, configured model switch, or artifact
update can invalidate the run. Scoring or write failures preserve the existing
assessment history and worklist. Historical assessments and cases retain the
scores, ranks, and versions recorded when they were created.

Training members cannot receive operational previews or recommendations,
submit or finalize reassessments, or start outreach cases. Changes in
assessments, model versions, and scoring runs leave membership and the
original evaluation inputs intact.

## Recovering an existing database

Run the read-only audit against the existing SQLite file, then refresh its
operational worklist with the configured model.

```bash
uv run python -m mh_risk_outreach.scoring --audit-operational --db patients.db
uv run python -m mh_risk_outreach.scoring --operational --db patients.db
```

The audit reports the published count and flags any published worklist whose
member IDs differ from the holdout, including the old 10,000-row worklist.
Until refresh succeeds, operational previews, reassessment finalization, and
outreach case creation reject that worklist. Safety Review continues to
display live concerns for held-out members with selection disabled. Refresh
atomically replaces `operational_scores` and preserves assessment and case history.

The audit lists out-of-scope assessment and case IDs with their statuses.
Review any reported history. Existing Pending and Accepted cases continue
consuming shared capacity K until resolved through the case process. Out-of-scope
pending assessments stay in history and cannot be finalized. Historical scores
and ranks retain the cohort recorded at the time.

## Outreach recommendation rules

The recommendation engine returns `recommendation_action`,
`recommendation_reason`, and `recommendation_rule_version` from a survey
snapshot. Either reported self-harm or suicidal thoughts selects **Human-led
safety review** at every risk band, including when model evidence is unavailable.
The reason identifies the reported flag or flags.

For routine outreach, a reported value must meet a cutoff in the table. The
qualifying feature with the largest positive SHAP contribution selects the
action. The table order resolves ties and applies when the qualifying features
have no positive evidence. If both behavioral-health triggers qualify with
equal evidence, sadness supplies the reason. The reason names the selected
survey factor and its reported value.

| Default tie order | Action | Qualifying reported value |
| --- | --- | --- |
| 1 | Behavioral-health resource review | Sadness or anxiety of at least 8 on its 0–10 scale |
| 2 | Social-support referral | Social support of at most 3 on its 1–10 scale |
| 3 | Financial/social-services referral | Financial stress of at least 8 on its 1–10 scale |
| 4 | Workplace-support referral | Work stress of at least 8 on its 1–10 scale |
| 5 | Lifestyle/wellness support | Nightly sleep of at most 6 hours |

When no rule qualifies, the action is **General wellness check-in**. A missing
routine measurement supplies no trigger. Action eligibility comes from the
reported factors in the table. Risk score, band, and history can still inform
the manager's review. SHAP evidence describes the model's prediction for this
member. It establishes no causal effect of any factor or intervention. The
displayed score explanation and the recommendation use the same SHAP calculation.

The default `outreach-rules-v1` settings are in
[recommendations.py](../src/mh_risk_outreach/recommendations.py). The cutoffs
and tie order are demonstration assumptions requiring sponsor and domain
validation for outreach use. To try different thresholds or change the
`precedence` tuple, pass a `RecommendationRules` value to the operational API
as `recommendation_rules`. Give changed settings a new version and use the
same configuration when previewing and finalizing an assessment. The engine
reserves `outreach-rules-v1` for the shipped cutoffs and tie order.

```python
from dataclasses import replace

from mh_risk_outreach.operational import finalize_operational_reassessment
from mh_risk_outreach.recommendations import DEFAULT_RECOMMENDATION_RULES

rules = replace(
    DEFAULT_RECOMMENDATION_RULES,
    version="outreach-rules-demo-2",
    social_support_max=4,
)
finalize_operational_reassessment(pending_assessment_id, recommendation_rules=rules)
```

Use `OutreachPolicy.create_cases()` with entries selected from the manager's
worklists. It uses the published cohort's recommendation for a first case
and the current assessment's recommendation for a later case. The batch saves
its baselines and cases together after rechecking eligibility and capacity.
[Outreach eligibility and capacity](milestone-3/architecture-and-workflows.md#outreach-eligibility-and-capacity)

## Issue #16 historical design

The following sections record the initial implementation and its handoff to
the comparison page. Issues #34–#36 cover the operational worklist,
assessment workflows, and recommendations above.

## Deliverable

For each eligible member, produce:

1. a **risk score** from the trained model,
2. a **short, readable reason** for that score (from SHAP), and
3. a **priority** that orders the outreach worklist, with critical indicators
   (self-harm / suicidal thoughts) forced to the top.

These are written to the database so the Prioritization and Recommendation
stages can read them.

## Inputs reused (nothing new needed upstream)

| Need | Already provided by |
| --- | --- |
| A fitted model that bundles preparation | `artifacts/<name>/model.joblib` from [`models/train.py`](../src/mh_risk_outreach/models/train.py) |
| Identical train/score preparation | [`build_preparation_pipeline`](../src/mh_risk_outreach/prepare.py), bundled inside the saved pipeline |
| The 8000/2000 split, reproducible (seed 42) | [`datasets.split_dataset`](../src/mh_risk_outreach/datasets.py) |
| The three models | `REGISTRY` in [`models/__init__.py`](../src/mh_risk_outreach/models/__init__.py) |
| Per-model table pattern to copy | [`db/results.py`](../src/mh_risk_outreach/db/results.py) (`_safe_table`, schema-first + one transaction) |
| Critical-indicator override rule | Already specified in [ml-spec.md](ml-spec.md) Scoring step 4 |

## Decisions

### D1 — Score all three models; score the held-out 2000

Each model is trained on the 8000 training rows (the existing stratified split)
and then scores the **2000 evaluation rows it never saw** — an honest
demonstration rather than scoring rows the model memorised. `split_dataset`
already yields exactly those 8000 / 2000 rows for seed 42, so no new split
logic is added.

The scored set is a parameter (default = the evaluation split) so the same code
can later score *all* eligible members or a fresh batch without change.

> Note: training writes one results row per run today; scoring is a separate,
> additive step that reuses the fitted pipeline. We can either score straight
> from `train_and_evaluate`'s in-memory pipeline or reload the saved
> `model.joblib`; reloading is preferred so a stored score always traces to a
> saved `model_version`.

### D2 — Reasons from SHAP, one explainer per model family

`shap` is added as a dependency. One engine covers all three models:

| Model | Explainer | For the linear model, equals |
| --- | --- | --- |
| `logistic_regression` | `shap.LinearExplainer` | signed weight × (value − training mean) — the exact "top reasons" story already in ml-spec.md |
| `random_forest` | `shap.TreeExplainer` | — |
| `xgboost` | `shap.TreeExplainer` | — |

SHAP returns a signed contribution per **prepared** model column (42 of them)
for each member. To turn those into a reason we:

1. take the contributions that pushed the score **up** (most positive),
2. map each prepared column back to its source feature and a human phrase
   (e.g. `Work_Stress_Level` high → "high work stress"; `Social_Support` low →
   "low social support"; a one-hot column → "employment: unemployed"), and
3. join the top 2–3 into one short sentence stored in `reasoning`.

A small phrase table (feature → how to describe a high / low / set value) lives
with the scoring code. This is the bulk of the new work and the part the issue
calls "turn those contributions into reasons the team can understand."
Since issue #33, self-harm and suicidal-thought flags have no model contribution
or SHAP phrase. The separate safety override still prepends its explicit
"critical indicator" text and moves a flagged member to the top without
changing the model probability. This prefix is an override explanation, not a
model-derived reason.

### D3 — Risk levels via K-means on the scores (5 bands)

Five levels — **Very High, High, Medium, Low, Very Low** — are assigned by
running 1-D K-means (`k=5`, fixed `random_state`) on that model's scores, then
ordering the five clusters by centroid and labelling them Very Low → Very High.

Why K-means rather than fixed cutoffs or fixed percentages:

- It **learns the band boundaries from the data**, which is exactly the issue's
  "without choosing thresholds or priority bands in advance."
- Fixed score cutoffs (e.g. 80–100 = HIGH) are explicitly warned against in
  ml-spec.md: with 92% of rows positive, ~97% land in HIGH and the worklist
  becomes useless.
- It is consistent with ml-spec.md's note that K-means belongs in **member
  segmentation**, not as the classifier — banding scores is exactly that.

Honest caveats (all manageable, all to be documented next to the numbers):

- Scores bunch near the top, so clusters can be uneven / small. Acceptable — it
  reflects the real distribution — but the band sizes must be reported.
- K-means is random-initialised: `random_state` is fixed for reproducibility.
- Bands are computed **per model**, so "High" in one table is not numerically
  the same as "High" in another. Documented, not hidden.
- Quantile bands (e.g. top 10 / 20 / 40 / 20 / 10) are the simple fallback if
  the clusters prove too lopsided to be useful.

### D4 — Priority ordering and the critical-indicator override

Priority is carried by **two columns**: `band_level_priority` (the band label)
and `rank_priority` (a strict numeric order, 1 = contact first).

1. **Critical indicators first.** Any member with `Self_Harm_Thoughts = 1` or
   `Suicidal_Thoughts = 1` is forced to **Very High** in `band_level_priority`
   and sorted above everyone else in `rank_priority`, regardless of model score
   — the safety override already in ml-spec.md. `risk_score` is left at its raw
   model value so the override is visible (a low score but top priority), and
   the `reasoning` text names the critical indicator.
2. Everyone else takes the band their score falls in (D3), ordered by band then
   by raw score within the band.
3. `rank_priority` ties are broken by `risk_score` then `Member_ID` so the order
   is fully reproducible.

### D5 — Output: three tables, one per model

Mirroring the per-model results tables, scoring writes `logistic_regression_scores`,
`random_forest_scores`, and `xgboost_scores` through one shared writer modelled on
`db/results.py`. Re-running a model replaces that table's contents in one
transaction (like `repository.save_records`), so each table holds the current
worklist for its model. Columns:

| Column | Type | Meaning |
| --- | --- | --- |
| `Member_ID` | INTEGER | the member (joins back to `patients`) |
| `model_version` | TEXT | which trained model produced the row (ml-spec versioning rule) |
| `risk_score` | REAL | model probability × 100, 0–100 (raw, never overridden) |
| `band_level_priority` | TEXT | the priority band: Very High … Very Low (K-means, override → Very High) |
| `rank_priority` | INTEGER | numeric contact order, 1 = contact first (override pins criticals to the top) |
| `reasoning` | TEXT | short SHAP-based description of the top drivers |

### D6 — `risk_score` vs `risk_level` vs `priority` (so the three stay distinct)

| Field | What it is | Example |
| --- | --- | --- |
| `risk_score` | continuous model output, 0–100 | `87.4` |
| risk level | the K-means band the score falls in | `High` |
| `priority` | the contact order / tier after the override | `Very High` (critical) or rank `1` |

A member can have a high *score* but be pushed to the top *priority* only by the
override; score and priority are not the same column.

## Planned module layout

```
src/mh_risk_outreach/
  scoring.py          # load model -> risk_score, risk level (K-means), priority
  reasons.py          # SHAP contributions -> readable `reasoning` text
  db/scores.py        # per-model scores table writer (copies db/results.py)
tests/unit/
  test_scoring.py     # see testing plan
docs/
  ml-spec.md          # Scoring / Interpreting / Priority sections updated to SHAP + K-means
```

A CLI entry (`python -m mh_risk_outreach.scoring --model <name>`) scores a model
and writes its table, matching how `models.train` is run today. A Streamlit page
can show the resulting worklist later; not required for this issue.

## Testing plan (mirrors `tests/unit/test_models.py` style)

- Every `risk_score` is in 0–100, exactly one row per scored member.
- A member with a critical indicator always lands at top priority.
- A row with every symptom at maximum scores higher than the same row at zero.
- `reasoning` is non-empty and names real source features.
- A saved → reloaded model produces identical scores (reuses the existing
  determinism guarantee).
- A fixed ~20-row sample keeps the same ranking after a code change (ordering
  stability).
- K-means banding is reproducible for a fixed seed and yields ≤ 5 ordered bands.

## Settled decisions (team review, this branch)

1. **Priority is two columns** — `band_level_priority` (band label) **and**
   `rank_priority` (numeric rank). ✔
2. **`model_version` column is kept** on every table, per the versioning rule. ✔
3. **Table naming:** `<model>_scores`. ✔
4. **K-means `k = 5`** for the five named levels, with quantile bands as the
   documented fallback if clusters prove too lopsided. ✔
5. **Docs/READMEs updated** alongside the implementation (ml-spec.md Scoring /
   Interpreting / Priority, docs index, and the top-level README). ✔

## What shipped

| Piece | File | Role |
| --- | --- | --- |
| Scoring + bands + override + ranks | [`scoring.py`](../src/mh_risk_outreach/scoring.py) | `score_members` builds the worklist; `assign_bands` does the K-means; a `--model <name>\|all --scope evaluation\|all` CLI |
| SHAP → readable reasons | [`reasons.py`](../src/mh_risk_outreach/reasons.py) | `build_reasons`; `LinearExplainer` for LR, `TreeExplainer` for RF/XGBoost; per-feature phrase table |
| Per-model scores table | [`db/scores.py`](../src/mh_risk_outreach/db/scores.py) | `save_member_scores` / `load_member_scores` / `scores_status`; one `<model>_scores` table, replaced per run |
| Tests | [`tests/unit/test_scoring.py`](../tests/unit/test_scoring.py) | score range, dense rank, override, monotonicity, readable reasons, reproducible bands, determinism, round-trip, status |

Verified end to end: all three tables hold 2,000 scored evaluation members, the
342 critical members occupy the top ranks as Very High, and `rank_priority` is a
dense 1..N in each table.

## Handoff to the next issue (DB ↔ Streamlit)

The next issue connects this work to the Milestone 1 database and Streamlit app.
Its storage half is already done here; what it adds is the interface half.

| Next-issue checklist item | State after this branch |
| --- | --- |
| Store scores, reasons, levels, priority, model version | **Done** — `db/scores.py` writes all six columns per `<model>_scores` table |
| Save results against the correct member IDs | **Done** — rows are keyed by `Member_ID` and join back to `patients` |
| A clear way to run scoring / refresh results | **Partly** — the `scoring` CLI exists; a Streamlit "Run / refresh" control is the next issue |
| Display the prioritized table with readable scores, levels, reasons | **To do** — a new Streamlit page, alongside `ui/pages/1_Model_evaluation.py` |
| Handle missing results and failed runs with clear messages | **Primitive ready** — `scores_status(model)` returns `(exists, row_count)` so the page can show "run scoring first" without crashing, mirroring `database_status` |
| Check displayed results match the DB; document the workflow | **To do** — next issue, reading through `load_member_scores` |

Recommended entry point for the next branch: a `ui/pages/2_Member_worklist.py`
that uses `scores_status` + `load_member_scores`, with a button that calls
`scoring.run(model, scope=...)` to refresh.

## Issue #18 update — workflow integration

The Risk scoring page now connects that workflow end to end: **Run** scores the
held-out rows, replaces each selected model's `<model>_scores` table, and loads
the ordered rows back from SQLite for display. The displayed model version and
worklist therefore come from the persisted data. **Reset** clears only the
session display; the database tables remain available to other consumers.
