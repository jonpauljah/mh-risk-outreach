# Milestone 3 — Technical Architecture and Operational Workflows

This document describes the implemented Milestone 3 architecture: operational
scoring, assessment and case persistence, the outreach workflow, and
reporting. See the [project plan](README.md) for the issue and pull request
behind each part, and [verification results](verification.md) for how it was
checked end to end.

## System Architecture

Python ETL imports all 10,000 synthetic survey records into SQLite `patients`.
The existing deterministic split provides 8,000 original records for model
training, band fitting, and the SHAP background. The 2,000 held-out IDs define
the evaluation and operational populations. Model evaluation reads original
survey inputs and operational scoring can use updated assessment snapshots.
Comparison scoring writes replaceable `<model>_scores` tables and operational
scoring writes a separate `operational_scores` worklist. Streamlit displays
member records, model evaluation, risk scoring, and Outreach Management. See the
[database](../milestone-1/database.md) and [risk-scoring](../risk-scoring.md)
documentation for details.

| Component | Responsibility and status |
| --- | --- |
| `patients` and `<model>_scores` | Imported source records and replaceable model comparison results. [PR #44](https://github.com/jonpauljah/mh-risk-outreach/pull/44) skips any import into a populated table. |
| `risk_assessments` | Append-only input and scoring snapshots (baseline and reassessments). [PR #45](https://github.com/jonpauljah/mh-risk-outreach/pull/45). |
| `member_assessment_state` | Reference to each member's latest submitted assessment, which may be pending. PR #45. |
| `outreach_cases` | Case, originating assessment, recommendation, decisions, and outcome. PR #45. |
| `operational_scores` and `operational_recommendations` | The published 2,000-member worklist and its first-case recommendations for one model version and cohort. [#34](https://github.com/jonpauljah/mh-risk-outreach/issues/34), [#35](https://github.com/jonpauljah/mh-risk-outreach/issues/35), [#36](https://github.com/jonpauljah/mh-risk-outreach/issues/36). |
| `operational.py` | Scores the population and saves scored reassessments with frozen bands and SHAP explanations. |
| `recommendations.py` | Versioned Next Best Action rules with safety precedence ([#36](https://github.com/jonpauljah/mh-risk-outreach/issues/36)). |
| `outreach_policy.py` | Safety and standard worklists, shared capacity K, and transactional case creation ([#37](https://github.com/jonpauljah/mh-risk-outreach/issues/37)). |
| `db/outreach.py` | Case lifecycle: accept, record outcome, complete ([#38](https://github.com/jonpauljah/mh-risk-outreach/issues/38)). |
| `db/reporting.py` | Read-only history and reporting queries ([#42](https://github.com/jonpauljah/mh-risk-outreach/issues/42)). |
| `ui/pages/3_Outreach_management.py`, `ui/reassessment.py`, `ui/history.py` | Streamlit worklists, case form, reassessment, and History & Reporting ([#39](https://github.com/jonpauljah/mh-risk-outreach/issues/39)–[#43](https://github.com/jonpauljah/mh-risk-outreach/issues/43)). |

```mermaid
flowchart LR
    P["Imported patients (10,000)"] --> D["Deterministic 80/20 split"]
    D --> T["Training (8,000)"]
    D --> H["Held-out members (2,000)"]
    T --> V["Model and versioned bands"]
    V --> Q["Model evaluation"]
    H -->|Original survey inputs| Q
    V --> S["Operational scoring"]
    T -->|SHAP background| S
    H --> S
    S --> R["Operational scores (2,000)"]
    R --> N
    H --> N["NBA and safety rules"]
    A[risk_assessments: snapshots] --> S
    A --> N
    M[member_assessment_state] --> A
    N --> E["Outreach eligibility and capacity K"]
    E -->|Manager selects| C[outreach_cases]
    C --> A
    U[Streamlit workflows] --> S
    U --> E
    U --> C
    U --> A
```

Every path in the diagram is implemented. Safety flags are not model inputs
([PR #46](https://github.com/jonpauljah/mh-risk-outreach/pull/46)). They are
read directly from the latest member inputs for Safety Review and contact
order.

## Risk Scoring and Assessment Workflow

1. A manager explicitly runs the operational scoring CLI to refresh the
   worklist for the 2,000 held-out members. Logistic regression is the configurable
   default. All three models remain available for comparison. The scoring
   paths share the five ordered bands saved with each version. See
   [Risk scoring](../risk-scoring.md) for configuration and ordering.
2. Safety flags use the latest member inputs, including pending
   reassessments. A member can require safety review at any model band.
   Flagged members rank first, followed by descending model score compared at
   10 decimal places and ascending member ID for ties.
3. The current worklist uses imported inputs or the latest finalized
   assessment inputs. Population scoring creates no assessment rows. At
   first case creation, the persistence API saves the baseline, current
   reference, and case in one transaction. It uses a supplied score or
   copies the member's row from the published worklist.
4. A manager submits a manual reassessment for a held-out member with a
   baseline. The scorer uses the revised inputs and current operational
   artifact to calculate the new score, band, rank, SHAP explanation and
   recommendation. One transaction appends the scored snapshot and cohort
   context, advances the current reference, and publishes the updated
   worklist. A failed calculation or write leaves all three as they were.
5. Existing backend callers can still save and explicitly finalize
   `PendingScoring` snapshots. During pending scoring, a population refresh
   uses the prior scored inputs for the model and pending inputs for safety
   flags. Earlier snapshots stay in history. An unused scored current
   assessment with a matching stored action can supply a later case.
   Training, evaluation and membership use the original imported survey.

## NBA Recommendation Workflow

Operational preview returns one action, reason, and rule version alongside the
score. Operational scoring prepares first-case recommendations from the
saved `patients` snapshot. A scored reassessment uses the updated survey
snapshot and the same model run for scoring and recommendation. It archives
the recommendation in the assessment, and later cases copy it from their
originating assessment.

The [versioned rules](../risk-scoring.md#outreach-recommendation-rules) give
safety flags precedence across all bands and use structured SHAP contributions
to resolve competing routine actions. The demo cutoffs and tie order require
domain validation. The rules can return safety review with survey inputs alone.
Safety Review shows that recommendation while the current assessment awaits scoring.

## Outreach Eligibility and Capacity

Configure one shared `OutreachPolicy(capacity=K)` for the database. The Streamlit
page reads `MH_RISK_OUTREACH_CAPACITY` at launch and defaults to 100.
`worklists()` returns **Safety Review**, **Standard Outreach**, and the
remaining standard slots. The Streamlit page reads these and the Active Cases
table in one SQLite transaction. Both queues start with the held-out IDs. Safety
Review reads flags directly from the latest saved inputs and can surface an
in-scope concern before a published score is available. A case linked to
those inputs removes that snapshot from the queue. A newer flagged snapshot
appears even while a case for an earlier snapshot is active or the new
snapshot is awaiting scoring.

Standard candidates are unflagged, have no active case, and have a qualifying
High or Very High score in the published cohort for the configured model and
version. Pending and Accepted cases from both queues consume the shared
capacity. The worklist offers the top `max(0, K - active cases)` standard
candidates by current model priority. Safety selections with a current score
can exceed K. A pending assessment's safety flags remain visible while case
creation awaits scoring and any prior active case's completion.

Pass the selected entries to `OutreachPolicy.create_cases(selections)`.
The service rechecks every entry against one worklist snapshot under the
SQLite write lock and returns case IDs in selection order. A stale or
ineligible entry, a duplicate selection, or a failed write rolls back the
whole batch, including its first-case baselines. In a mixed selection,
standard cases fit within the available slots at validation time. Selected
safety cases can take the total above K. `create_case(selection)` uses the
same checks for a single case.

Operational scoring publishes first-case recommendations alongside the scores
in `operational_recommendations`. Older publications fill and save missing
recommendations as needed. The worklist keeps members with a saved
recommendation selectable if another member's recommendation is unavailable.
Case creation reuses the published score and recommendation to save the
first-case baseline. Later cases reuse the recommendation on the finalized
assessment. Completing a case frees a slot.
Repeat standard outreach requires a newer qualifying manual assessment and
continued eligibility. Read-only demo previews leave eligibility unchanged.
The manager-selected flow requires the sponsor approval noted in #37.

If published scores cover a different set of IDs, `requires_score_refresh`
is true. Standard Outreach is empty, and current concerns for held-out members
remain visible in Safety Review while selection is unavailable. See the
[worklist recovery procedure](../risk-scoring.md#recovering-an-existing-database).

## Case Lifecycle

```mermaid
stateDiagram-v2
    [*] --> Pending: commit selected members together
    Pending --> Accepted: accept action (override requires justification)
    Accepted --> Accepted: save outcome
    Accepted --> Completed: complete manually after saving outcome
```

In `mh_risk_outreach.db.outreach`, `select_case_action()` saves a choice while
the case is Pending. An alternative requires a nonblank justification.
Pass the action and justification shown during review as `expected_action`
and `expected_justification` to `accept_case()`. If no action has been selected,
the action for review is the original recommendation. Acceptance compares
both values under the write lock and clears any outcome left on a Pending
case by an older version. The Streamlit form passes the submitted action and
justification as the optional `decision` so SQLite applies the choice and
acceptance in the same transaction. A previously saved action remains available
on that Pending case even if it falls outside the current action list.
The original assessment link, recommendation, explanation, rule version, and
model version stay available for comparison.

`record_case_outcome()` saves one outcome while Accepted. The manager can
correct it before completion. Streamlit passes the previously reviewed outcome
and timestamp to guard against overwriting a newer decision. Supported values
are **Not reached**, **Reached — declined**, **Reached — engaged**, and
**Referral completed**.
Pass the outcome shown during review as `expected_outcome` to `complete_case()`.
Streamlit also passes `expected_outcome_recorded_at`. Completion checks the
reviewed values under the write lock and freezes the case decisions. If a
reviewed value has changed, refresh the case and review it again before
submitting. SQLite stores UTC timestamps for acceptance, outcome recording,
and completion. Invalid decisions leave the stored case unchanged.

`list_active_cases()` returns Pending and Accepted cases. `list_member_history()`
includes Completed cases after their capacity slots are released. Reassessment
and case completion are independent operations.

`db/reporting.py` serves History & Reporting. It opens SQLite with
`mode=ro`, so a report cannot create the database file, add the schema, or
change a record. A missing database or table reads as empty history. A case's
next reassessment is the member's first manual reassessment with a higher
assessment ID than the case's own. This is the same ordering that
repeat-outreach eligibility uses, so a reassessment saved while the case was
still active counts. A reassessment awaiting scoring is listed as not scored
rather than given a score.

## Streamlit Workflows

Outreach Management is available alongside model evaluation and risk scoring.
Use the [getting-started guide](../../getting-started.md) to publish operational
scores and start the app. The page opens with a collapsible **How to use this
page, step by step** guide. Each worklist and the Active Cases list state what
to select and click, and each case shows its next step. The
[user guide](user-guide.md) covers every screen.

| View | Workflow |
| --- | --- |
| Safety Review / Standard Outreach | Review current context, recommendations, and shared capacity. Submit the selected members in a single batch from either worklist. |
| Active Cases | List Pending and Accepted cases with each case's next step and its risk at creation. **Update Case** shows the original recommendation and linked assessment. Accept the recommendation or a justified alternative, save an outcome, and complete the case after reviewing the saved outcome. Each successful change refreshes the active list and capacity. |
| Reassess Member | Look up an exact Member ID, edit and explicitly save updated survey responses, and compare the saved assessments. The **Risk change** summary shows the new score with its change from the previous score, the new and previous band and contact rank, the recommendation before and after, and the changed responses. All fields stay available in an expander. Demo preview fills the same fields from three synthetic scenarios without affecting eligibility. |
| History & Reporting | Read-only. **Overview** shows completed-case and outcome counts, manual reassessments, completed cases without a later reassessment, and recent completions. **Completed Cases** searches by Member ID, Case ID, or outcome and shows the original and accepted action, outcome, and assessment context. **Member History & Comparison** looks up an exact Member ID, lists every case and every assessment with its change from the previous score, and compares the baseline with a later assessment in the same **Risk change** summary, including changed survey responses. |

## Testing and Integration

Unit tests in `tests/unit` cover each component with small fixtures.
`tests/integration/test_milestone3_end_to_end.py` runs the whole system on the
approved 10,000-row dataset with no mocks. The
[verification results](verification.md) map each #43 requirement to its
evidence. Together they:

- Check SQLite foreign keys, immutable history, duplicate prevention, atomic
  baseline/case creation, reassessment pointer updates, and rollback.
- Verify model feature exclusion, artifact versions, stable bands and consistent
  batch/individual scoring, including unchanged historical rank context.
- Test deterministic NBA precedence, rule versions, independent safety signals,
  and pending-scoring behavior.
- Exercise capacity, safety exceptions, repeat eligibility, stale selections,
  concurrent creation, and valid case transitions.
- Validate Streamlit selection, form errors, presets, refresh, reporting counts,
  comparisons and empty states; confirm imported records and completed history
  survive rescoring and application restarts.

Return to the [Milestone 3 plan](README.md) or [documentation index](../README.md).
