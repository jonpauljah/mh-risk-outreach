# Milestone 3 — Project Plan and Implementation Overview

## Milestone Overview

This proof of concept uses a synthetic mental health survey to support human
outreach decisions. The existing Python application imports member records into
SQLite and provides Streamlit views for records, model evaluation, and risk
scoring. See the [dataset](../milestone-1/dataset.md), [ML specification](../ml-spec.md),
and [current risk-scoring design](../risk-scoring.md) for the baseline.

Milestone 3 aims to turn predictions into a manageable outreach workflow:
preserve assessment history, recommend actions, let a manager select and track
cases, and report outcomes. The [architecture and workflows](architecture-and-workflows.md)
describe the data flow. The progress table links each issue to the pull
request that delivered it.

## Objectives and Scope

- Preserve the approved imported dataset and stable member identities.
- Train models, fit risk bands, and build the SHAP background from 8,000
  original training members. Use the same 2,000 held-out IDs for evaluation
  and for all operational scoring, recommendations, reassessments, and
  outreach. Keep all 10,000 imported members in SQLite.
- Select one operational model using the three-model evaluation; assign stable,
  model-derived risk bands and separate safety review from model predictions.
- Keep on-demand assessment history and support explicit manual reassessment.
- Generate explainable, versioned Next Best Action (NBA) recommendations.
- Prioritize Safety Review and Standard Outreach within shared capacity, with
  manager-selected case creation and an explicit safety exception.
- Track cases from Pending through Accepted to Completed; retain decisions,
  outcomes, timestamps, and historical context.
- Provide Streamlit worklists, case management, reassessment, and read-only
  reporting and member comparisons.

## Case Manager User Stories

These stories describe the outreach workflow and its intended value. The
[user guide](user-guide.md) shows how each one is done in the app.

- As a case manager, I want to run population scoring when I choose, so that I
  can review an updated outreach worklist.
- As a case manager, I want to see safety concerns separately from model risk
  bands, including concerns in newly submitted inputs, so that I can review them
  even when standard outreach capacity is full.
- As a case manager, I want to see eligible members, available capacity, and an
  explained Next Best Action, so that I can select which outreach cases to create.
- As a case manager, I want to accept a recommendation or record a justified
  alternative, so that my decision and the original recommendation are retained.
- As a case manager, I want to record an outcome and manually complete an accepted
  case, so that active work and completed history remain accurate.
- As a case manager, I want to submit updated survey information without changing
  the imported record, so that the member has a new assessment while prior
  assessments and cases remain available. I can see when scoring is pending.
- As a case manager, I want to review a member's assessments and completed cases,
  so that I can compare available results without assuming outreach changed risk.

## Implementation Progress

Status below describes implementation progress. Dependencies are a logical
implementation guide.

| Issue | Objective | Main dependencies | Implementation status |
| --- | --- | --- | --- |
| [#31](https://github.com/jonpauljah/mh-risk-outreach/issues/31) | Protect initial import and member identity | Existing ETL | **Merged:** [PR #44](https://github.com/jonpauljah/mh-risk-outreach/pull/44) skips reimports into populated `patients`. |
| [#32](https://github.com/jonpauljah/mh-risk-outreach/issues/32) | Assessment and case persistence | Coordinate #31 | **Merged:** [PR #45](https://github.com/jonpauljah/mh-risk-outreach/pull/45) implements assessment and case storage operations. |
| [#33](https://github.com/jonpauljah/mh-risk-outreach/issues/33) | Exclude safety flags and reevaluate three models | Existing ML pipeline | **Merged:** [PR #46](https://github.com/jonpauljah/mh-risk-outreach/pull/46) removes safety flags from model predictors and reevaluates all three models. |
| [#34](https://github.com/jonpauljah/mh-risk-outreach/issues/34) | Operational model and stable bands | #33, #32 | [PR #47](https://github.com/jonpauljah/mh-risk-outreach/pull/47) adds versioned bands and operational scoring. The corrected scope is the 2,000 held-out members. |
| [#35](https://github.com/jonpauljah/mh-risk-outreach/issues/35) | Current and historical assessments | #32, #34 | [PR #48](https://github.com/jonpauljah/mh-risk-outreach/pull/48) integrates first-case baselines and explicit reassessment finalization. The fixed 2,000-member holdout supersedes the earlier population scope in #35. |
| [#36](https://github.com/jonpauljah/mh-risk-outreach/issues/36) | Deterministic NBA rules | #33–#35 | [PR #50](https://github.com/jonpauljah/mh-risk-outreach/pull/50) integrates [versioned rules](../risk-scoring.md#outreach-recommendation-rules) with operational assessment scoring. |
| [#37](https://github.com/jonpauljah/mh-risk-outreach/issues/37) | Eligibility, safety, capacity | #35, #36 | [PR #51](https://github.com/jonpauljah/mh-risk-outreach/pull/51) implements both worklists, configurable shared capacity K, and transactional creation checks. |
| [#38](https://github.com/jonpauljah/mh-risk-outreach/issues/38) | Case lifecycle | #32, #37; #35, #36 | [PR #52](https://github.com/jonpauljah/mh-risk-outreach/pull/52) persists case acceptance, outcomes, and completion. |
| [#39](https://github.com/jonpauljah/mh-risk-outreach/issues/39) | Worklists and case creation UI | #37, #38 | [PR #53](https://github.com/jonpauljah/mh-risk-outreach/pull/53) adds Safety Review, Standard Outreach, and Active Cases. |
| [#40](https://github.com/jonpauljah/mh-risk-outreach/issues/40) | Active case management UI | #38, #39 | [PR #54](https://github.com/jonpauljah/mh-risk-outreach/pull/54) adds action acceptance, outcome recording, and case completion. |
| [#41](https://github.com/jonpauljah/mh-risk-outreach/issues/41) | Manual reassessment and demo presets | #34–#40 | [PR #55](https://github.com/jonpauljah/mh-risk-outreach/pull/55) adds an atomic scored submission, assessment comparisons, and three editable demo presets. |
| [#42](https://github.com/jonpauljah/mh-risk-outreach/issues/42) | Read-only history and comparisons | #38, #39, #41 | **Merged:** [PR #56](https://github.com/jonpauljah/mh-risk-outreach/pull/56) adds the History & Reporting tab with Overview, Completed Cases search, and Member History & Comparison through read-only SQLite queries. |
| [#43](https://github.com/jonpauljah/mh-risk-outreach/issues/43) | Validate and document the proof of concept | #31–#42 | End-to-end integration tests on the 10,000-row dataset, a recorded fresh-clone run with runtimes, the user guide, the demo script, and the limitations and open decisions. Outreach Management now shows step-by-step guidance and a previous-versus-new **Risk change** summary. |

## Milestone 3 Documents

| Document | Use it to |
| --- | --- |
| [Getting started](../../getting-started.md#quick-start-fresh-computer) | Set up a fresh computer and run every command |
| [User guide](user-guide.md) | Learn what to click in Outreach Management and how to read previous and new risk scores |
| [Demo script](demo-script.md) | Run the 10–12 minute presentation demo |
| [Verification results](verification.md) | See the tests, the fresh-clone run, observed runtimes, and how each requirement was checked |
| [Open decisions and limitations](limitations-and-decisions.md) | Review the contract difference, unvalidated recommendation assumptions, the model choice, and known limits |
| [Architecture and workflows](architecture-and-workflows.md) | Understand the data flow, tables, and lifecycle |

## Remaining Work

Implementation and verification for Milestone 3 are complete. One decision
remains outside the code: the sponsor must approve the manager-driven case
creation flow, because the client contract wording describes a different
workflow. Until then it is tracked as
[pending sponsor approval](limitations-and-decisions.md#client-contract-difference-manual-case-creation)
and must not be presented as accepted contract compliance.

## Milestone Deliverables

- A working manager-driven outreach flow from population scoring and separate
  safety review through recommendations, selected cases, outcomes, and history.
- Tests for database relationships and rollback, stable scoring, deterministic
  rules, eligibility and capacity, case transitions, and Streamlit workflows.
- Demonstrations of first-case baseline creation, a safety exception at capacity,
  an override and completed case, an atomic scored reassessment, a demo
  preset, and history with and without a later assessment.
- Updated user guidance, verified results and limitations, and presentation
  material explaining the decisions and demonstration.

## Limitations and Scope Boundaries

The 10,000-row synthetic dataset and this local proof of concept do not establish
clinical validity or real-world performance. Outputs support human decisions;
they are not diagnoses, clinical thresholds, or automated treatment. The scope
does not add model families, automated treatment, or another database. Rule
thresholds and workflow assumptions require sponsor/domain validation. The
full list is in [open decisions and limitations](limitations-and-decisions.md).

Return to the [documentation index](../README.md).
