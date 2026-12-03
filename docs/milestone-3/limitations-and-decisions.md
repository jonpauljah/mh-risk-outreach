# Milestone 3 — Open Decisions, Assumptions, and Limitations

This page records what the proof of concept does **not** establish and the
decisions that still need sponsor or domain approval. It completes the
documentation requirements of
[#43](https://github.com/jonpauljah/mh-risk-outreach/issues/43).

## Client-contract difference: manual case creation

| | |
| --- | --- |
| **Status** | **Pending sponsor approval.** Do not present this as accepted contract compliance until the sponsor approves it in writing. |
| Contract wording | Implies that generating a recommendation creates an outreach case. |
| Implemented workflow | Recommendations are generated for every scored member, but a case exists only after a case manager selects members and clicks **Create Outreach Cases**. |
| Why the team chose it | Outreach capacity is limited (shared K). A person reviews safety concerns, the score, and the recommendation before committing staff time. Automatic creation would fill capacity from the model alone. |
| What was **not** done | No automatic case creation was added to hide the difference. |
| Where it is enforced | `OutreachPolicy.create_cases()` is the only manager path that creates cases. Neither scoring nor reassessment creates one. The integration test checks that no case exists until members are selected. |
| First raised in | [#37](https://github.com/jonpauljah/mh-risk-outreach/issues/37), carried through [#43](https://github.com/jonpauljah/mh-risk-outreach/issues/43). |
| Decision needed | The sponsor approves manual selection, or asks for a change. A change would be new scope beyond Milestone 3. |

Record the sponsor's decision and its date here once it is received.

## Operational model selection

The operational worklist uses **logistic regression** by default. Set
`MH_RISK_OUTREACH_OPERATIONAL_MODEL` to switch to `random_forest` or
`xgboost`. All three models remain available for comparison on the Model
evaluation and Risk scoring pages.

On the unflagged held-out cohort (1,658 members), logistic regression and
Random Forest ranked members similarly. Their PR-AUC was 0.945 and 0.946, and
they found 95 and 96 positive labels in their first 100 members. XGBoost was
lower (0.936, 93 of 100). Logistic regression had the lowest probability
error (Brier 0.074, compared with 0.080 for Random Forest and 0.125 for
XGBoost). Its SHAP explanations come directly from linear weights, which keeps
explanations fast and stable. The 137 unflagged negatives make these
differences noisy. The full comparison is in
[ML spec: safety-flag-free reevaluation](../ml-spec.md#safety-flag-free-model-reevaluation-issue-33)
and [operational model selection](../ml-spec.md#operational-model-selection-issue-34).

## Unvalidated recommendation and workflow assumptions

These values are demonstration settings chosen by the team. None has been
validated by the sponsor or a clinical domain expert. Changing a
recommendation threshold or the tie order requires a new rule version; see
[outreach recommendation rules](../risk-scoring.md#outreach-recommendation-rules).

| Area | Current assumption | Where it lives |
| --- | --- | --- |
| Behavioral-health resource review | Sadness or anxiety ≥ 8 (0–10 scale) | `RecommendationRules` (`outreach-rules-v1`) |
| Social-support referral | Social support ≤ 3 (1–10 scale) | same |
| Financial/social-services referral | Financial stress ≥ 8 (1–10 scale) | same |
| Workplace-support referral | Work stress ≥ 8 (1–10 scale) | same |
| Lifestyle/wellness support | Sleep ≤ 6 hours per night | same |
| Choosing between qualifying actions | Largest positive SHAP contribution wins. Ties, or no positive evidence, fall back to the fixed order above (behavioral first, lifestyle last). Sadness wins a sadness–anxiety tie. | `recommend_action()` |
| No rule qualifies | General wellness check-in | same |
| Safety concerns | Any reported self-harm or suicidal thought → Human-led safety review, at every band and above capacity | `recommend_action()`, `OutreachPolicy` |
| Standard outreach eligibility | Band High or Very High, no safety flag, no active case | `OutreachPolicy` |
| Shared capacity K | 100 active cases by default (`MH_RISK_OUTREACH_CAPACITY`) | `config.py` |
| Contact order | Safety flags first, then score descending (compared at 10 decimal places), then Member ID ascending | `config.RANK_SORT_KEYS` |
| Risk bands | Five bands from K-means (seed 42) on the training members' scores, frozen in each model version | `bands.py`, model artifacts |
| Repeat outreach | A completed member qualifies again only after a newer manual reassessment that still meets the criteria | `OutreachPolicy` |
| Outcome categories | Not reached, Reached — declined, Reached — engaged, Referral completed | `db/outreach.py` |

## Known limitations

### Data and model

- The dataset is synthetic. 92% of members carry the positive label
  (`Has_Mental_Health_Issue`), and that label has no clinical validation.
  Accuracy is not informative; the best ROC-AUC is about 0.65.
- Scores, bands, and recommendations do not establish clinical validity or
  real-world performance. They are not diagnoses, clinical cutoffs, or
  treatment decisions.
- SHAP explains the model's prediction for a member. It does not show that
  any factor or intervention causes risk to change.
- A recorded outreach outcome describes the contact only. The prototype does
  not measure whether outreach changed risk.
- Band counts differ between models because each model's bands are fitted to
  its own training scores. In the reference run, Random Forest placed no
  held-out member in Very Low.

### Data import

- The first import creates the 10,000 member records. Any later import into a
  populated database is skipped before the CSV is read. The command prints
  "Skipped import", and nothing changes: not the records, the assessments, nor
  the cases. This holds whether the CSV is identical, changed, or reordered,
  so changed data can never overwrite history.
- The skip does not compare the CSV with the stored records. A changed file
  produces the same "Skipped import" message as an identical one, with no
  difference report.
- There is no workflow to replace or reset the dataset. Starting over means
  deleting `patients.db`, which also deletes all outreach history.

### Scope and operation

- Only the fixed 2,000 held-out members are scored for outreach. The 8,000
  training members are never offered for outreach.
- Population scoring is a manual command (`scoring --operational`). It does
  not run on a schedule.
- Each saved reassessment rescores and republishes the whole 2,000-member
  cohort. With the default logistic regression model a save took 0.6 s.
  Random Forest explanations took about 3.5 minutes for 2,000 members, so
  choosing Random Forest as the operational model is expected to make every
  save that slow (not measured; see
  [observed runtimes](verification.md#observed-runtimes)).
- The app is a local, single-machine prototype on SQLite with no sign-in, no
  user roles, no audit of who made a change, and no EHR integration.
  Concurrent sessions are guarded by stale-review checks, not by user
  accounts.
- Runtimes were observed on one Windows 11 laptop. No performance target
  (SLA) has been set or approved.

Return to the [Milestone 3 plan](README.md).
