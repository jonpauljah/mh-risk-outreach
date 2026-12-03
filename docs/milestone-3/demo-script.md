# Milestone 3 — Presentation Demo Script

A 10–12 minute live walkthrough of the complete proof of concept: three-model
comparison, operational scoring, safety review at full capacity, a case with
an override from selection to completion, a scored reassessment with
before/after risk, and read-only history. The [user guide](user-guide.md)
explains each screen in more detail.

## Before the presentation (about 5 minutes)

Use a dedicated demo checkout or a fresh `patients.db`, so the audience starts
from an empty outreach history.

> **Warning:** deleting `patients.db` permanently removes every imported
> record, case, and assessment in that checkout. The prototype has no reset
> workflow. Do this only in a demo copy.

From the project root (PowerShell on Windows: replace `rm -f` with
`Remove-Item -ErrorAction Ignore`):

```bash
rm -f patients.db
uv run python -m mh_risk_outreach.etl.pipeline
uv run python -m mh_risk_outreach.models.train --model logistic_regression
uv run python -m mh_risk_outreach.models.train --model random_forest
uv run python -m mh_risk_outreach.models.train --model xgboost
uv run python -m mh_risk_outreach.scoring --model all
uv run python -m mh_risk_outreach.scoring --operational
```

Retraining is optional if `artifacts/` already holds current models. On the
reference machine these commands took under 2 minutes in total (see
[verification results](verification.md#observed-runtimes)).

Start the app with a small capacity so it fills during the demo:

```bash
# macOS / Linux / Git Bash
MH_RISK_OUTREACH_CAPACITY=3 uv run mh-risk-outreach
```

```powershell
# Windows PowerShell
$env:MH_RISK_OUTREACH_CAPACITY = "3"; uv run mh-risk-outreach
```

Keep the terminal output of the operational scoring command visible. It
prints the model, the version, and the band counts.

## The demo

### 1. The data and the models (2 minutes)

1. **Member records** (home page): 10,000 imported synthetic survey members.
   Rerunning the import is safe; it skips and leaves records and history
   unchanged.
2. **Model evaluation**: the three models (logistic regression, Random Forest,
   XGBoost) are trained on the same 8,000 members and compared on the same
   2,000 held-out members. Point out the **Unflagged held-out cohort** and
   **How well each model ranks members** sections. Safety flags are not model
   inputs. They are reviewed separately.
3. Say why logistic regression is the operational model: ranking similar to
   Random Forest, lowest probability error (Brier), and explanations from
   linear weights. See
   [operational model selection](../ml-spec.md#operational-model-selection-issue-34).
4. Show the terminal: `Operational model: logistic_regression, version: …`
   and the band counts for the 2,000 held-out members. The band boundaries
   are saved with that model version, so rescoring never moves them.

### 2. Worklists and the safety exception (3 minutes)

Open **Outreach Management**. Open **How to use this page, step by step** for
a moment to show the five steps, then close it.

1. Point out **Shared capacity (K) = 3**, **Active cases = 0**,
   **Remaining standard slots = 3**.
2. **Standard Outreach** shows three High or Very High members. For the first
   row, read the score, band, rank, **Recommended action**, and both
   explanations. The recommendation reason names the survey answer that met
   a rule threshold. When several answers qualify, the one with the strongest
   positive SHAP evidence for this member wins, using the same SHAP
   calculation as the model explanation.
3. Choose all three members and click **Create Outreach Cases**. The message
   reads "Created 3 Pending cases." Remaining standard slots drops to 0, and
   the tab now says standard outreach is at capacity.
4. **Safety Review** still lists members with reported self-harm or suicidal
   thoughts. Point out the **Risk band** column: Low and Medium members appear
   here too. Choose one and click **Create Outreach Cases**. It succeeds with
   capacity full, and **Active cases** becomes 4.

Cases are created only when the manager selects members. Generating a
recommendation never creates a case (see the
[contract note](limitations-and-decisions.md#client-contract-difference-manual-case-creation)).

### 3. A case from acceptance to completion (2 minutes)

1. **Active Cases** shows four Pending cases with **Next step: Accept Case**.
2. Choose the first standard case and click **Update Case**.
3. In **Action to accept**, choose a different action. Click **Accept Case**
   with an empty justification. The error explains that an override needs a
   justification. Type one (for example "Member prefers a phone check-in") and
   click **Accept Case** again.
4. Reopen the case. **Original recommendation** and **Accepted action** are
   both shown. Choose **Reached — engaged** and click **Save Outcome**.
5. Reopen and click **Complete Case**. The case leaves Active Cases and
   **Active cases** drops to 3.

### 4. Reassessment with before/after risk (2–3 minutes)

1. Note the Member ID of the case you just completed. Click **Reassess Member**,
   type the ID, and click **Find Member**.
2. Optional: switch **Reassessment mode** to **Demo preview** and choose
   **Sleep difficulty** to show how a preset fills the fields. Nothing is
   saved. Switch back to **Manual reassessment**.
3. Change two or three answers (for example **Sleep Trouble** and
   **Feeling Sad Down**) and click **Save Operational Reassessment**.
4. Walk through the **Risk change** summary: **New risk score** with the
   change from the previous score, **New risk band** with the previous band,
   **New contact rank** in the 2,000-member cohort, the recommended action
   before and after, and **Changed survey responses**. Expand **All assessment
   fields (before and after)** to show the saved model version and ranking
   cohort.
5. Click **Back to Outreach Management**. If the new band is High or Very
   High, the member is eligible for a new standard case again once a slot is
   free. Creating it is still a manual decision.

### 5. History & Reporting (1–2 minutes)

1. **History & Reporting → Overview**: one completed case, its recorded
   outcome, one manual reassessment.
2. **Completed Cases**: search by the Member ID and choose the case in
   **Case details**. It shows the original and accepted action, the override
   justification, the originating assessment, and the **next reassessment**
   with its score.
3. **Member History & Comparison**: look up the same Member ID. The
   **Assessments** table shows the baseline and the reassessment with
   **Change from previous**. The **Risk change** summary compares them.
4. Close by noting that this tab is read-only, and that a recorded outcome
   describes the contact only. It does not show that risk changed because of
   outreach.

## Points to state during the demo

- Scores are model estimates for prioritizing outreach on a synthetic
  dataset. They are not diagnoses or clinical thresholds.
- Safety concerns always go to a person, at any band and at full capacity.
- The recommendation rules and their thresholds are demonstration
  assumptions awaiting sponsor and domain validation.
- The manual case-creation workflow differs from the client contract wording
  and is pending sponsor approval.

## If something goes wrong

| Symptom | Fix |
| --- | --- |
| "Publish scores for the configured operational model" | Rerun `uv run python -m mh_risk_outreach.scoring --operational`, then click **Refresh outreach**. |
| Model evaluation or Risk scoring says a model is missing or outdated | Run the three `models.train` commands above. |
| Capacity shows 100 instead of 3 | The variable was not set in the same terminal. Stop the app (Ctrl+C) and restart it with the command above. |
| Port 8501 already in use | Close the other Streamlit window, or run `uv run streamlit run src/mh_risk_outreach/ui/app.py --server.port 8502`. |

Return to the [Milestone 3 plan](README.md).
