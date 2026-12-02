# Milestone 3 — Case Manager User Guide

This guide explains what to click in **Outreach Management** and what each
screen shows. It assumes the app is already set up and scored. If it is not,
follow the [quick start](../../getting-started.md#quick-start-fresh-computer)
first.

Risk scores are model estimates used to decide who to contact first. They are
not diagnoses. A person creates, updates, and closes every case. The app never
creates a case automatically.

## Open the page

1. Run `uv run mh-risk-outreach` from the project folder. A browser tab opens
   at `http://localhost:8501`.
2. In the left sidebar, click **Outreach Management**.
3. Open **How to use this page, step by step** at the top if you need a
   reminder of these steps.

The three numbers at the top are:

| Number | Meaning |
| --- | --- |
| Shared capacity (K) | Maximum number of open cases (Pending and Accepted) for standard outreach. Default 100. |
| Active cases | Open cases right now, from both worklists. |
| Remaining standard slots | How many more standard cases can be created. Safety cases ignore this limit. |

## Terms used on the screen

| Term | Meaning |
| --- | --- |
| Risk score (0–100) | The operational model's estimate. Higher means higher estimated risk. |
| Risk band | One of five tiers: Very Low, Low, Medium, High, Very High. The boundaries are fixed when the model is trained, so the same score always gets the same band. |
| Contact rank | Order of contact within the 2,000 held-out members. Rank 1 is first. Members with safety concerns are ranked first. Shown as "2 of 2000" in history. |
| Model explanation | The survey answers that pushed this member's score up or down the most (SHAP). |
| Recommended action | The suggested next step from the versioned rules (`outreach-rules-v1`), with a one-line reason. |
| Assessment | One saved snapshot of a member's survey answers and score. The first case saves a **baseline**. Each later save is a **reassessment**. |

## Step 1 — Safety Review

Click the **Safety Review** tab. It lists members whose latest survey reports
self-harm or suicidal thoughts, **at any risk band**. Check this tab first.

- The **Safety concerns** column shows which concern was reported.
- The recommended action is always **Human-led safety review**.
- These cases can be created even when **Remaining standard slots** is 0.
- **Case creation** explains why a row cannot be selected, for example when
  the member already has an active case.

To create cases, choose members in **Members to create cases for** and click
**Create Outreach Cases**. A green message confirms how many Pending cases
were created.

## Step 2 — Standard Outreach

Click the **Standard Outreach** tab. It lists members without safety concerns
whose current band is High or Very High. They are in contact order and the
list is limited to the remaining slots.

Read across a row to see the score, band, rank, recommended action, and both
explanations. Then choose members and click **Create Outreach Cases**. If
another person changed the worklist in the meantime, nothing is saved and an
error asks you to review the refreshed list and select again.

## Step 3 — Active Cases

Click the **Active Cases** tab. The table shows every Pending and Accepted case,
the **Next step** for each one, and the risk score when the case was created.

1. Choose the case in **Case to update** and click **Update Case**.
2. The case screen shows the original recommendation, its reason, and a
   **Next step** hint. **Assessment and case details** shows the score, band,
   rank, model version, and rule version saved with the case.
3. Do the next step:

| Case status | What to do | Result |
| --- | --- | --- |
| Pending | Keep the recommended action, or choose another in **Action to accept** and type an **Override justification**. Click **Accept Case**. | Status becomes Accepted. The original recommendation is kept next to the accepted action. |
| Accepted, no outcome | Choose **Not reached**, **Reached — declined**, **Reached — engaged**, or **Referral completed** and click **Save Outcome**. | The outcome is saved. You can still correct it. |
| Accepted, outcome saved | Check the saved outcome and click **Complete Case**. | The case leaves the active list and its capacity slot is freed. It stays in history. |

After each step the page returns to the refreshed Active Cases list. Click
**Back to Active Cases** to leave a case without changing it.

A recorded outcome describes the contact only. It does not show that
engagement worked or that risk changed.

## Step 4 — Reassess a member and compare scores

Use this when a member's situation has changed. The member needs at least one
case, because the first case saves the baseline assessment.

1. Click **Reassess Member** (above the tabs).
2. Type the **Member ID** and click **Find Member**.
3. The screen shows the member's current assessment. If there is an earlier
   one, the **Risk change** summary appears (see below).
4. Under **Updated survey responses**, change only the answers that are
   different now.
5. Click **Save Operational Reassessment** at the bottom. The member is
   rescored with the same model, and the 2,000-member contact order is updated.

After saving, the top of the screen compares the **previous** and **new**
assessment:

| What you see | How to read it |
| --- | --- |
| **New risk score (0–100)** | The new score. Below it, for example `+6.2 from 81.4`. Red means the score went up, green means it went down. |
| **New risk band** | The new band, with `was High` underneath. |
| **New contact rank** | The new rank, for example `14 of 2000`, with the previous rank underneath. |
| **Recommended action** | `previous action → new action`. |
| **Changed survey responses** | Every answer you changed, as `old → new`. |
| **All assessment fields (before and after)** | Expand it for every saved field side by side, including model version and ranking cohort. |

Each rank is relative to the cohort scored at that time.

**Demo preview** (in **Reassessment mode**) fills the fields from one of
three synthetic scenarios: **Low social support**, **Work stress**, or
**Sleep difficulty**. Nothing is saved in demo mode. Switch back to
**Manual reassessment** to save real changes.

A member whose case is completed is offered again in Standard Outreach only
after a new reassessment that still qualifies (High or Very High). Creating
that case is still your decision.

Click **Back to Outreach Management** to return to the tabs.

## Step 5 — History & Reporting

Click the **History & Reporting** tab. It is read-only, so viewing it never
changes stored records.

- **Overview** shows completed cases, a count for each recorded outcome,
  manual reassessments, completed cases with no later reassessment, and the
  ten most recent completions.
- **Completed Cases** searches by Member ID, Case ID, or outcome. Choose a
  result in **Case details** to see the original and accepted action, the
  override reason, the outcome, the originating assessment, and the **next
  reassessment** after that case (or a note that none was recorded).
- **Member History & Comparison** — type an exact Member ID and click
  **Look Up Member**:
  - **Outreach cases** lists every case for the member.
  - **Assessments** lists every assessment, oldest first, with its score,
    **Change from previous**, band, and rank.
  - **Compare the baseline with** picks a later assessment. The same
    **Risk change** summary shows the baseline score and the later score,
    followed by **Changed survey responses** and all fields.

## Messages you may see

| Message | What to do |
| --- | --- |
| No member records found | Import the dataset: `uv run python -m mh_risk_outreach.etl.pipeline`. |
| Publish scores for the configured operational model | Run `uv run python -m mh_risk_outreach.scoring --operational`, then click **Refresh outreach**. |
| A selected member is no longer eligible… | Someone else changed the worklist. Review the refreshed list and select again. |
| The selection exceeds the current standard outreach capacity | Select fewer standard members, or complete open cases first. |
| …has no saved baseline assessment | Create the member's first case before reassessing. |
| An assessment changed while you were reviewing your edits | Click **Reload Current Assessment** and review again. |

Return to the [Milestone 3 plan](README.md) or the [demo script](demo-script.md).
