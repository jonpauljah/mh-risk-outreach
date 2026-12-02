"""Streamlit outreach worklists and case management."""

import logging
import os
import sqlite3
from collections.abc import Callable
from dataclasses import replace
from hashlib import sha256
from typing import Any

import pandas as pd
import streamlit as st

from mh_risk_outreach.config import (
    DEFAULT_DB_PATH,
    DEFAULT_OUTREACH_CAPACITY,
    DEFAULT_TABLE,
    OUTREACH_CAPACITY_ENV,
)
from mh_risk_outreach.db.outreach import (
    CASE_OUTCOMES,
    accept_case,
    complete_case,
    record_case_outcome,
)
from mh_risk_outreach.db.repository import database_status
from mh_risk_outreach.models.artifacts import DEFAULT_ARTIFACTS_DIR
from mh_risk_outreach.outreach_policy import OutreachCandidate, OutreachPolicy
from mh_risk_outreach.recommendations import OUTREACH_ACTIONS
from mh_risk_outreach.ui.history import HISTORY_TAB, show_history
from mh_risk_outreach.ui.reassessment import (
    REASSESSMENT_VIEW,
    close_reassessment,
    show_reassessment,
)

SCORE_COMMAND = "uv run python -m mh_risk_outreach.scoring --operational"
SAFETY_LABELS = {
    "Self_Harm_Thoughts": "Reported self-harm thoughts",
    "Suicidal_Thoughts": "Reported suicidal thoughts",
}
CREATION_RESULT = "outreach_creation_result"
UPDATE_CASE_ID = "outreach_update_case_id"
CASE_PICKER = "outreach_case_picker"
UPDATE_RESULT = "outreach_update_result"
OUTREACH_TAB = "outreach_tab"
ACTIVE_CASES_TAB = "Active Cases"
GUIDE = """
1. **Safety Review** lists members whose latest survey reports self-harm or
   suicidal thoughts, at any risk band. Review it first. These cases can be
   created even when standard capacity is full.
2. **Standard Outreach** lists High and Very High risk members, highest
   priority first, limited to the remaining slots. Choose members in
   *Members to create cases for* and click **Create Outreach Cases**.
3. **Active Cases** — choose a case and click **Update Case**. Then
   **Accept Case** (choose another action and give a reason to override),
   choose an outcome and click **Save Outcome**, then click **Complete Case**.
4. **Reassess Member** (button above the tabs) — enter the Member ID of a
   member who already has a case, change survey answers, and click
   **Save Operational Reassessment**. The previous and new risk score, band,
   contact rank, and recommendation appear side by side.
5. **History & Reporting** is read-only. **Member History & Comparison**
   shows each member's cases and their earlier and later risk scores.

Risk scores (0–100) are model estimates used to prioritize outreach. They are
not diagnoses, and every case is created and closed by a person.
"""
TAB_HELP = {
    "safety": (
        "Members whose latest survey reports self-harm or suicidal thoughts, at "
        "any risk band. Select members below and click **Create Outreach Cases**. "
        "These cases can exceed the shared capacity."
    ),
    "standard": (
        "Unflagged High and Very High risk members, in contact order (rank 1 "
        "first), limited to the remaining standard slots. Select members below "
        "and click **Create Outreach Cases**."
    ),
}
logger = logging.getLogger(__name__)


def _selection_status(candidate: OutreachCandidate) -> str:
    if candidate.selectable:
        return (
            "Eligible"
            if candidate.recommendation_action is not None
            else "Recommendation unavailable"
        )
    reasons = []
    if candidate.has_active_case:
        reasons.append("Member already has an active case")
    if candidate.pending_scoring:
        reasons.append("Current assessment is awaiting scoring")
    elif candidate.cohort_id is None:
        reasons.append("Current operational score unavailable")
    return ". ".join(reasons) or "Current assessment is ineligible for case creation"


def _candidate_row(candidate: OutreachCandidate) -> dict[str, object]:
    row: dict[str, object] = {"Member ID": candidate.member_id}
    if candidate.safety_flags:
        row["Safety concerns"] = ". ".join(
            SAFETY_LABELS[flag] for flag in candidate.safety_flags
        )
    row.update(
        {
            "Risk score": candidate.risk_score,
            "Risk band": candidate.band,
            "Contact rank": candidate.rank,
            "Recommended action": candidate.recommendation_action,
            "Recommendation explanation": candidate.recommendation_reason,
            "Model explanation": candidate.explanation,
            "Case creation": _selection_status(candidate),
        }
    )
    return row


def _create_cases(
    policy: OutreachPolicy,
    candidates: tuple[OutreachCandidate, ...],
    selection_key: str,
) -> None:
    # The callback receives the candidates from the screen the manager submitted.
    # It runs before the new worklists are loaded for the rerun.
    member_ids = set(st.session_state[selection_key])
    selections = [
        candidate for candidate in candidates if candidate.member_id in member_ids
    ]
    if not selections:
        st.session_state[CREATION_RESULT] = (
            False,
            "Select at least one eligible member.",
        )
        return

    try:
        with st.spinner("Creating outreach cases…"):
            case_ids = policy.create_cases(selections)
    except sqlite3.IntegrityError as exc:
        message = (
            "A selected member or assessment already has a case. Review the refreshed worklist."
            if "UNIQUE constraint failed" in str(exc)
            else "A database conflict prevented the batch from being saved. Please try again."
        )
    except sqlite3.Error:
        message = "The database could not save the batch. Please try again."
    except (SystemExit, TypeError, ValueError) as exc:
        message = str(exc).rstrip(".") + "."
        if "selection is no longer eligible" in message:
            message = (
                "A selected member is no longer eligible or already has an active case. "
                "Review the refreshed worklist and select the members again."
            )
        elif "standard outreach is at capacity" in message:
            message = "The selection exceeds the current standard outreach capacity."
    else:
        count = len(case_ids)
        message = (
            "Created one Pending case."
            if count == 1
            else f"Created {count} Pending cases."
        )
        st.session_state[CREATION_RESULT] = (True, message)
        return
    st.session_state[CREATION_RESULT] = (False, f"No cases were created. {message}")


def _worklist(
    policy: OutreachPolicy,
    candidates: tuple[OutreachCandidate, ...],
    *,
    queue: str,
    empty_message: str,
) -> None:
    st.caption(TAB_HELP[queue])
    if not candidates:
        st.info(empty_message)
        return

    if any(c.selectable and c.recommendation_action is None for c in candidates):
        try:
            with st.spinner("Preparing recommendations…"):
                previews = policy.prepare_recommendations(candidates)
        except (SystemExit, Exception) as exc:
            logger.exception("Could not prepare outreach recommendations")
            st.warning(f"Some recommendations could not be prepared. {exc}")
        else:
            candidates = tuple(
                replace(c, **previews[c.member_id]) if c.member_id in previews else c
                for c in candidates
            )

    st.dataframe(
        pd.DataFrame([_candidate_row(c) for c in candidates]),
        hide_index=True,
        column_config={
            "Risk score": st.column_config.NumberColumn(
                "Risk score (0–100)", format="%.1f"
            ),
        },
    )
    eligible = tuple(
        c for c in candidates if c.selectable and c.recommendation_action is not None
    )
    if not eligible:
        return

    # Clear a draft when an intervening rerun changes the offered snapshots.
    snapshot = sha256(repr(eligible).encode()).hexdigest()
    selection_key = f"outreach_{queue}_members_{snapshot}"
    with st.form(f"outreach_{queue}", clear_on_submit=True, enter_to_submit=False):
        st.multiselect(
            "Members to create cases for",
            [c.member_id for c in eligible],
            key=selection_key,
        )
        st.form_submit_button(
            "Create Outreach Cases",
            type="primary",
            on_click=_create_cases,
            args=(policy, eligible, selection_key),
        )


def _submit_case_update(update: Callable[[], None], success_message: str) -> None:
    try:
        update()
    except sqlite3.Error:
        logger.exception("Could not update outreach case")
        st.session_state[UPDATE_RESULT] = (
            False,
            "The database could not save the case update. Please try again.",
        )
    except ValueError as exc:
        message = str(exc).rstrip(".")
        st.session_state[UPDATE_RESULT] = (
            False,
            message[:1].upper() + message[1:] + ".",
        )
    else:
        st.session_state.pop(UPDATE_CASE_ID, None)
        st.session_state[UPDATE_RESULT] = (True, success_message)
    st.session_state[OUTREACH_TAB] = ACTIVE_CASES_TAB


def _next_step(case: dict[str, Any]) -> str:
    if case["status"] == "Pending":
        return "Accept Case"
    if case["outcome"] is None or case["outcome_recorded_at"] is None:
        return "Save Outcome"
    return "Complete Case"


NEXT_STEP_HELP = {
    "Accept Case": (
        "Keep the recommended action or choose another one (an override needs a "
        "justification), then click **Accept Case**."
    ),
    "Save Outcome": "Choose what happened on contact, then click **Save Outcome**.",
    "Complete Case": (
        "Check the saved outcome above, then click **Complete Case**. To correct "
        "it first, choose another outcome and click **Save Outcome**."
    ),
}


def _risk_at_creation(case: dict[str, Any]) -> str:
    score = case["risk_score"]
    if case["scoring_status"] != "Scored" or score is None:
        return "Not scored"
    return f"{score:.1f} of 100 · {case['band_level_priority']} band"


def _case_form(policy: OutreachPolicy, case: dict[str, Any]) -> None:
    case_id = case["case_id"]
    recommended = case["recommended_action"]
    selected = case["selected_action"]
    justification = case["override_justification"]
    saved_outcome = case["outcome"]
    recorded_at = case["outcome_recorded_at"]

    st.subheader(f"Case {case_id} · Member {case['Member_ID']}")
    st.write(f"**{case['status']}** · Assessment {case['assessment_id']}")
    st.caption(f"Next step · {NEXT_STEP_HELP[_next_step(case)]}")
    for label, value in (
        ("Risk when the case was created", _risk_at_creation(case)),
        ("Original recommendation", recommended),
        ("Recommendation reason", case["recommendation_reason"]),
        ("Selected action", selected),
        ("Accepted action", case["accepted_action"]),
        ("Saved override justification", justification),
        ("Saved outcome", saved_outcome),
    ):
        st.text(f"{label} · {value if value is not None else '—'}")

    with st.expander("Assessment and case details"):
        for label, field in (
            ("Assessment source", "source"),
            ("Assessment created at", "assessment_created_at"),
            ("Scoring status", "scoring_status"),
            ("Operational model", "operational_model_name"),
            ("Model version", "model_version"),
            ("Recommendation rule version", "recommendation_rule_version"),
            ("Risk score (0–100)", "risk_score"),
            ("Risk band", "band_level_priority"),
            ("Contact rank", "rank_priority"),
            ("Case created at", "created_at"),
            ("Case accepted at", "accepted_at"),
            ("Outcome recorded at", "outcome_recorded_at"),
        ):
            value = case[field]
            st.text(f"{label} · {value if value is not None else '—'}")

    # When another session changes the case, discard drafts from the older review.
    snapshot = sha256(repr(case).encode()).hexdigest()
    form_key = f"outreach_case_{case_id}_{snapshot}"
    if case["status"] == "Pending":
        default_action = selected if selected is not None else recommended
        actions = list(dict.fromkeys((recommended, *OUTREACH_ACTIONS, default_action)))
        action_key = f"{form_key}_action"
        justification_key = f"{form_key}_justification"
        with st.form(form_key, enter_to_submit=False):
            st.selectbox(
                "Action to accept",
                actions,
                index=actions.index(default_action),
                key=action_key,
            )
            st.text_area(
                "Override justification",
                value=justification or "",
                help="Required when accepting an alternative to the original recommendation.",
                key=justification_key,
            )
            st.form_submit_button(
                "Accept Case",
                type="primary",
                on_click=_submit_case_update,
                args=(
                    lambda: accept_case(
                        case_id,
                        policy.db_path,
                        expected_action=default_action,
                        expected_justification=justification,
                        decision=(
                            st.session_state[action_key],
                            st.session_state[justification_key],
                        ),
                    ),
                    f"Accepted case {case_id}.",
                ),
            )
    else:
        outcome_key = f"{form_key}_outcome"

        def save_outcome() -> None:
            outcome = st.session_state[outcome_key]
            if outcome is None:
                raise ValueError("Choose an outreach outcome before saving")
            record_case_outcome(
                case_id,
                outcome,
                policy.db_path,
                reviewed_outcome=(saved_outcome, recorded_at),
            )

        with st.form(form_key, enter_to_submit=False):
            st.selectbox(
                "Outreach outcome",
                CASE_OUTCOMES,
                index=CASE_OUTCOMES.index(saved_outcome)
                if saved_outcome in CASE_OUTCOMES
                else None,
                key=outcome_key,
            )
            st.form_submit_button(
                "Save Outcome",
                type="primary",
                on_click=_submit_case_update,
                args=(
                    save_outcome,
                    f"Saved outcome for case {case_id}.",
                ),
            )
        st.button(
            "Complete Case",
            disabled=saved_outcome is None or recorded_at is None,
            help="Completes the case with the saved outcome shown above.",
            on_click=_submit_case_update,
            args=(
                lambda: complete_case(
                    case_id,
                    policy.db_path,
                    expected_outcome=saved_outcome,
                    expected_outcome_recorded_at=recorded_at,
                ),
                f"Completed case {case_id}.",
            ),
        )


def _active_cases(policy: OutreachPolicy, cases: list[dict[str, Any]]) -> None:
    result = st.session_state.pop(UPDATE_RESULT, None)
    if result:
        success, message = result
        (st.success if success else st.error)(message)

    by_id = {case["case_id"]: case for case in cases}
    open_id = st.session_state.get(UPDATE_CASE_ID)
    if open_id in by_id:
        if st.button("Back to Active Cases"):
            del st.session_state[UPDATE_CASE_ID]
            st.rerun()
        _case_form(policy, by_id[open_id])
        return
    if open_id is not None:
        st.session_state.pop(UPDATE_CASE_ID)
        st.info(f"Case {open_id} is no longer active.")
    if not cases:
        st.info("There are no active outreach cases.")
        return

    st.caption(
        "Pending and Accepted cases. Choose a case and click **Update Case** to "
        "take its next step. Completing a case frees its capacity slot."
    )
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Case ID": case["case_id"],
                    "Member ID": case["Member_ID"],
                    "Status": case["status"],
                    "Next step": _next_step(case),
                    "Risk at creation": _risk_at_creation(case),
                    "Recommended action": case["recommended_action"],
                    "Accepted action": case["accepted_action"],
                }
                for case in cases
            ]
        ),
        hide_index=True,
    )
    case_id = st.selectbox(
        "Case to update",
        list(by_id),
        index=None,
        key=CASE_PICKER,
        format_func=lambda item: f"Case {item} · Member {by_id[item]['Member_ID']}",
    )

    def open_case() -> None:
        st.session_state[UPDATE_CASE_ID] = st.session_state[CASE_PICKER]
        st.session_state[OUTREACH_TAB] = ACTIVE_CASES_TAB

    st.button("Update Case", disabled=case_id is None, on_click=open_case)


def main() -> None:
    st.set_page_config(page_title="Outreach Management", layout="wide")
    st.title("Outreach Management")
    st.caption(
        "Model scores estimate risk. Review the recommendation and member context before creating a case."
    )
    with st.expander("How to use this page, step by step"):
        st.markdown(GUIDE)
    st.button("Refresh outreach")

    result = st.session_state.pop(CREATION_RESULT, None)
    if result:
        success, message = result
        (st.success if success else st.error)(message)

    try:
        capacity = int(
            os.environ.get(OUTREACH_CAPACITY_ENV, str(DEFAULT_OUTREACH_CAPACITY))
        )
        policy = OutreachPolicy(
            capacity, db_path=DEFAULT_DB_PATH, artifacts_dir=DEFAULT_ARTIFACTS_DIR
        )
    except ValueError:
        st.error(f"Set {OUTREACH_CAPACITY_ENV} to a nonnegative integer.")
        return

    try:
        _, rows = database_status(policy.db_path, DEFAULT_TABLE)
        worklists, cases = policy.dashboard() if rows else (None, [])
    except (sqlite3.Error, ValueError):
        st.error(
            "The outreach database could not be read. Refresh outreach to try again."
        )
        return

    if st.session_state.get(REASSESSMENT_VIEW):
        st.button("Back to Outreach Management", on_click=close_reassessment)
        show_reassessment(
            policy,
            worklists.scoring_issue if worklists else "Import member records first.",
        )
        return

    if worklists:
        for column, (label, value) in zip(
            st.columns(3),
            (
                ("Shared capacity (K)", policy.capacity),
                ("Active cases", worklists.active_cases),
                ("Remaining standard slots", worklists.standard_slots),
            ),
            strict=True,
        ):
            column.metric(label, value)
        if worklists.scoring_issue:
            st.warning(
                f"{worklists.scoring_issue} Run `{SCORE_COMMAND}` when the model is ready."
            )
    else:
        st.warning(
            "No member records found. Run `uv run python -m mh_risk_outreach.etl.pipeline` to import them."
        )

    if st.button("Reassess Member"):
        st.session_state[REASSESSMENT_VIEW] = True
        st.rerun()

    safety, standard, active, history = st.tabs(
        ["Safety Review", "Standard Outreach", ACTIVE_CASES_TAB, HISTORY_TAB],
        key=OUTREACH_TAB,
        on_change="rerun",
    )
    with safety:
        _worklist(
            policy,
            worklists.safety_review if worklists else (),
            queue="safety",
            empty_message="There are no unreviewed safety concerns.",
        )
    with standard:
        _worklist(
            policy,
            worklists.standard_outreach if worklists else (),
            queue="standard",
            empty_message=(
                "Standard outreach is at capacity."
                if worklists and worklists.standard_slots == 0
                else "There are no eligible standard outreach candidates."
            ),
        )
    with active:
        _active_cases(policy, cases)
    with history:
        show_history(policy.db_path)


main()
