"""Read-only History & Reporting views for Outreach Management."""

import sqlite3
from typing import Any

import pandas as pd
import streamlit as st

from mh_risk_outreach.db.outreach import CASE_OUTCOMES
from mh_risk_outreach.db.reporting import (
    RECENT_COMPLETED_LIMIT,
    MemberHistory,
    changed_survey_values,
    load_member_history,
    load_reporting_overview,
    search_completed_cases,
)
from mh_risk_outreach.ui.reassessment import (
    _show_comparison,
    _show_value,
    show_score_change,
)

HISTORY_TAB = "History & Reporting"
HISTORY_VIEW = "history_view"
OVERVIEW = "Overview"
COMPLETED_CASES = "Completed Cases"
MEMBER_HISTORY = "Member History & Comparison"
SEARCH_MEMBER = "history_search_member"
SEARCH_CASE = "history_search_case"
SEARCH_OUTCOMES = "history_search_outcomes"
CASE_DETAILS = "history_case_details"
LOOKUP_MEMBER = "history_lookup_member"
COMPARE_WITH = "history_compare_with"
NOT_SCORED = "Not scored"
NO_REASSESSMENT = "None recorded"
OUTCOME_NOTE = (
    "A recorded outcome describes the outreach contact only. It does not show "
    "that engagement succeeded or that risk changed."
)
READ_ERROR = "The outreach history could not be read. Refresh outreach to try again."


def _parse_id(text: str, label: str) -> int | None:
    """Return a positive SQLite integer ID, None when blank, or raise ValueError."""
    text = text.strip()
    if not text:
        return None
    if text.isascii() and text.isdecimal() and 0 < int(text) < 2**63:
        return int(text)
    raise ValueError(f"Enter a valid {label} using digits.")


def _rank(rank: Any, context: dict[str, Any] | None) -> str:
    if rank is None:
        return "—"
    size = (context or {}).get("cohort_size")
    return f"{rank} of {size}" if size is not None else str(rank)


def _score(status: Any, score: Any) -> str:
    if status == "PendingScoring" or score is None:
        return NOT_SCORED
    return f"{score:.1f}"


def _next_reassessment(case: dict[str, Any]) -> str:
    if case["next_assessment_id"] is None:
        return NO_REASSESSMENT
    return (
        f"Assessment {case['next_assessment_id']} · "
        f"{_score(case['next_scoring_status'], case['next_risk_score'])}"
    )


def _case_table(cases: list[dict[str, Any]], *, member: bool = True) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Case ID": case["case_id"],
                **({"Member ID": case["Member_ID"]} if member else {}),
                "Status": case["status"],
                "Completed at": _show_value(case["completed_at"]),
                "Original recommendation": case["recommended_action"],
                "Accepted action": _show_value(case["accepted_action"]),
                "Recorded outcome": _show_value(case["outcome"]),
                "Next reassessment": _next_reassessment(case),
            }
            for case in cases
        ]
    )


def _overview(db_path: str) -> None:
    overview = load_reporting_overview(db_path)
    for column, (label, value) in zip(
        st.columns(3),
        (
            ("Completed cases", overview.completed_cases),
            ("Manual reassessments", overview.manual_reassessments),
            ("Completed without reassessment", overview.completed_without_reassessment),
        ),
        strict=True,
    ):
        column.metric(label, value)
    if overview.reassessments_pending_scoring:
        st.caption(
            f"{overview.reassessments_pending_scoring} of the manual "
            "reassessments are awaiting scoring."
        )
    if not overview.completed_cases:
        st.info("No outreach cases have been completed yet.")
        return

    st.subheader("Recorded outcomes")
    st.dataframe(
        pd.DataFrame(
            {
                "Recorded outcome": list(overview.outcome_counts),
                "Completed cases": list(overview.outcome_counts.values()),
            }
        ),
        hide_index=True,
    )
    st.caption(OUTCOME_NOTE)
    st.subheader("Recently completed cases")
    st.caption(f"The {RECENT_COMPLETED_LIMIT} most recent completions.")
    st.dataframe(_case_table(overview.recent_completed), hide_index=True)


def _show_details(rows: tuple[tuple[str, Any], ...]) -> None:
    for label, value in rows:
        st.text(f"{label} · {_show_value(value)}")


def _case_details(case: dict[str, Any]) -> None:
    st.subheader(f"Case {case['case_id']} · Member {case['Member_ID']}")
    st.write(
        f"**{case['status']}** · Recorded outcome · {_show_value(case['outcome'])}"
    )
    _show_details(
        (
            ("Original recommendation", case["recommended_action"]),
            ("Recommendation reason", case["recommendation_reason"]),
            ("Accepted action", case["accepted_action"]),
            ("Override justification", case["override_justification"]),
            ("Case created at", case["created_at"]),
            ("Case accepted at", case["accepted_at"]),
            ("Outcome recorded at", case["outcome_recorded_at"]),
            ("Case completed at", case["completed_at"]),
        )
    )
    st.markdown(f"**Originating assessment {case['assessment_id']}**")
    _show_details(
        (
            ("Assessment source", case["assessment_source"]),
            ("Assessment created at", case["assessment_created_at"]),
            ("Risk score (0–100)", _score(case["scoring_status"], case["risk_score"])),
            ("Risk band", case["band_level_priority"]),
            ("Contact rank", _rank(case["rank_priority"], case["rank_context"])),
            ("Model explanation (SHAP)", case["explanation"]),
            ("Operational model", case["operational_model_name"]),
            ("Model version", case["model_version"]),
            ("Recommendation rule version", case["recommendation_rule_version"]),
        )
    )
    if case["next_assessment_id"] is None:
        st.info(
            "No reassessment was recorded after this case, so there is no "
            "later score to compare."
        )
        return
    st.markdown(f"**Next reassessment {case['next_assessment_id']}**")
    _show_details(
        (
            ("Submitted at", case["next_created_at"]),
            (
                "Risk score (0–100)",
                _score(case["next_scoring_status"], case["next_risk_score"]),
            ),
            ("Risk band", case["next_band_level_priority"]),
            (
                "Contact rank",
                _rank(case["next_rank_priority"], case["next_rank_context"]),
            ),
            ("Recommended action", case["next_recommendation_action"]),
        )
    )


def _completed_cases(db_path: str) -> None:
    with st.form("history_case_search", enter_to_submit=True):
        member_column, case_column, outcome_column = st.columns(3)
        member_column.text_input("Member ID", key=SEARCH_MEMBER)
        case_column.text_input("Case ID", key=SEARCH_CASE)
        outcome_column.multiselect(
            "Recorded outcome", CASE_OUTCOMES, key=SEARCH_OUTCOMES
        )
        st.form_submit_button("Search Completed Cases")
    try:
        member_id = _parse_id(st.session_state.get(SEARCH_MEMBER, ""), "Member ID")
        case_id = _parse_id(st.session_state.get(SEARCH_CASE, ""), "Case ID")
    except ValueError as exc:
        st.error(str(exc))
        return
    outcomes = st.session_state.get(SEARCH_OUTCOMES, [])
    cases = search_completed_cases(
        db_path, member_id=member_id, case_id=case_id, outcomes=outcomes
    )
    if not cases:
        filtered = member_id is not None or case_id is not None or outcomes
        st.info(
            "No completed cases match this search."
            if filtered
            else "No outreach cases have been completed yet."
        )
        return

    st.caption(f"{len(cases)} completed case{'s' if len(cases) != 1 else ''}.")
    st.dataframe(_case_table(cases), hide_index=True)
    by_id = {case["case_id"]: case for case in cases}
    if st.session_state.get(CASE_DETAILS) not in by_id:
        st.session_state.pop(CASE_DETAILS, None)
    selected = st.selectbox(
        "Case details",
        list(by_id),
        index=None,
        key=CASE_DETAILS,
        placeholder="Choose a case from the results",
        format_func=lambda item: f"Case {item} · Member {by_id[item]['Member_ID']}",
    )
    if selected is not None:
        _case_details(by_id[selected])


def _score_changes(assessments: list[dict[str, Any]]) -> list[str]:
    """Describe each score against the member's preceding scored assessment."""
    changes, previous = [], None
    for assessment in assessments:
        score = assessment["risk_score"]
        if assessment["scoring_status"] == "PendingScoring" or score is None:
            changes.append(NOT_SCORED)
            continue
        changes.append("—" if previous is None else f"{score - previous:+.1f}")
        previous = score
    return changes


def _assessment_table(assessments: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Assessment ID": assessment["assessment_id"],
                "Source": assessment["source"].capitalize(),
                "Submitted at": assessment["created_at"],
                "Risk score (0–100)": _score(
                    assessment["scoring_status"], assessment["risk_score"]
                ),
                "Change from previous": change,
                "Risk band": _show_value(assessment["band_level_priority"]),
                "Contact rank": _rank(
                    assessment["rank_priority"], assessment["rank_context"]
                ),
                "Recommended action": _show_value(assessment["recommendation_action"]),
            }
            for assessment, change in zip(
                assessments, _score_changes(assessments), strict=True
            )
        ]
    )


def _member_comparison(history: MemberHistory) -> None:
    assessments = history.assessments
    baseline = next(
        (item for item in assessments if item["source"] == "baseline"), assessments[0]
    )
    later = [
        item
        for item in assessments
        if item["assessment_id"] > baseline["assessment_id"]
    ]
    if not later:
        st.info(
            f"No reassessment has been recorded for Member {history.member_id}. "
            "Only the baseline assessment is available."
        )
        return

    by_id = {item["assessment_id"]: item for item in later}
    key = f"{COMPARE_WITH}_{history.member_id}"
    if st.session_state.get(key) not in by_id:
        st.session_state.pop(key, None)
    chosen = st.selectbox(
        "Compare the baseline with",
        list(by_id),
        index=len(by_id) - 1,
        key=key,
        format_func=lambda item: f"Assessment {item} · {by_id[item]['created_at']}",
    )
    after = by_id[chosen]
    show_score_change(baseline, after, show_changed_responses=False)
    changes = changed_survey_values(baseline["inputs"], after["inputs"])
    st.markdown(
        f"**Changed survey responses** · baseline {baseline['assessment_id']} "
        f"→ assessment {after['assessment_id']}"
    )
    if changes:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Field": name.replace("_", " "),
                        "Baseline": _show_value(before),
                        "Later": _show_value(value),
                    }
                    for name, before, value in changes
                ]
            ),
            hide_index=True,
        )
    else:
        st.info("No survey responses changed between these assessments.")
    with st.expander("All assessment details"):
        _show_comparison(baseline, after)


def _member_history(db_path: str) -> None:
    with st.form("history_member_lookup", enter_to_submit=True):
        st.text_input("Member ID", key=LOOKUP_MEMBER)
        st.form_submit_button("Look Up Member")
    try:
        member_id = _parse_id(st.session_state.get(LOOKUP_MEMBER, ""), "Member ID")
    except ValueError as exc:
        st.error(str(exc))
        return
    if member_id is None:
        st.caption("Enter an exact Member ID to see that member's history.")
        return
    try:
        history = load_member_history(member_id, db_path)
    except ValueError as exc:
        st.warning(str(exc))
        return

    st.subheader(f"Member {member_id}")
    if not history.cases and not history.assessments:
        st.info(
            f"Member {member_id} is outside the operational holdout, so it has "
            "no outreach history."
            if history.outside_operational_population
            else f"Member {member_id} has no outreach cases or saved assessments yet."
        )
        return

    st.markdown("**Outreach cases**")
    if history.cases:
        st.dataframe(_case_table(history.cases, member=False), hide_index=True)
        st.caption(OUTCOME_NOTE)
    else:
        st.info(f"Member {member_id} has no outreach cases.")

    st.markdown("**Assessments**")
    st.dataframe(_assessment_table(history.assessments), hide_index=True)
    st.caption(
        "Each row is one saved assessment, oldest first. Change from previous "
        "compares the risk score with the preceding scored assessment. Contact "
        "rank is relative to the cohort scored with each assessment."
    )
    _member_comparison(history)


def show_history(db_path: str) -> None:
    """Render the read-only Overview, Completed Cases, and Member History views."""
    view = st.radio(
        "History view",
        (OVERVIEW, COMPLETED_CASES, MEMBER_HISTORY),
        horizontal=True,
        key=HISTORY_VIEW,
        label_visibility="collapsed",
    )
    try:
        if view == OVERVIEW:
            _overview(db_path)
        elif view == COMPLETED_CASES:
            _completed_cases(db_path)
        else:
            _member_history(db_path)
    except sqlite3.Error:
        st.error(READ_ERROR)
