"""Review saved assessments and explicitly submit manual reassessments."""

import sqlite3
from typing import Any

import streamlit as st

from mh_risk_outreach import operational
from mh_risk_outreach.config import BINARY_FLAGS, FEATURES, INTEGER_SCORES, REAL_HOURS
from mh_risk_outreach.db.assessments import get_assessment, load_reassessment_comparison
from mh_risk_outreach.db.reporting import changed_survey_values
from mh_risk_outreach.outreach_policy import OutreachPolicy
from mh_risk_outreach.prepare import ONE_HOT_CATEGORIES, ORDINAL_CATEGORIES

REASSESSMENT_VIEW = "outreach_reassessment_view"
MEMBER_INPUT = "reassessment_member_input"
MEMBER_ID = "reassessment_member_id"
COMPARISON = "reassessment_comparison"
DRAFT = "reassessment_draft"
ERROR = "reassessment_error"
SAVED = "reassessment_saved"
MODE = "reassessment_mode"
PRESET = "reassessment_preset"
MANUAL = "Manual reassessment"
DEMO = "Demo preview"
DEMO_PRESETS: dict[str, dict[str, int | float]] = {
    "Low social support": {"Social_Support": 3, "Loneliness": 8, "Feel_Understood": 3},
    "Work stress": {
        "Work_Stress_Level": 9,
        "Work_Life_Balance": 3,
        "Job_Satisfaction": 3,
    },
    "Sleep difficulty": {"Sleep_Trouble": 8, "Sleep_Hours_Night": 5.0, "Fatigue": 8},
}
SURVEY_CHOICES = {**ORDINAL_CATEGORIES, **ONE_HOT_CATEGORIES}
NOT_SCORED = "Not scored"
SCORE_NOTE = (
    "A higher score means higher estimated risk for outreach priority. "
    "Scores are model estimates, not diagnoses."
)

ASSESSMENT_DETAILS = {
    "Assessment ID": "assessment_id",
    "Assessment source": "source",
    "Submitted at": "created_at",
    "Scoring status": "scoring_status",
    "Risk score (0–100)": "risk_score",
    "Risk band": "band_level_priority",
    "Contact rank": "rank_priority",
    "Model explanation (SHAP)": "explanation",
    "Recommended action": "recommendation_action",
    "Recommendation explanation": "recommendation_reason",
    "Recommendation rule version": "recommendation_rule_version",
    "Operational model": "operational_model_name",
    "Model version": "model_version",
    "Scored at": "scored_at",
}
RANK_DETAILS = {
    "Ranking cohort": "cohort_id",
    "Cohort size": "cohort_size",
    "Ranking scope": "scope",
    "Rank calculated at": "calculated_at",
    "Cohort calculation time": "cohort_calculated_at",
    "Safety review required": "safety_review_required",
    "Ranking order": "ordering",
}


def _reset_draft() -> None:
    st.session_state[DRAFT] = st.session_state.get(DRAFT, 0) + 1
    st.session_state.pop(ERROR, None)


def _change_mode() -> None:
    st.session_state.pop(PRESET, None)
    if st.session_state.get(MODE) == MANUAL:
        st.session_state.pop(COMPARISON, None)
    _reset_draft()


def _reload_comparison() -> None:
    st.session_state.pop(COMPARISON, None)
    st.session_state.pop(SAVED, None)
    _change_mode()


def close_reassessment() -> None:
    for key in (REASSESSMENT_VIEW, MEMBER_INPUT, MEMBER_ID, MODE):
        st.session_state.pop(key, None)
    _reload_comparison()


def _find_member() -> None:
    st.session_state.pop(MEMBER_ID, None)
    _reload_comparison()
    member_input = st.session_state[MEMBER_INPUT].strip()
    if not member_input:
        st.session_state[ERROR] = "Enter a Member ID."
        return
    try:
        if not member_input.isascii() or not member_input.isdecimal():
            raise ValueError
        member_id = int(member_input)
        if not 0 < member_id < 2**63:
            raise ValueError
    except ValueError:
        st.session_state[ERROR] = "Enter a valid Member ID using digits."
        return
    st.session_state[MEMBER_ID] = member_id


def _show_value(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, list):
        return ", ".join(map(str, value))
    return str(value)


def _assessment_values(assessment: dict[str, Any] | None) -> list[str]:
    assessment = assessment or {}
    rank = assessment.get("rank_context") or {}
    inputs = assessment.get("inputs") or {}
    return [
        *(_show_value(assessment.get(field)) for field in ASSESSMENT_DETAILS.values()),
        *(_show_value(rank.get(field)) for field in RANK_DETAILS.values()),
        *(_show_value(inputs.get(field)) for field in FEATURES),
    ]


def _show_comparison(previous: dict[str, Any] | None, current: dict[str, Any]) -> None:
    st.dataframe(
        {
            "Field": [
                *ASSESSMENT_DETAILS,
                *RANK_DETAILS,
                *(field.replace("_", " ") for field in FEATURES),
            ],
            "Before": _assessment_values(previous),
            "After": _assessment_values(current),
        },
        hide_index=True,
    )


def _scored_value(assessment: dict[str, Any]) -> float | None:
    if assessment.get("scoring_status") != "Scored":
        return None
    score = assessment.get("risk_score")
    return None if score is None else float(score)


def _rank_text(assessment: dict[str, Any]) -> str:
    rank = assessment.get("rank_priority")
    if rank is None:
        return "—"
    size = (assessment.get("rank_context") or {}).get("cohort_size")
    return f"{rank} of {size}" if size is not None else str(rank)


def show_score_change(
    before: dict[str, Any],
    after: dict[str, Any],
    *,
    show_changed_responses: bool = True,
) -> None:
    """Summarize the previous and new risk score, band, rank, and recommendation."""
    st.markdown(
        f"**Risk change · assessment {before['assessment_id']} "
        f"→ assessment {after['assessment_id']}**"
    )
    previous_score, new_score = _scored_value(before), _scored_value(after)
    score_column, band_column, rank_column = st.columns(3)
    if new_score is None:
        score_column.metric(
            "New risk score (0–100)",
            NOT_SCORED,
            f"was {_score_text(previous_score)}",
            delta_color="off",
            delta_arrow="off",
        )
    elif previous_score is None:
        score_column.metric("New risk score (0–100)", f"{new_score:.1f}")
    else:
        change = round(new_score - previous_score, 1)
        score_column.metric(
            "New risk score (0–100)",
            f"{new_score:.1f}",
            f"{change:+.1f} from {previous_score:.1f}",
            # A higher score means higher estimated risk, so show increases in red.
            delta_color="inverse" if change else "off",
            delta_arrow="auto" if change else "off",
        )
    band_column.metric(
        "New risk band",
        _show_value(after.get("band_level_priority")),
        f"was {_show_value(before.get('band_level_priority'))}",
        delta_color="off",
        delta_arrow="off",
    )
    rank_column.metric(
        "New contact rank",
        _rank_text(after),
        f"was {_rank_text(before)}",
        delta_color="off",
        delta_arrow="off",
        help="Rank 1 is contacted first. Each rank is relative to the cohort "
        "scored with that assessment.",
    )
    st.text(
        "Recommended action · "
        f"{_show_value(before.get('recommendation_action'))} → "
        f"{_show_value(after.get('recommendation_action'))}"
    )
    if show_changed_responses:
        changes = [
            f"{field.replace('_', ' ')} {_show_value(old)} → {_show_value(new)}"
            for field, old, new in changed_survey_values(
                before.get("inputs") or {}, after.get("inputs") or {}
            )
        ]
        st.text(
            "Changed survey responses · " + ("; ".join(changes) if changes else "none")
        )
    st.caption(SCORE_NOTE)


def _score_text(score: float | None) -> str:
    return NOT_SCORED if score is None else f"{score:.1f}"


def _show_all_fields(
    previous: dict[str, Any] | None, current: dict[str, Any], *, expanded: bool
) -> None:
    with st.expander("All assessment fields (before and after)", expanded=expanded):
        _show_comparison(previous, current)


def _submit(
    policy: OutreachPolicy,
    member_id: int,
    assessment_id: int,
    scoring_status: str,
    inputs: dict[str, Any],
    fields: dict[str, str],
    large_integers: set[str],
) -> None:
    if (
        not st.session_state.get(REASSESSMENT_VIEW)
        or st.session_state.get(MODE) != MANUAL
    ):
        return
    st.session_state.pop(ERROR, None)
    st.session_state.pop(SAVED, None)
    try:
        edits = {}
        for field, key in fields.items():
            value = st.session_state[key]
            if field in large_integers:
                try:
                    value = int(value)
                except ValueError:
                    raise ValueError(
                        f"{field.replace('_', ' ')} must be an integer."
                    ) from None
            if value != inputs[field]:
                edits[field] = value
        with st.spinner("Scoring reassessment…"):
            saved_id = operational.submit_operational_reassessment(
                member_id,
                edits,
                expected_assessment_id=assessment_id,
                expected_scoring_status=scoring_status,
                db_path=policy.db_path,
                artifacts_dir=policy.artifacts_dir,
            )
    except sqlite3.Error:
        st.session_state[ERROR] = (
            "The database could not save the reassessment. Please try again."
        )
    except (TypeError, ValueError, SystemExit) as exc:
        message = str(exc)
        if message in {
            "current assessment changed; reload the member before saving",
            "assessment inputs changed during scoring; run scoring again",
        }:
            message = "An assessment changed while you were reviewing your edits. Reload the current assessment and review it before saving."
        st.session_state[ERROR] = message
    else:
        _reload_comparison()
        st.session_state[SAVED] = (assessment_id, saved_id)


def _survey_form(
    current: dict[str, Any],
    policy: OutreachPolicy,
    member_id: int,
    scoring_issue: str | None,
) -> None:
    demo = (
        st.radio("Reassessment mode", (MANUAL, DEMO), key=MODE, on_change=_change_mode)
        == DEMO
    )
    inputs = current["inputs"]
    defaults = inputs
    if demo:
        preset = st.selectbox(
            "Demo preset", DEMO_PRESETS, index=None, key=PRESET, on_change=_reset_draft
        )
        if preset is not None:
            defaults = {**inputs, **DEMO_PRESETS[preset]}
        st.info("Demo edits stay in this preview and are discarded when you leave it.")
    if scoring_issue:
        st.warning(f"Operational scoring is unavailable. {scoring_issue}")

    draft = f"reassessment_fields_{st.session_state.get(DRAFT, 0)}"
    st.markdown("**Updated survey responses**")
    st.caption(
        "Fields start with the current saved answers. "
        + (
            "Try a preset to see which answers change. Nothing is saved."
            if demo
            else "Change only what is different now, then click "
            "**Save Operational Reassessment** at the bottom."
        )
    )
    if demo:
        # Widgets in a form require a submit button, so demo widgets stand alone.
        _survey_fields(defaults, draft)
        return

    with st.form(draft, enter_to_submit=False):
        fields, large_integers = _survey_fields(defaults, draft)
        st.form_submit_button(
            "Save Operational Reassessment",
            type="primary",
            disabled=scoring_issue is not None,
            on_click=_submit,
            args=(
                policy,
                member_id,
                current["assessment_id"],
                current["scoring_status"],
                inputs,
                fields,
                large_integers,
            ),
        )


def _survey_fields(
    defaults: dict[str, Any], draft: str
) -> tuple[dict[str, str], set[str]]:
    fields = {}
    large_integers = set()
    columns = st.columns(3)
    for index, field in enumerate(FEATURES):
        column = columns[index % len(columns)]
        label = field.replace("_", " ")
        value = defaults[field]
        key = f"{draft}_{field}"
        fields[field] = key
        if field in BINARY_FLAGS:
            column.selectbox(
                label,
                (0, 1),
                index=value,
                format_func=lambda flag: ("No", "Yes")[flag],
                key=key,
            )
        elif field in INTEGER_SCORES:
            # Browser number widgets cannot carry every integer in saved snapshots.
            if abs(value) >= 2**53:
                column.text_input(label, value=str(value), key=key)
                large_integers.add(field)
            else:
                column.number_input(label, value=value, step=1, key=key)
        elif field in REAL_HOURS:
            column.number_input(label, value=value, step=0.1, format="%.17g", key=key)
        elif field in SURVEY_CHOICES:
            options = list(dict.fromkeys((*SURVEY_CHOICES[field], value)))
            column.selectbox(label, options, index=options.index(value), key=key)
        else:
            column.text_input(label, value=value, key=key)
    return fields, large_integers


def show_reassessment(policy: OutreachPolicy, scoring_issue: str | None) -> None:
    st.header("Reassess Member")
    st.caption(
        "Step 1: enter the Member ID of a member who already has an outreach case "
        "(the first case saves the baseline assessment) and click **Find Member**. "
        "Step 2: change the survey answers that are different now. "
        "Step 3: click **Save Operational Reassessment**. The member is rescored "
        "and the previous and new risk scores appear side by side."
    )
    with st.form("reassessment_lookup"):
        st.text_input("Member ID", key=MEMBER_INPUT)
        st.form_submit_button("Find Member", on_click=_find_member)

    if message := st.session_state.get(ERROR):
        st.error(message)
    member_id = st.session_state.get(MEMBER_ID)
    if member_id is None:
        return

    if SAVED in st.session_state:
        reviewed_id, saved_id = st.session_state[SAVED]
        st.success(f"Saved operational reassessment {saved_id}.")
    else:
        reviewed_id = saved_id = None

    st.button("Reload Current Assessment", on_click=_reload_comparison)
    try:
        if COMPARISON not in st.session_state:
            st.session_state[COMPARISON] = load_reassessment_comparison(
                member_id, policy.db_path
            )
        current, previous = st.session_state[COMPARISON]
        if saved_id is not None and (
            saved_id != current["assessment_id"]
            or reviewed_id != (previous or {}).get("assessment_id")
        ):
            assert reviewed_id is not None
            saved = get_assessment(saved_id, policy.db_path)
            reviewed = get_assessment(reviewed_id, policy.db_path)
            if saved is not None and reviewed is not None:
                st.subheader(f"Saved reassessment {saved_id}")
                show_score_change(reviewed, saved)
                _show_all_fields(reviewed, saved, expanded=False)
    except sqlite3.Error:
        st.error("The database could not load the assessment. Reload to try again.")
        return
    except ValueError as exc:
        st.error(str(exc))
        return

    st.subheader(f"Member {member_id} · Current assessment {current['assessment_id']}")
    st.write(f"Scoring status · {current['scoring_status']}")
    if previous is None:
        st.caption(
            "This member has no earlier saved assessment. After you save a "
            "reassessment, its new risk score is compared with this one here."
        )
    else:
        show_score_change(previous, current)
    _show_all_fields(previous, current, expanded=previous is None)
    _survey_form(current, policy, member_id, scoring_issue)
