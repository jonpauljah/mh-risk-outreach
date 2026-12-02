"""Exercise the Outreach Management page against SQLite with Streamlit AppTest."""

import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from mh_risk_outreach import config, operational, outreach_policy
from mh_risk_outreach.db import outreach
from mh_risk_outreach.db.assessments import finalize_scoring, submit_reassessment
from mh_risk_outreach.db.outreach import (
    CASE_OUTCOMES,
    accept_case,
    complete_case,
    list_active_cases,
    list_member_history,
    record_case_outcome,
    select_case_action,
)
from mh_risk_outreach.db.repository import save_records
from mh_risk_outreach.recommendations import OUTREACH_ACTIONS, recommend_action

UI = Path(__file__).resolve().parents[2] / "src" / "mh_risk_outreach" / "ui"
PAGE = UI / "pages" / "3_Outreach_management.py"


@pytest.fixture
def db_path(tmp_path, monkeypatch) -> str:
    path = str(tmp_path / "outreach.sqlite")
    monkeypatch.setattr(config, "DEFAULT_DB_PATH", path)
    monkeypatch.setenv(config.OUTREACH_CAPACITY_ENV, "2")
    monkeypatch.delenv(config.OPERATIONAL_MODEL_ENV, raising=False)
    monkeypatch.setattr(outreach_policy, "artifact_model_version", lambda *args: "v1")
    return path


@pytest.fixture
def scored_db(db_path, monkeypatch) -> str:
    records = pd.read_csv(config.DEFAULT_CSV_PATH, nrows=25)
    records.insert(0, config.MEMBER_ID, range(1, 26))
    records[config.TARGET] = records.index % 2
    records["Self_Harm_Thoughts"] = records[config.MEMBER_ID].isin([1, 7]).astype(int)
    records["Suicidal_Thoughts"] = 0
    save_records(records, db_path)
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.executemany(
            """INSERT INTO operational_scores
               VALUES (?, 'logistic_regression', 'v1', ?, ?, ?, 'Model evidence',
                       ?, NULL, NULL, 0, 'cohort', '2026-11-16T11:00:00+00:00')""",
            [
                (7, 25, "Low", 1, 1),
                (13, 98, "Very High", 2, 0),
                (16, 86, "High", 3, 0),
                (21, 83, "High", 4, 0),
                (24, 54, "Medium", 5, 0),
            ],
        )

    monkeypatch.setattr(operational, "artifact_model_version", lambda *args: "v1")
    monkeypatch.setattr(
        operational,
        "load_scoring_artifact",
        lambda name, *args, version: SimpleNamespace(
            model_name=name, model_version=version
        ),
    )

    def compute(members, background, artifact):
        return {
            row[config.MEMBER_ID]: recommend_action(row)
            for row in members.to_dict("records")
        }

    monkeypatch.setattr(operational, "_compute_baseline_recommendations", compute)
    return db_path


def _page() -> AppTest:
    return AppTest.from_file(PAGE)


def _button(container, label):
    return next(button for button in container.button if button.label == label)


CAPACITY_METRICS = ("Shared capacity (K)", "Active cases", "Remaining standard slots")


def _metrics(at: AppTest) -> dict[str, str]:
    # History & Reporting adds its own metrics; these tests check capacity only.
    return {
        metric.label: metric.value
        for metric in at.metric
        if metric.label in CAPACITY_METRICS
    }


def _open_case(at: AppTest, case_id: int):
    at.tabs[2].selectbox[0].select(case_id).run()
    _button(at.tabs[2], "Update Case").click().run()
    assert not at.exception
    return at.tabs[2]


def test_page_is_in_navigation_and_shows_empty_states(db_path):
    at = AppTest.from_file(UI / "app.py").run()
    at.switch_page("pages/3_Outreach_management.py").run()

    assert not at.exception
    assert [tab.label for tab in at.tabs] == [
        "Safety Review",
        "Standard Outreach",
        "Active Cases",
        "History & Reporting",
    ]
    assert "No member records found" in at.warning[0].value
    assert [item.value for item in at.info] == [
        "There are no unreviewed safety concerns.",
        "There are no eligible standard outreach candidates.",
        "There are no active outreach cases.",
        "No outreach cases have been completed yet.",
    ]
    assert not at.multiselect
    assert not Path(db_path).exists()


@pytest.mark.parametrize("outcome", CASE_OUTCOMES)
def test_create_selected_cases_and_refresh_through_lifecycle(
    scored_db, monkeypatch, outcome
):
    monkeypatch.setenv(config.OUTREACH_CAPACITY_ENV, "3")
    at = _page().run()
    safety, standard, *_ = at.tabs
    assert not at.exception
    assert _metrics(at) == {
        "Shared capacity (K)": "3",
        "Active cases": "0",
        "Remaining standard slots": "3",
    }
    safety_row = safety.dataframe[0].value.iloc[0]
    assert safety_row["Member ID"] == 7
    assert safety_row["Risk band"] == "Low"
    assert safety_row["Safety concerns"] == "Reported self-harm thoughts"
    offered = standard.dataframe[0].value.set_index("Member ID")
    assert offered.index.tolist() == [13, 16, 21]
    assert offered.loc[13, "Risk score"] == 98
    assert offered.loc[13, "Contact rank"] == 2
    assert offered.loc[13, "Model explanation"] == "Model evidence"

    standard.multiselect[0].set_value([13, 16])
    _button(standard, "Create Outreach Cases").click().run()
    assert not at.exception
    assert at.success[0].value == "Created 2 Pending cases."
    cases = list_active_cases(scored_db)
    assert [(case["Member_ID"], case["status"]) for case in cases] == [
        (13, "Pending"),
        (16, "Pending"),
    ]
    assert all(
        case["recommended_action"]
        == offered.loc[case["Member_ID"], "Recommended action"]
        and case["recommendation_reason"]
        == offered.loc[case["Member_ID"], "Recommendation explanation"]
        for case in cases
    )
    assert list_member_history(21, scored_db) == {"cases": [], "assessments": []}
    assert _metrics(at)["Remaining standard slots"] == "1"
    assert at.tabs[1].multiselect[0].options == ["21"]

    first = cases[0]
    case_id = first["case_id"]
    active = _open_case(at, case_id)
    assert active.subheader[0].value == f"Case {case_id} · Member 13"
    assert f"Assessment {first['assessment_id']}" in active.markdown[0].value
    context = {item.value for item in active.text}
    assert f"Original recommendation · {first['recommended_action']}" in context
    assert f"Recommendation reason · {first['recommendation_reason']}" in context
    assert "Risk score (0–100) · 98.0" in context
    assert "Complete Case" not in [button.label for button in active.button]
    assert active.selectbox[0].value == first["recommended_action"]
    _button(active, "Accept Case").click().run()
    assert not at.exception
    assert at.session_state["outreach_tab"] == "Active Cases"
    assert at.tabs[2].success[0].value == f"Accepted case {case_id}."
    assert at.tabs[2].dataframe[0].value["Status"].tolist() == ["Accepted", "Pending"]
    accepted, other = list_active_cases(scored_db)
    assert other == cases[1]
    assert accepted["accepted_action"] == first["recommended_action"]
    assert accepted["recommended_action"] == first["recommended_action"]
    assert accepted["recommendation_reason"] == first["recommendation_reason"]
    assert accepted["override_justification"] is None
    assert datetime.fromisoformat(accepted["accepted_at"]).tzinfo is not None

    active = _open_case(at, case_id)
    assert _button(active, "Complete Case").disabled
    assert active.selectbox[0].label == "Outreach outcome"
    assert tuple(active.selectbox[0].options) == CASE_OUTCOMES
    _button(active, "Save Outcome").click().run()
    assert not at.exception
    active = at.tabs[2]
    assert active.error[0].value == "Choose an outreach outcome before saving."
    assert _button(active, "Complete Case").disabled
    assert list_active_cases(scored_db) == [accepted, other]
    active.selectbox[0].select(outcome)
    _button(active, "Save Outcome").click().run()
    assert not at.exception
    assert at.session_state["outreach_tab"] == "Active Cases"
    assert at.tabs[2].success[0].value == f"Saved outcome for case {case_id}."
    saved, other = list_active_cases(scored_db)
    assert saved["status"] == "Accepted"
    assert saved["outcome"] == outcome
    assert datetime.fromisoformat(saved["outcome_recorded_at"]).tzinfo is not None
    assert saved["completed_at"] is None
    assert other == cases[1]
    assert _metrics(at)["Remaining standard slots"] == "1"

    at = _page().run()
    active = _open_case(at, case_id)
    assert active.selectbox[0].value == outcome
    assert not _button(active, "Complete Case").disabled
    active.selectbox[0].select(
        next(option for option in CASE_OUTCOMES if option != outcome)
    )
    _button(active, "Complete Case").click().run()
    assert not at.exception
    assert at.session_state["outreach_tab"] == "Active Cases"
    assert at.tabs[2].success[0].value == f"Completed case {case_id}."
    assert _metrics(at)["Remaining standard slots"] == "2"
    assert at.tabs[2].dataframe[0].value["Member ID"].tolist() == [16]
    completed = list_member_history(13, scored_db)["cases"][0]
    assert completed["status"] == "Completed"
    assert completed["outcome"] == outcome
    assert completed["outcome_recorded_at"] == saved["outcome_recorded_at"]
    assert datetime.fromisoformat(completed["completed_at"]).tzinfo is not None
    fresh = _page().run()
    assert not fresh.exception
    assert fresh.tabs[2].dataframe[0].value["Member ID"].tolist() == [16]
    assert _metrics(fresh)["Remaining standard slots"] == "2"


def test_override_requires_nonblank_justification_and_preserves_proposal(scored_db):
    policy = outreach_policy.OutreachPolicy(2, db_path=scored_db)
    case_id = policy.create_case(policy.worklists().standard_outreach[0])
    original = list_active_cases(scored_db)[0]
    recommended = original["recommended_action"]
    override = next(action for action in OUTREACH_ACTIONS[1:] if action != recommended)
    at = _page().run()
    active = _open_case(at, case_id)
    assert active.selectbox[0].label == "Action to accept"
    active.selectbox[0].select(override)
    active.text_area[0].set_value("   ")
    _button(active, "Accept Case").click().run()

    assert not at.exception
    assert any("justification" in item.value.lower() for item in at.error)
    assert list_active_cases(scored_db) == [original]
    assert at.tabs[2].subheader[0].value == f"Case {case_id} · Member 13"
    justification = "Member requested a different kind of follow-up."
    active = at.tabs[2]
    active.selectbox[0].select(override)
    assert active.text_area[0].label == "Override justification"
    active.text_area[0].set_value(f"  {justification}  ")
    _button(active, "Accept Case").click().run()

    assert not at.exception
    accepted = list_active_cases(scored_db)[0]
    assert accepted["status"] == "Accepted"
    assert accepted["accepted_action"] == accepted["selected_action"] == override
    assert accepted["override_justification"] == justification
    assert accepted["recommended_action"] == recommended
    assert accepted["recommendation_reason"] == original["recommendation_reason"]
    fresh = _page().run()
    active = _open_case(fresh, case_id)
    context = {item.value for item in active.text}
    assert f"Original recommendation · {recommended}" in context
    assert f"Accepted action · {override}" in context
    assert f"Saved override justification · {justification}" in context


def test_accept_retains_previously_selected_outreach_action(scored_db):
    policy = outreach_policy.OutreachPolicy(2, db_path=scored_db)
    case_id = policy.create_case(policy.worklists().standard_outreach[0])
    original = list_active_cases(scored_db)[0]
    action = "Legacy follow-up action"
    justification = "Follow-up already agreed with the member."
    assert action not in OUTREACH_ACTIONS
    select_case_action(case_id, action, scored_db, justification=justification)

    at = _page().run()
    active = _open_case(at, case_id)
    assert active.selectbox[0].value == action
    assert active.text_area[0].value == justification
    _button(active, "Accept Case").click().run()

    assert not at.exception
    assert at.tabs[2].success[0].value == f"Accepted case {case_id}."
    accepted = list_active_cases(scored_db)[0]
    assert accepted["status"] == "Accepted"
    assert accepted["accepted_action"] == accepted["selected_action"] == action
    assert accepted["override_justification"] == justification
    assert accepted["recommended_action"] == original["recommended_action"]


@pytest.mark.parametrize("new_outcome", ["Reached — engaged", "Not reached"])
def test_stale_completion_requires_reviewing_current_outcome(
    scored_db, monkeypatch, new_outcome
):
    policy = outreach_policy.OutreachPolicy(2, db_path=scored_db)
    case_id = policy.create_case(policy.worklists().standard_outreach[0])
    case = list_active_cases(scored_db)[0]
    accept_case(case_id, scored_db, expected_action=case["recommended_action"])
    first_recorded_at = "2026-11-16T12:00:00+00:00"
    monkeypatch.setattr(outreach, "_now", lambda: first_recorded_at)
    record_case_outcome(case_id, "Not reached", scored_db)
    at = _page().run()
    active = _open_case(at, case_id)
    assert active.selectbox[0].value == "Not reached"

    new_recorded_at = "2026-11-16T13:00:00+00:00"
    monkeypatch.setattr(outreach, "_now", lambda: new_recorded_at)
    record_case_outcome(case_id, new_outcome, scored_db)
    _button(active, "Complete Case").click().run()

    assert not at.exception
    assert at.session_state["outreach_tab"] == "Active Cases"
    assert any("outcome changed" in item.value.lower() for item in at.error)
    active = at.tabs[2]
    assert active.subheader[0].value == f"Case {case_id} · Member 13"
    case = list_active_cases(scored_db)[0]
    assert case["status"] == "Accepted"
    assert case["outcome"] == new_outcome
    assert case["outcome_recorded_at"] == new_recorded_at
    assert case["completed_at"] is None
    context = {item.value for item in active.text}
    assert f"Saved outcome · {new_outcome}" in context
    assert f"Outcome recorded at · {new_recorded_at}" in context
    assert _metrics(at)["Remaining standard slots"] == "1"


def test_safety_can_be_selected_at_full_capacity_and_pending_flags_stay_visible(
    scored_db,
):
    policy = outreach_policy.OutreachPolicy(2, db_path=scored_db)
    policy.create_cases(policy.worklists().standard_outreach)
    submit_reassessment(13, {"Suicidal_Thoughts": 1}, scored_db)
    at = _page().run()
    safety, standard, *_ = at.tabs
    assert _metrics(at)["Remaining standard slots"] == "0"
    assert standard.info[0].value == "Standard outreach is at capacity."
    assert not standard.multiselect
    assert safety.multiselect[0].options == ["7"]
    pending = safety.dataframe[0].value.set_index("Member ID").loc[13]
    assert pending["Safety concerns"] == "Reported suicidal thoughts"
    assert "active case" in pending["Case creation"]
    assert "awaiting scoring" in pending["Case creation"]
    assert pd.isna(pending["Risk score"])

    safety.multiselect[0].set_value([7])
    _button(safety, "Create Outreach Cases").click().run()
    assert not at.exception
    assert at.success[0].value == "Created one Pending case."
    assert _metrics(at)["Active cases"] == "3"
    assert _metrics(at)["Remaining standard slots"] == "0"
    assert at.tabs[0].dataframe[0].value["Member ID"].tolist() == [13]
    assert not at.tabs[0].multiselect


@pytest.mark.parametrize(
    ("conflict", "message"),
    [
        ("stale", "no longer eligible"),
        ("duplicate", "already has an active case"),
        ("capacity", "current standard outreach capacity"),
        ("transaction", "database conflict"),
    ],
)
def test_failed_submission_creates_no_partial_cases(
    scored_db, monkeypatch, conflict, message
):
    capacity = 3 if conflict == "duplicate" else 2
    monkeypatch.setenv(config.OUTREACH_CAPACITY_ENV, str(capacity))
    policy = outreach_policy.OutreachPolicy(capacity, db_path=scored_db)
    at = _page().run()
    standard = at.tabs[1]
    standard.multiselect[0].set_value([13, 16])
    if conflict == "stale":
        with closing(sqlite3.connect(scored_db)) as conn, conn:
            conn.execute("UPDATE operational_scores SET cohort_id = 'refreshed-cohort'")
    elif conflict == "duplicate":
        policy.create_case(policy.worklists().standard_outreach[0])
    elif conflict == "capacity":
        policy.create_case(policy.worklists().safety_review[0])
    else:
        with closing(sqlite3.connect(scored_db)) as conn, conn:
            conn.execute(
                """CREATE TRIGGER fail_second_case BEFORE INSERT ON outreach_cases
                   WHEN NEW.Member_ID = 16
                   BEGIN SELECT RAISE(ABORT, 'second case failed'); END"""
            )

    previous = list_active_cases(scored_db)
    _button(standard, "Create Outreach Cases").click().run()
    assert not at.exception
    assert "No cases were created" in at.error[0].value
    assert message in at.error[0].value
    assert list_active_cases(scored_db) == previous
    assert list_member_history(16, scored_db) == {"cases": [], "assessments": []}


def test_missing_current_scores_keep_safety_concerns_visible(scored_db):
    with closing(sqlite3.connect(scored_db)) as conn, conn:
        conn.execute("DELETE FROM operational_scores")
    at = _page().run()

    assert not at.exception
    assert "--operational" in at.warning[0].value
    assert at.tabs[0].dataframe[0].value["Member ID"].tolist() == [7]
    assert not at.multiselect


def test_failed_preview_leaves_finalized_recommendation_selectable(
    scored_db, monkeypatch
):
    policy = outreach_policy.OutreachPolicy(2, db_path=scored_db)
    first = policy.worklists().standard_outreach[0]
    case_id = policy.create_case(first)
    case = list_active_cases(scored_db)[0]
    accept_case(case_id, scored_db, expected_action=case["recommended_action"])
    record_case_outcome(case_id, "Reached — engaged", scored_db)
    complete_case(case_id, scored_db, expected_outcome="Reached — engaged")
    assessment_id = submit_reassessment(13, {"Feeling_Sad_Down": 9}, scored_db)
    finalize_scoring(
        assessment_id,
        {
            "risk_score": 98,
            "band_level_priority": "Very High",
            "rank_priority": 2,
            "explanation": "Updated evidence",
            "operational_model_name": "logistic_regression",
            "model_version": "v1",
            "rank_context": {"cohort_id": "cohort"},
            "recommendation_action": "Behavioral-health resource review",
            "recommendation_reason": "Reported feeling sad or down was 9.",
            "recommendation_rule_version": "outreach-rules-v1",
        },
        scored_db,
    )
    with closing(sqlite3.connect(scored_db)) as conn, conn:
        conn.execute(
            """UPDATE operational_scores SET score_assessment_id = ?, safety_assessment_id = ?
               WHERE Member_ID = 13""",
            (assessment_id, assessment_id),
        )

    def fail_preview(members, background, artifact):
        assert members[config.MEMBER_ID].tolist() == [16]
        raise RuntimeError("Preview failed for this member.")

    monkeypatch.setattr(operational, "_compute_baseline_recommendations", fail_preview)
    at = _page().run()
    standard = at.tabs[1]
    status = standard.dataframe[0].value.set_index("Member ID")["Case creation"]
    assert status.to_dict() == {13: "Eligible", 16: "Recommendation unavailable"}
    assert standard.multiselect[0].options == ["13"]
    standard.multiselect[0].set_value([13])
    _button(standard, "Create Outreach Cases").click().run()
    assert not at.exception
    assert at.success[0].value == "Created one Pending case."
    assert [case["assessment_id"] for case in list_active_cases(scored_db)] == [
        assessment_id
    ]


def test_legacy_previews_only_score_new_members_and_submission_reuses_them(
    scored_db, monkeypatch
):
    computed = []
    original = operational._compute_baseline_recommendations

    def track(members, background, artifact):
        computed.append(sorted(members[config.MEMBER_ID]))
        return original(members, background, artifact)

    monkeypatch.setattr(operational, "_compute_baseline_recommendations", track)
    at = _page().run()
    assert computed == [[13, 16]]

    with closing(sqlite3.connect(scored_db)) as conn, conn:
        conn.execute(
            "UPDATE operational_scores SET band_level_priority = 'Medium' WHERE Member_ID = 13"
        )
    _button(at, "Refresh outreach").click().run()
    standard = at.tabs[1]
    assert computed == [[13, 16], [21]]
    assert standard.multiselect[0].options == ["16", "21"]
    standard.multiselect[0].set_value([16, 21])
    _button(standard, "Create Outreach Cases").click().run()

    assert not at.exception
    assert at.success[0].value == "Created 2 Pending cases."
    assert computed == [[13, 16], [21]]


def test_dashboard_reads_capacity_and_active_cases_in_one_snapshot(
    scored_db, monkeypatch
):
    with closing(sqlite3.connect(scored_db)) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
    policy = outreach_policy.OutreachPolicy(2, db_path=scored_db)
    candidate = policy.worklists().standard_outreach[0]
    original = outreach_policy.OutreachPolicy._worklists
    wrote_case = False

    def interleave_write(self, conn):
        nonlocal wrote_case
        snapshot = original(self, conn)
        if not wrote_case:
            wrote_case = True
            policy.create_case(candidate)
        return snapshot

    monkeypatch.setattr(outreach_policy.OutreachPolicy, "_worklists", interleave_write)
    at = _page().run()

    assert not at.exception
    assert len(list_active_cases(scored_db)) == 1
    assert _metrics(at)["Active cases"] == "0"
    assert _metrics(at)["Remaining standard slots"] == "2"
    assert at.tabs[1].multiselect[0].options == ["13", "16"]
    assert at.tabs[2].info[0].value == "There are no active outreach cases."

    _button(at, "Refresh outreach").click().run()
    assert _metrics(at)["Active cases"] == "1"
    assert _metrics(at)["Remaining standard slots"] == "1"
    assert at.tabs[1].multiselect[0].options == ["16"]
    assert at.tabs[2].dataframe[0].value["Member ID"].tolist() == [13]


def _open_reassessment(at: AppTest) -> AppTest:
    _button(at, "Reassess Member").click().run()
    assert not at.exception
    assert not at.tabs
    return at


def _find_member(at: AppTest, member_id: str) -> AppTest:
    _widget(at.text_input, "Member ID").set_value(member_id)
    _button(at, "Find Member").click().run()
    assert not at.exception
    return at


def _widget(widgets, label):
    return next(widget for widget in widgets if widget.label == label)


def _create_baseline(db_path: str) -> int:
    policy = outreach_policy.OutreachPolicy(2, db_path=db_path)
    case_id = policy.create_case(policy.worklists().standard_outreach[0])
    return next(
        case["assessment_id"]
        for case in list_active_cases(db_path)
        if case["case_id"] == case_id
    )


def _database_contents(db_path: str) -> list[str]:
    with closing(sqlite3.connect(db_path)) as conn:
        return list(conn.iterdump())


def test_reassessment_lookup_reports_invalid_unknown_outside_and_no_baseline(scored_db):
    at = _open_reassessment(_page().run())
    for value, message in (
        ("", "Enter a Member ID."),
        ("13.0", "Enter a valid Member ID using digits."),
        ("999", "Member 999 was not found."),
        ("1", "Member 1 is outside the operational holdout."),
        ("13", "Member 13 has no saved baseline assessment."),
    ):
        _find_member(at, value)
        assert message in at.error[0].value
        assert not at.radio
        assert not at.number_input


def test_reassessment_lookup_on_empty_database_does_not_create_it(db_path):
    at = _find_member(_open_reassessment(_page().run()), "13")
    assert at.error[0].value == "Member 13 was not found."
    assert not Path(db_path).exists()


def test_reassessment_explains_unavailable_scoring(scored_db):
    _create_baseline(scored_db)
    with closing(sqlite3.connect(scored_db)) as conn, conn:
        conn.execute("DELETE FROM operational_scores")

    at = _find_member(_open_reassessment(_page().run()), "13")
    assert "Operational scoring is unavailable" in at.warning[0].value
    assert _button(at, "Save Operational Reassessment").disabled
    assert not at.error


def test_all_demo_presets_are_editable_and_leave_database_unchanged(
    scored_db, monkeypatch
):
    _create_baseline(scored_db)
    at = _page().run()
    with closing(sqlite3.connect(scored_db)) as conn, conn:
        conn.execute("DELETE FROM operational_recommendations")
    before = _database_contents(scored_db)

    def fail(*args, **kwargs):
        pytest.fail(
            "The reassessment preview invoked scoring or recommendation preparation"
        )

    with monkeypatch.context() as preview_patch:
        preview_patch.setattr(operational, "submit_operational_reassessment", fail)
        preview_patch.setattr(operational, "_compute_baseline_recommendations", fail)
        _find_member(_open_reassessment(at), "13")
        stored = _widget(at.number_input, "Sleep Trouble").value
        at.radio[0].set_value("Demo preview").run()
        for name, expected in (
            (
                "Low social support",
                {"Social Support": 3, "Loneliness": 8, "Feel Understood": 3},
            ),
            (
                "Work stress",
                {"Work Stress Level": 9, "Work Life Balance": 3, "Job Satisfaction": 3},
            ),
            (
                "Sleep difficulty",
                {"Sleep Trouble": 8, "Sleep Hours Night": 5.0, "Fatigue": 8},
            ),
        ):
            _widget(at.selectbox, "Demo preset").select(name).run()
            assert {
                label: _widget(at.number_input, label).value for label in expected
            } == expected
            assert "Save Operational Reassessment" not in [
                button.label for button in at.button
            ]

        _widget(at.number_input, "Sleep Trouble").set_value(4).run()
        assert _widget(at.number_input, "Sleep Trouble").value == 4
        at.radio[0].set_value("Manual reassessment").run()
        assert _widget(at.number_input, "Sleep Trouble").value == stored
        at.radio[0].set_value("Demo preview").run()
        assert _widget(at.selectbox, "Demo preset").value is None
        assert not at.exception
        assert _database_contents(scored_db) == before

    _button(at, "Back to Outreach Management").click().run()
    assert not at.exception
    assert [tab.label for tab in at.tabs] == [
        "Safety Review",
        "Standard Outreach",
        "Active Cases",
        "History & Reporting",
    ]


def test_stale_reassessment_requires_reload_and_keeps_correctable_draft(scored_db):
    _create_baseline(scored_db)
    at = _find_member(_open_reassessment(_page().run()), "13")
    newer_id = submit_reassessment(13, {"Sleep_Trouble": 2}, scored_db)
    before = _database_contents(scored_db)

    _widget(at.number_input, "Sleep Trouble").set_value(8)
    _button(at, "Save Operational Reassessment").click().run()
    assert "Reload the current assessment" in at.error[0].value
    assert _widget(at.number_input, "Sleep Trouble").value == 8
    assert _database_contents(scored_db) == before

    _button(at, "Reload Current Assessment").click().run()
    assert not at.exception
    assert not at.error
    assert f"Current assessment {newer_id}" in at.subheader[0].value
    assert _widget(at.number_input, "Sleep Trouble").value == 2


def test_overlapping_reassessment_shows_exact_saved_pair_and_actual_current(
    scored_db, monkeypatch
):
    baseline_id = _create_baseline(scored_db)
    at = _find_member(_open_reassessment(_page().run()), "13")
    saved_ids = []

    def save_pair(
        member_id,
        edits,
        *,
        expected_assessment_id,
        expected_scoring_status,
        db_path,
        artifacts_dir,
    ):
        assert member_id == 13
        assert expected_assessment_id == baseline_id
        assert expected_scoring_status == "Scored"
        assert edits == {"Sleep_Trouble": 8}
        assert db_path == scored_db
        for sleep, score in ((8, 88), (2, 47)):
            saved_id = submit_reassessment(member_id, {"Sleep_Trouble": sleep}, db_path)
            finalize_scoring(
                saved_id,
                {
                    "risk_score": score,
                    "band_level_priority": "High" if score > 50 else "Low",
                    "rank_priority": 2,
                    "explanation": f"SHAP reason for {sleep}",
                    "operational_model_name": "logistic_regression",
                    "model_version": "v1",
                    "rank_context": {"cohort_id": "cohort", "cohort_size": 5},
                    "recommendation_action": "Behavioral-health resource review",
                    "recommendation_reason": f"Recommendation for {sleep}",
                    "recommendation_rule_version": "outreach-rules-v1",
                },
                db_path,
            )
            saved_ids.append(saved_id)
        return saved_ids[0]

    monkeypatch.setattr(operational, "submit_operational_reassessment", save_pair)
    _widget(at.number_input, "Sleep Trouble").set_value(8)
    _button(at, "Save Operational Reassessment").click().run()
    assert not at.exception
    saved, current = saved_ids
    assert at.success[0].value == f"Saved operational reassessment {saved}."
    assert [heading.value for heading in at.subheader] == [
        f"Saved reassessment {saved}",
        f"Member 13 · Current assessment {current}",
    ]
    saved_comparison = at.dataframe[0].value.set_index("Field")
    assert saved_comparison.loc["Assessment ID"].tolist() == [
        str(baseline_id),
        str(saved),
    ]
    assert saved_comparison.loc["Risk score (0–100)", "After"] == "88.0"
    assert saved_comparison.loc["Risk band", "After"] == "High"
    assert saved_comparison.loc["Scoring status", "After"] == "Scored"
    assert saved_comparison.loc["Contact rank", "After"] == "2"
    assert (
        saved_comparison.loc["Model explanation (SHAP)", "After"] == "SHAP reason for 8"
    )
    assert (
        saved_comparison.loc["Recommendation explanation", "After"]
        == "Recommendation for 8"
    )
    assert saved_comparison.loc["Model version", "After"] == "v1"
    assert saved_comparison.loc["Ranking cohort", "After"] == "cohort"

    reopened = _find_member(_open_reassessment(_page().run()), "13")
    assert len(reopened.dataframe) == 1
    comparison = reopened.dataframe[0].value.set_index("Field")
    assert comparison.loc["Assessment ID"].tolist() == [str(saved), str(current)]
    assert comparison.loc["Sleep Trouble"].tolist() == ["8", "2"]
    assert all(field.replace("_", " ") in comparison.index for field in config.FEATURES)
    assert comparison.loc["Age", "Before"] == comparison.loc["Age", "After"]


@pytest.mark.parametrize("large", [2**53 + 7, -(2**53 + 7)])
def test_legacy_large_integer_is_exact_and_correctable(scored_db, monkeypatch, large):
    with closing(sqlite3.connect(scored_db)) as conn, conn:
        conn.execute(
            "UPDATE patients SET Work_Hours_Per_Week = ? WHERE Member_ID = 13", (large,)
        )
    baseline_id = _create_baseline(scored_db)
    at = _find_member(_open_reassessment(_page().run()), "13")
    field = "Work Hours Per Week"
    assert _widget(at.text_input, field).value == str(large)
    assert at.dataframe[0].value.set_index("Field").loc[field, "After"] == str(large)
    calls = []

    def rejected_save(
        member_id,
        edits,
        *,
        expected_assessment_id,
        expected_scoring_status,
        db_path,
        artifacts_dir,
    ):
        assert member_id == 13
        assert expected_assessment_id == baseline_id
        assert expected_scoring_status == "Scored"
        assert db_path == scored_db
        calls.append(edits)
        raise sqlite3.OperationalError("Test database error")

    monkeypatch.setattr(operational, "submit_operational_reassessment", rejected_save)
    _widget(at.text_input, field).set_value("12.5")
    _button(at, "Save Operational Reassessment").click().run()
    assert at.error[0].value == "Work Hours Per Week must be an integer."
    assert _widget(at.text_input, field).value == "12.5"
    assert not calls

    _widget(at.text_input, field).set_value(str(large + 1))
    _button(at, "Save Operational Reassessment").click().run()
    assert "database could not save" in at.error[0].value
    assert _widget(at.text_input, field).value == str(large + 1)
    assert calls == [{"Work_Hours_Per_Week": large + 1}]


def _history(at: AppTest, view: str):
    at.tabs[3].radio[0].set_value(view).run()
    assert not at.exception
    return at.tabs[3]


def _lookup_history(at: AppTest, member_id: str):
    _widget(at.tabs[3].text_input, "Member ID").set_value(member_id)
    _button(at.tabs[3], "Look Up Member").click().run()
    assert not at.exception
    return at.tabs[3]


def _search_completed(at: AppTest, member_id="", case_id="", outcomes=()):
    tab = at.tabs[3]
    _widget(tab.text_input, "Member ID").set_value(member_id)
    _widget(tab.text_input, "Case ID").set_value(case_id)
    tab.multiselect[0].set_value(list(outcomes))
    _button(tab, "Search Completed Cases").click().run()
    assert not at.exception
    return at.tabs[3]


def _history_metrics(at: AppTest) -> dict[str, str]:
    return {metric.label: metric.value for metric in at.tabs[3].metric}


def _complete_first_case(db_path: str, outcome: str, decision=None) -> dict:
    _create_baseline(db_path)
    case = list_active_cases(db_path)[0]
    accept_case(
        case["case_id"],
        db_path,
        expected_action=case["recommended_action"],
        decision=decision,
    )
    record_case_outcome(case["case_id"], outcome, db_path)
    complete_case(case["case_id"], db_path, expected_outcome=outcome)
    return case


def test_history_shows_empty_and_missing_member_states(scored_db):
    at = _page().run()
    # The first load publishes baseline recommendations; reporting must not write.
    before = _database_contents(scored_db)
    assert at.tabs[3].label == "History & Reporting"
    assert _history_metrics(at) == {
        "Completed cases": "0",
        "Manual reassessments": "0",
        "Completed without reassessment": "0",
    }
    assert at.tabs[3].info[0].value == "No outreach cases have been completed yet."

    tab = _history(at, "Completed Cases")
    assert tab.info[0].value == "No outreach cases have been completed yet."
    tab = _search_completed(at, member_id="x")
    assert tab.error[0].value == "Enter a valid Member ID using digits."

    tab = _history(at, "Member History & Comparison")
    assert "Enter an exact Member ID" in tab.caption[0].value
    assert not tab.selectbox
    for value, kind, message in (
        ("13.0", "error", "Enter a valid Member ID using digits."),
        ("999", "warning", "Member 999 was not found."),
        ("1", "info", "Member 1 is outside the operational holdout"),
        ("13", "info", "Member 13 has no outreach cases or saved assessments yet."),
    ):
        tab = _lookup_history(at, value)
        assert message in getattr(tab, kind)[0].value
        assert not tab.dataframe
    assert _database_contents(scored_db) == before


def test_history_reports_completed_case_without_reassessment(scored_db):
    case = _complete_first_case(scored_db, "Not reached")
    case_id = case["case_id"]
    at = _page().run()
    # The first load publishes baseline recommendations; reporting must not write.
    before = _database_contents(scored_db)

    assert _history_metrics(at) == {
        "Completed cases": "1",
        "Manual reassessments": "0",
        "Completed without reassessment": "1",
    }
    outcomes = at.tabs[3].dataframe[0].value
    assert dict(zip(outcomes["Recorded outcome"], outcomes["Completed cases"])) == {
        "Not reached": 1,
        "Reached — declined": 0,
        "Reached — engaged": 0,
        "Referral completed": 0,
    }
    recent = at.tabs[3].dataframe[1].value
    assert recent["Case ID"].tolist() == [case_id]
    assert recent["Next reassessment"].tolist() == ["None recorded"]
    assert "does not show that engagement succeeded" in at.tabs[3].caption[0].value

    tab = _history(at, "Completed Cases")
    _widget(tab.selectbox, "Case details").select(case_id).run()
    tab = at.tabs[3]
    texts = [item.value for item in tab.text]
    assert f"Original recommendation · {case['recommended_action']}" in texts
    assert f"Accepted action · {case['recommended_action']}" in texts
    assert "Override justification · —" in texts
    assert "No reassessment was recorded after this case" in tab.info[0].value
    assert not any("Next reassessment" in item.value for item in tab.markdown)

    _history(at, "Member History & Comparison")
    tab = _lookup_history(at, "13")
    assert tab.dataframe[0].value["Case ID"].tolist() == [case_id]
    assert tab.dataframe[1].value["Source"].tolist() == ["Baseline"]
    assert "No reassessment has been recorded for Member 13" in tab.info[0].value
    assert len(tab.dataframe) == 2
    assert not tab.selectbox
    assert _database_contents(scored_db) == before


def test_history_search_and_comparison_after_reassessment(scored_db):
    override = OUTREACH_ACTIONS[-1]
    case = _complete_first_case(
        scored_db,
        "Reached — engaged",
        decision=(override, "Member asked for a phone call"),
    )
    case_id = case["case_id"]
    assert case["recommended_action"] != override
    baseline_sleep = list_member_history(13, scored_db)["assessments"][0]["inputs"][
        "Sleep_Trouble"
    ]
    assert baseline_sleep != 8
    later = submit_reassessment(13, {"Sleep_Trouble": 8}, scored_db)
    finalize_scoring(
        later,
        {
            "risk_score": 88,
            "band_level_priority": "High",
            "rank_priority": 2,
            "explanation": "SHAP reason for 8",
            "operational_model_name": "logistic_regression",
            "model_version": "v1",
            "rank_context": {"cohort_id": "cohort", "cohort_size": 5},
            "recommendation_action": "Behavioral-health resource review",
            "recommendation_reason": "Recommendation for 8",
            "recommendation_rule_version": "outreach-rules-v1",
        },
        scored_db,
    )
    at = _page().run()
    # The first load publishes baseline recommendations; reporting must not write.
    before = _database_contents(scored_db)
    assert _history_metrics(at) == {
        "Completed cases": "1",
        "Manual reassessments": "1",
        "Completed without reassessment": "0",
    }

    _history(at, "Completed Cases")
    tab = _search_completed(at, member_id="16")
    assert tab.info[0].value == "No completed cases match this search."
    tab = _search_completed(at, case_id="abc")
    assert tab.error[0].value == "Enter a valid Case ID using digits."
    tab = _search_completed(at, outcomes=["Not reached"])
    assert tab.info[0].value == "No completed cases match this search."
    tab = _search_completed(at, member_id="13", outcomes=["Reached — engaged"])
    found = tab.dataframe[0].value.iloc[0]
    assert found["Case ID"] == case_id
    assert found["Original recommendation"] == case["recommended_action"]
    assert found["Accepted action"] == override
    assert found["Recorded outcome"] == "Reached — engaged"
    assert found["Next reassessment"] == f"Assessment {later} · 88.0"

    _widget(tab.selectbox, "Case details").select(case_id).run()
    tab = at.tabs[3]
    texts = [item.value for item in tab.text]
    assert "Override justification · Member asked for a phone call" in texts
    assert "Risk score (0–100) · 88.0" in texts
    assert "Contact rank · 2 of 5" in texts
    assert any(f"Next reassessment {later}" in item.value for item in tab.markdown)
    assert not tab.info

    _history(at, "Member History & Comparison")
    tab = _lookup_history(at, "13")
    cases, assessments, changes, details = (frame.value for frame in tab.dataframe)
    assert cases["Next reassessment"].tolist() == [f"Assessment {later} · 88.0"]
    assert assessments["Source"].tolist() == ["Baseline", "Reassessment"]
    assert assessments["Risk score (0–100)"].iloc[1] == "88.0"
    assert assessments["Change from previous"].tolist() == ["—", "-10.0"]
    assert assessments["Contact rank"].iloc[1] == "2 of 5"
    change = {metric.label: metric for metric in tab.metric}
    assert change["New risk score (0–100)"].value == "88.0"
    assert change["New risk score (0–100)"].delta == "-10.0 from 98.0"
    assert change["New risk band"].value == "High"
    assert change["New risk band"].delta == "was Very High"
    assert change["New contact rank"].value == "2 of 5"
    assert f"Recommended action · {case['recommended_action']} → " in "".join(
        item.value for item in tab.text
    )
    assert changes.to_dict("records") == [
        {"Field": "Sleep Trouble", "Baseline": str(baseline_sleep), "Later": "8"}
    ]
    details = details.set_index("Field")
    assert details.loc["Assessment ID", "After"] == str(later)
    assert details.loc["Sleep Trouble", "After"] == "8"
    assert _widget(tab.selectbox, "Compare the baseline with").value == later
    assert _database_contents(scored_db) == before
