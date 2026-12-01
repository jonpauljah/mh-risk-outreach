"""Read-only reporting reconciles with stored cases and assessments (#42)."""

import hashlib
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from mh_risk_outreach.config import FEATURES, TEXT_CATEGORIES
from mh_risk_outreach.db.assessments import finalize_scoring, submit_reassessment
from mh_risk_outreach.db.operational_population import load_operational_member_ids
from mh_risk_outreach.db.outreach import (
    CASE_OUTCOMES,
    accept_case,
    complete_case,
    create_case,
    record_case_outcome,
)
from mh_risk_outreach.db.reporting import (
    changed_survey_values,
    load_member_history,
    load_reporting_overview,
    search_completed_cases,
)
from mh_risk_outreach.db.repository import init_schema
from mh_risk_outreach.recommendations import OUTREACH_ACTIONS

ACTION, OVERRIDE = OUTREACH_ACTIONS[0], OUTREACH_ACTIONS[1]


def score(**overrides):
    result = {
        "risk_score": 72.0,
        "band_level_priority": "High",
        "rank_priority": 3,
        "rank_context": {"cohort_id": "cohort", "cohort_size": 6},
        "explanation": "Supplied result",
        "recommendation_action": ACTION,
        "model_version": "model-v1",
    }
    result.update(overrides)
    return result


def complete(case_id, path, outcome, *, decision=None):
    accept_case(case_id, path, expected_action=ACTION, decision=decision)
    record_case_outcome(case_id, outcome, path)
    complete_case(case_id, path, expected_outcome=outcome)


@pytest.fixture
def history(tmp_path):
    """Store completed, active, and reassessed cases for six held-out members."""
    path = tmp_path / "history.sqlite"
    inputs = {name: "sample" if name in TEXT_CATEGORIES else 1 for name in FEATURES}
    columns = ",".join(
        f'"{name}"' for name in ["Member_ID", *FEATURES, "Has_Mental_Health_Issue"]
    )
    with closing(sqlite3.connect(path)) as conn, conn:
        init_schema(conn)
        conn.executemany(
            f"INSERT INTO patients ({columns}) VALUES "
            f"({','.join('?' * (len(FEATURES) + 2))})",
            (
                [member_id, *inputs.values(), member_id % 2]
                for member_id in range(1, 31)
            ),
        )
    with closing(sqlite3.connect(path)) as conn:
        held_out = sorted(load_operational_member_ids(conn))
    outside = min(set(range(1, 31)) - set(held_out))
    a, b, c, d, e, f = held_out[:6]

    # a: completed without any reassessment.
    case_a = create_case(a, ACTION, score(), path)
    complete(case_a, path, "Not reached")
    # b: reassessed while the case was active, then completed with an override.
    case_b = create_case(b, ACTION, score(), path)
    accept_case(case_b, path, expected_action=ACTION, decision=(OVERRIDE, "Asked"))
    during = submit_reassessment(b, {"Sleep_Trouble": 9}, path)
    finalize_scoring(
        during, score(risk_score=88.5, band_level_priority="Very High"), path
    )
    record_case_outcome(case_b, "Reached — engaged", path)
    complete_case(case_b, path, expected_outcome="Reached — engaged")
    # b again: a second case from that scored reassessment, never reassessed.
    case_b2 = create_case(b, ACTION, db_path=path)
    complete(case_b2, path, "Reached — declined")
    # c: completed, then a reassessment still awaiting scoring.
    case_c = create_case(c, ACTION, score(), path)
    complete(case_c, path, "Referral completed")
    pending = submit_reassessment(c, {"Age": 40}, path)
    # d and e: Accepted and Pending cases are not completed history.
    case_d = create_case(d, ACTION, score(), path)
    accept_case(case_d, path, expected_action=ACTION)
    create_case(e, ACTION, score(), path)
    return {
        "path": path,
        "members": (a, b, c, d, e, f),
        "outside": outside,
        "cases": {"a": case_a, "b": case_b, "b2": case_b2, "c": case_c, "d": case_d},
        "assessments": {"during": during, "pending": pending},
    }


def _file_state(path: Path) -> tuple[str, list[str]]:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with closing(sqlite3.connect(path)) as conn:
        return digest, list(conn.iterdump())


def test_overview_reconciles_with_stored_cases_and_assessments(history):
    path = history["path"]
    overview = load_reporting_overview(path)

    assert overview.completed_cases == 4
    assert overview.outcome_counts == {
        "Not reached": 1,
        "Reached — declined": 1,
        "Reached — engaged": 1,
        "Referral completed": 1,
    }
    assert list(overview.outcome_counts) == list(CASE_OUTCOMES)
    assert overview.manual_reassessments == 2
    assert overview.reassessments_pending_scoring == 1
    # Case a and the second case for b have no later reassessment.
    assert overview.completed_without_reassessment == 2
    cases = history["cases"]
    assert [case["case_id"] for case in overview.recent_completed] == [
        cases["c"],
        cases["b2"],
        cases["b"],
        cases["a"],
    ]

    with closing(sqlite3.connect(path)) as conn:
        stored = dict(
            conn.execute(
                """SELECT outcome, COUNT(*) FROM outreach_cases
                   WHERE status='Completed' GROUP BY outcome"""
            ).fetchall()
        )
        manual = conn.execute(
            "SELECT COUNT(*) FROM risk_assessments WHERE source='reassessment'"
        ).fetchone()[0]
    assert {k: v for k, v in overview.outcome_counts.items() if v} == stored
    assert sum(overview.outcome_counts.values()) == overview.completed_cases
    assert overview.manual_reassessments == manual


def test_search_returns_only_matching_completed_cases(history):
    path = history["path"]
    a, b, _, d, e, _ = history["members"]
    cases = history["cases"]

    def ids(**filters):
        return [case["case_id"] for case in search_completed_cases(path, **filters)]

    assert ids() == [cases["c"], cases["b2"], cases["b"], cases["a"]]
    assert ids(member_id=b) == [cases["b2"], cases["b"]]
    assert ids(case_id=cases["c"]) == [cases["c"]]
    assert ids(outcomes=["Not reached", "Reached — engaged"]) == [
        cases["b"],
        cases["a"],
    ]
    assert ids(member_id=b, outcomes=["Reached — declined"]) == [cases["b2"]]
    assert ids(member_id=a, case_id=cases["b"]) == []
    # Accepted and Pending cases stay in Active Cases, not completed reporting.
    assert ids(member_id=d) == ids(member_id=e) == []
    assert ids(case_id=cases["d"]) == []

    override = search_completed_cases(path, case_id=cases["b"])[0]
    assert override["recommended_action"] == ACTION
    assert override["accepted_action"] == OVERRIDE
    assert override["override_justification"] == "Asked"
    assert override["outcome"] == "Reached — engaged"
    assert override["rank_context"] == {"cohort_id": "cohort", "cohort_size": 6}


def test_next_reassessment_is_reported_without_fabricated_scores(history):
    path = history["path"]
    cases = {case["case_id"]: case for case in search_completed_cases(path)}
    ids = history["cases"]

    without = cases[ids["a"]]
    assert without["next_assessment_id"] is None
    assert without["next_risk_score"] is None
    assert without["next_rank_context"] is None

    during = cases[ids["b"]]
    assert during["next_assessment_id"] == history["assessments"]["during"]
    assert during["next_risk_score"] == 88.5
    assert during["next_band_level_priority"] == "Very High"
    # The second case starts from that reassessment, so nothing follows it.
    assert cases[ids["b2"]]["assessment_id"] == history["assessments"]["during"]
    assert cases[ids["b2"]]["next_assessment_id"] is None

    pending = cases[ids["c"]]
    assert pending["next_assessment_id"] == history["assessments"]["pending"]
    assert pending["next_scoring_status"] == "PendingScoring"
    assert pending["next_risk_score"] is None


def test_member_history_lists_every_case_and_assessment(history):
    path = history["path"]
    _, b, c, _, _, f = history["members"]

    member = load_member_history(b, path)
    assert [case["case_id"] for case in member.cases] == [
        history["cases"]["b"],
        history["cases"]["b2"],
    ]
    assert [item["source"] for item in member.assessments] == [
        "baseline",
        "reassessment",
    ]
    baseline, later = member.assessments
    assert changed_survey_values(baseline["inputs"], later["inputs"]) == [
        ("Sleep_Trouble", 1, 9)
    ]
    assert changed_survey_values(baseline["inputs"], baseline["inputs"]) == []
    assert not member.outside_operational_population

    pending = load_member_history(c, path).assessments[-1]
    assert pending["scoring_status"] == "PendingScoring"
    assert pending["risk_score"] is None

    empty = load_member_history(f, path)
    assert (empty.cases, empty.assessments) == ([], [])
    assert not empty.outside_operational_population
    outside = load_member_history(history["outside"], path)
    assert outside.outside_operational_population
    with pytest.raises(ValueError, match="Member 999 was not found."):
        load_member_history(999, path)


def test_reporting_never_changes_the_database(history):
    path = history["path"]
    before = _file_state(path)

    load_reporting_overview(path)
    search_completed_cases(path, outcomes=["Not reached"])
    for member_id in (*history["members"], history["outside"]):
        load_member_history(member_id, path)
    with pytest.raises(ValueError):
        load_member_history(999, path)

    assert _file_state(path) == before


def test_missing_or_uninitialized_database_reads_as_empty(tmp_path):
    missing = tmp_path / "missing.sqlite"
    assert load_reporting_overview(missing).completed_cases == 0
    assert search_completed_cases(missing) == []
    with pytest.raises(ValueError, match="Member 7 was not found."):
        load_member_history(7, missing)
    assert not missing.exists()

    blank = tmp_path / "blank.sqlite"
    blank.touch()
    overview = load_reporting_overview(blank)
    assert overview.outcome_counts == dict.fromkeys(CASE_OUTCOMES, 0)
    assert overview.recent_completed == []
    assert search_completed_cases(blank) == []
    assert blank.read_bytes() == b""
