"""Read-only queries for completed-case reporting and member history.

Each query opens SQLite with ``mode=ro``. Viewing a report therefore cannot
create the database file, add the tracked schema, or change a stored record.
A missing database or table reads as empty history.
"""

import json
import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mh_risk_outreach.config import DEFAULT_DB_PATH, FEATURES
from mh_risk_outreach.db.assessments import _decode_assessment
from mh_risk_outreach.db.operational_population import load_operational_member_ids
from mh_risk_outreach.db.outreach import CASE_OUTCOMES

RECENT_COMPLETED_LIMIT = 10
_REPORTING_TABLES = {"patients", "risk_assessments", "outreach_cases"}

# A case's "next reassessment" is the member's first manual reassessment saved
# after the case's own assessment. It uses the same assessment-ID ordering as
# repeat-outreach eligibility. A reassessment saved while the case was still
# active therefore counts.
_NEXT_REASSESSMENT = """
    SELECT MIN(later.assessment_id) FROM risk_assessments AS later
    WHERE later.Member_ID = c.Member_ID AND later.source = 'reassessment'
      AND later.assessment_id > c.assessment_id
"""
_CASES = f"""
    SELECT c.case_id, c.Member_ID, c.assessment_id, c.status, c.outcome,
           c.recommended_action, c.recommendation_reason,
           c.recommendation_rule_version, c.operational_model_name,
           c.model_version, c.selected_action, c.accepted_action,
           c.override_justification, c.created_at, c.accepted_at,
           c.outcome_recorded_at, c.completed_at,
           a.source AS assessment_source,
           a.created_at AS assessment_created_at,
           a.scoring_status, a.risk_score, a.band_level_priority,
           a.rank_priority, a.rank_context_json, a.explanation,
           next.assessment_id AS next_assessment_id,
           next.created_at AS next_created_at,
           next.scoring_status AS next_scoring_status,
           next.risk_score AS next_risk_score,
           next.band_level_priority AS next_band_level_priority,
           next.rank_priority AS next_rank_priority,
           next.rank_context_json AS next_rank_context_json,
           next.recommendation_action AS next_recommendation_action
    FROM outreach_cases AS c
    JOIN risk_assessments AS a ON a.assessment_id = c.assessment_id
    LEFT JOIN risk_assessments AS next
      ON next.assessment_id = ({_NEXT_REASSESSMENT})
"""
_COMPLETED_ORDER = " ORDER BY c.completed_at DESC, c.case_id DESC"


@dataclass(frozen=True)
class ReportingOverview:
    """Counts that reconcile directly with stored cases and assessments."""

    completed_cases: int = 0
    outcome_counts: dict[str, int] = field(
        default_factory=lambda: dict.fromkeys(CASE_OUTCOMES, 0)
    )
    manual_reassessments: int = 0
    reassessments_pending_scoring: int = 0
    completed_without_reassessment: int = 0
    recent_completed: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class MemberHistory:
    """Every saved case and assessment for one member, oldest first."""

    member_id: int
    cases: list[dict[str, Any]]
    assessments: list[dict[str, Any]]
    outside_operational_population: bool = False


@contextmanager
def _read_only(db_path: str | Path) -> Iterator[sqlite3.Connection | None]:
    """Yield a read-only connection in one snapshot, or None when nothing is stored."""
    path = Path(db_path)
    if not path.is_file():
        yield None
        return
    uri = f"{path.resolve().as_uri()}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        # One read transaction keeps every count in a report consistent.
        conn.execute("BEGIN")
        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        yield conn if _REPORTING_TABLES <= tables else None


def _decode_case(row: sqlite3.Row) -> dict[str, Any]:
    result = dict(row)
    for prefix in ("", "next_"):
        context = result.pop(f"{prefix}rank_context_json")
        result[f"{prefix}rank_context"] = (
            json.loads(context) if context is not None else None
        )
    return result


def load_reporting_overview(
    db_path: str | Path = DEFAULT_DB_PATH,
) -> ReportingOverview:
    """Summarize completed cases, recorded outcomes, and manual reassessments."""
    with _read_only(db_path) as conn:
        if conn is None:
            return ReportingOverview()
        outcome_counts = dict.fromkeys(CASE_OUTCOMES, 0)
        for outcome, count in conn.execute(
            """SELECT outcome, COUNT(*) FROM outreach_cases
               WHERE status = 'Completed' GROUP BY outcome"""
        ):
            outcome_counts[outcome] = count
        completed = conn.execute(
            "SELECT COUNT(*) FROM outreach_cases WHERE status = 'Completed'"
        ).fetchone()[0]
        manual, pending = conn.execute(
            """SELECT COUNT(*), COALESCE(SUM(scoring_status = 'PendingScoring'), 0)
               FROM risk_assessments WHERE source = 'reassessment'"""
        ).fetchone()
        without_reassessment = conn.execute(
            f"""SELECT COUNT(*) FROM outreach_cases AS c
                WHERE c.status = 'Completed' AND ({_NEXT_REASSESSMENT}) IS NULL"""
        ).fetchone()[0]
        recent = conn.execute(
            _CASES + " WHERE c.status = 'Completed'" + _COMPLETED_ORDER + " LIMIT ?",
            (RECENT_COMPLETED_LIMIT,),
        ).fetchall()
        return ReportingOverview(
            completed_cases=completed,
            outcome_counts=outcome_counts,
            manual_reassessments=manual,
            reassessments_pending_scoring=pending,
            completed_without_reassessment=without_reassessment,
            recent_completed=[_decode_case(row) for row in recent],
        )


def search_completed_cases(
    db_path: str | Path = DEFAULT_DB_PATH,
    *,
    member_id: int | None = None,
    case_id: int | None = None,
    outcomes: Iterable[str] = (),
) -> list[dict[str, Any]]:
    """Return Completed cases matching every supplied filter, newest first."""
    clauses = ["c.status = 'Completed'"]
    params: list[Any] = []
    if member_id is not None:
        clauses.append("c.Member_ID = ?")
        params.append(member_id)
    if case_id is not None:
        clauses.append("c.case_id = ?")
        params.append(case_id)
    selected = list(outcomes)
    if selected:
        clauses.append(f"c.outcome IN ({', '.join('?' * len(selected))})")
        params.extend(selected)
    with _read_only(db_path) as conn:
        if conn is None:
            return []
        rows = conn.execute(
            _CASES + " WHERE " + " AND ".join(clauses) + _COMPLETED_ORDER, params
        ).fetchall()
        return [_decode_case(row) for row in rows]


def load_member_history(
    member_id: int, db_path: str | Path = DEFAULT_DB_PATH
) -> MemberHistory:
    """Load one member's cases and assessments; raise ValueError when absent."""
    with _read_only(db_path) as conn:
        if (
            conn is None
            or conn.execute(
                "SELECT 1 FROM patients WHERE Member_ID = ?", (member_id,)
            ).fetchone()
            is None
        ):
            raise ValueError(f"Member {member_id} was not found.")
        cases = [
            _decode_case(row)
            for row in conn.execute(
                _CASES + " WHERE c.Member_ID = ? ORDER BY c.case_id", (member_id,)
            )
        ]
        assessments = [
            _decode_assessment(row)
            for row in conn.execute(
                """SELECT * FROM risk_assessments WHERE Member_ID = ?
                   ORDER BY assessment_id""",
                (member_id,),
            )
        ]
        outside = (
            not cases
            and not assessments
            and member_id not in load_operational_member_ids(conn)
        )
        return MemberHistory(member_id, cases, assessments, outside)


def changed_survey_values(
    before: dict[str, Any], after: dict[str, Any]
) -> list[tuple[str, Any, Any]]:
    """Return (field, before, after) for each survey response that differs."""
    return [
        (name, before.get(name), after.get(name))
        for name in FEATURES
        if before.get(name) != after.get(name)
    ]
