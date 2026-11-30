"""Store full survey snapshots separately from replaceable model-score rows."""

import json
import math
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from numbers import Integral, Real
from pathlib import Path
from typing import Any

from mh_risk_outreach.config import (
    BINARY_FLAGS,
    DEFAULT_DB_PATH,
    FEATURES,
    INTEGER_SCORES,
    REAL_HOURS,
    TEXT_CATEGORIES,
)
from mh_risk_outreach.db.operational_population import (
    load_operational_member_ids,
    require_operational_member,
)
from mh_risk_outreach.db.repository import init_schema


def _connect(db_path: str | Path) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    # SQLite foreign keys are disabled by default on each new connection.
    conn.execute("PRAGMA foreign_keys = ON")
    # The tracked schema adds missing tables without replacing existing history.
    init_schema(conn)
    return conn


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _validate_inputs(inputs: dict[str, Any]) -> dict[str, Any]:
    # Persist the complete source-input contract, even when the form edits only
    # a few fields. Member_ID and the source target are stored elsewhere.
    if set(inputs) != set(FEATURES):
        missing = sorted(set(FEATURES) - set(inputs))
        extra = sorted(set(inputs) - set(FEATURES))
        raise ValueError(
            f"inputs must contain exactly the 50 survey fields (missing={missing}, extra={extra})"
        )
    validated: dict[str, Any] = {}
    # Normalize numeric values so JSON snapshots have stable Python types.
    for name in INTEGER_SCORES:
        value = inputs[name]
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise TypeError(f"{name} must be a non-null integer")
        validated[name] = int(value)
    for name in REAL_HOURS:
        value = inputs[name]
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(float(value))
        ):
            raise TypeError(f"{name} must be a finite, non-null number")
        validated[name] = float(value)
    for name in TEXT_CATEGORIES:
        value = inputs[name]
        if not isinstance(value, str):
            raise TypeError(f"{name} must be a non-null string")
        validated[name] = value
    for name in BINARY_FLAGS:
        # These flags use the same 0/1 contract as the imported patient row.
        value = inputs[name]
        if (
            isinstance(value, bool)
            or not isinstance(value, Integral)
            or value not in (0, 1)
        ):
            raise ValueError(f"{name} must be integer 0 or 1")
        validated[name] = int(value)
    return {name: validated[name] for name in FEATURES}


def _validate_scoring(scoring: dict[str, Any]) -> None:
    """Validate a complete score before either persistence path writes it."""
    required = {
        "risk_score",
        "band_level_priority",
        "rank_priority",
        "rank_context",
        "explanation",
        "model_version",
    }
    optional = {
        "recommendation",
        "recommendation_action",
        "recommendation_reason",
        "recommendation_rule_version",
        "operational_model_name",
    }
    # A missing context has the same invalid shape as a null or scalar one.
    if not isinstance(scoring.get("rank_context"), dict):
        raise TypeError("rank_context must be a non-null dictionary")
    missing = required - scoring.keys()
    if missing:
        raise ValueError(
            f"scoring result is missing required fields: {sorted(missing)}"
        )
    null_fields = {name for name in required if scoring[name] is None}
    if null_fields:
        raise ValueError(
            f"scoring result has null required fields: {sorted(null_fields)}"
        )
    unsupported = scoring.keys() - required - optional
    if unsupported:
        raise ValueError(f"unsupported scoring fields: {sorted(unsupported)}")
    # Recommendation metadata is optional, but supplied values must fit its
    # nullable text columns rather than failing later in the SQLite adapter.
    for name in optional & scoring.keys():
        if scoring[name] is not None and not isinstance(scoring[name], str):
            raise TypeError(f"{name} must be a string or None")


def _insert_assessment(
    conn: sqlite3.Connection,
    member_id: int,
    inputs: dict[str, Any],
    source: str,
    scoring: dict[str, Any] | None = None,
) -> int:
    snapshot = _validate_inputs(inputs)
    scored = scoring is not None
    values = scoring or {}
    if scored:
        _validate_scoring(values)
    cursor = conn.execute(
        """INSERT INTO risk_assessments
        (Member_ID, source, created_at, inputs_json, scoring_status, risk_score,
         band_level_priority, rank_priority, rank_context_json, explanation,
         recommendation_action, recommendation_reason, recommendation_rule_version,
         operational_model_name, model_version, scored_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            member_id,
            source,
            _now(),
            json.dumps(snapshot, sort_keys=True),
            "Scored" if scored else "PendingScoring",
            values.get("risk_score"),
            values.get("band_level_priority"),
            values.get("rank_priority"),
            json.dumps(values["rank_context"], sort_keys=True) if scored else None,
            values.get("explanation"),
            values.get("recommendation_action", values.get("recommendation")),
            values.get("recommendation_reason"),
            values.get("recommendation_rule_version"),
            values.get("operational_model_name"),
            values.get("model_version"),
            _now() if scored else None,
        ),
    )
    if cursor.lastrowid is None:
        raise RuntimeError("assessment insert did not return an ID")
    return cursor.lastrowid


def _merge_reassessment_inputs(
    current_inputs: str, edits: dict[str, Any]
) -> dict[str, Any]:
    return _validate_inputs({**json.loads(current_inputs), **edits})


def _append_reassessment(
    conn: sqlite3.Connection,
    member_id: int,
    current_id: int,
    inputs: dict[str, Any],
    scoring: dict[str, Any] | None = None,
) -> int:
    assessment_id = _insert_assessment(conn, member_id, inputs, "reassessment", scoring)
    pointer = conn.execute(
        """UPDATE member_assessment_state SET assessment_id=?, updated_at=?
           WHERE Member_ID=? AND assessment_id=?""",
        (assessment_id, _now(), member_id, current_id),
    )
    if pointer.rowcount != 1:
        raise ValueError("assessment inputs changed during scoring; run scoring again")
    return assessment_id


def submit_reassessment(
    member_id: int,
    edits: dict[str, Any],
    db_path: str | Path = DEFAULT_DB_PATH,
) -> int:
    """Append a pending full snapshot, merging edits over the current snapshot."""
    unknown = set(edits) - set(FEATURES)
    if unknown:
        raise ValueError(f"unknown survey fields: {sorted(unknown)}")
    conn = _connect(db_path)
    try:
        # The pointer read and both writes share a write lock. This also keeps
        # concurrent submissions from merging against an outdated snapshot.
        conn.execute("BEGIN IMMEDIATE")
        if (
            conn.execute(
                "SELECT 1 FROM patients WHERE Member_ID = ?", (member_id,)
            ).fetchone()
            is None
        ):
            raise ValueError(f"unknown member {member_id}")
        require_operational_member(member_id, load_operational_member_ids(conn))
        current = conn.execute(
            """SELECT a.assessment_id, a.inputs_json FROM member_assessment_state c
               JOIN risk_assessments a USING (assessment_id)
               WHERE c.Member_ID = ?""",
            (member_id,),
        ).fetchone()
        if current is None:
            raise ValueError(
                "member has no assessment history; first case creates the baseline"
            )
        merged = _merge_reassessment_inputs(current["inputs_json"], edits)
        # Every explicit submission gets its own history row, including an
        # unchanged submission. No outreach-case column is updated here.
        assessment_id = _append_reassessment(
            conn, member_id, current["assessment_id"], merged
        )
        conn.commit()
        return assessment_id
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def finalize_scoring(
    assessment_id: int,
    result: dict[str, Any],
    db_path: str | Path = DEFAULT_DB_PATH,
) -> None:
    """Finalize the current pending assessment once with a supplied score result."""
    _validate_scoring(result)
    conn = _connect(db_path)
    try:
        conn.execute("BEGIN IMMEDIATE")
        _finalize_scoring(conn, assessment_id, result)
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _finalize_scoring(
    conn: sqlite3.Connection, assessment_id: int, result: dict[str, Any]
) -> None:
    # Only the latest pending assessment may transition to Scored. A trigger
    # prevents subsequent edits to any finalized scoring snapshot.
    member = conn.execute(
        "SELECT Member_ID FROM risk_assessments WHERE assessment_id=?", (assessment_id,)
    ).fetchone()
    if member is not None:
        require_operational_member(member[0], load_operational_member_ids(conn))
    cur = conn.execute(
        """UPDATE risk_assessments SET scoring_status='Scored', risk_score=?,
           band_level_priority=?, rank_priority=?, rank_context_json=?, explanation=?,
           recommendation_action=?, recommendation_reason=?, recommendation_rule_version=?,
           operational_model_name=?, model_version=?, scored_at=?
           WHERE assessment_id=? AND scoring_status='PendingScoring'
           AND assessment_id=(SELECT assessment_id FROM member_assessment_state WHERE Member_ID=risk_assessments.Member_ID)""",
        (
            result["risk_score"],
            result["band_level_priority"],
            result["rank_priority"],
            json.dumps(result["rank_context"], sort_keys=True),
            result["explanation"],
            result.get("recommendation_action", result.get("recommendation")),
            result.get("recommendation_reason"),
            result.get("recommendation_rule_version"),
            result.get("operational_model_name"),
            result["model_version"],
            _now(),
            assessment_id,
        ),
    )
    if cur.rowcount != 1:
        raise ValueError("assessment is absent, not current, or already finalized")


def _decode_assessment(row: sqlite3.Row) -> dict[str, Any]:
    result = dict(row)
    result["inputs"] = json.loads(result.pop("inputs_json"))
    rank_context = result.pop("rank_context_json")
    result["rank_context"] = json.loads(rank_context) if rank_context else None
    return result


def load_reassessment_comparison(
    member_id: int, db_path: str | Path = DEFAULT_DB_PATH
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Load the current assessment and the member's preceding saved assessment."""
    if not Path(db_path).is_file():
        raise ValueError(f"Member {member_id} was not found.")
    with closing(_connect(db_path)) as conn, conn:
        conn.execute("BEGIN")
        if (
            conn.execute(
                "SELECT 1 FROM patients WHERE Member_ID=?", (member_id,)
            ).fetchone()
            is None
        ):
            raise ValueError(f"Member {member_id} was not found.")
        if member_id not in load_operational_member_ids(conn):
            raise ValueError(f"Member {member_id} is outside the operational holdout.")
        current = conn.execute(
            """SELECT a.* FROM member_assessment_state c
               JOIN risk_assessments a USING (assessment_id, Member_ID)
               WHERE c.Member_ID=? AND EXISTS (
                   SELECT 1 FROM risk_assessments baseline
                   WHERE baseline.Member_ID=c.Member_ID AND baseline.source='baseline'
               )""",
            (member_id,),
        ).fetchone()
        if current is None:
            raise ValueError(
                f"Member {member_id} has no saved baseline assessment. "
                "The first outreach case saves the baseline."
            )
        result = _decode_assessment(current)
        try:
            if not isinstance(result["inputs"], dict):
                raise TypeError("assessment inputs must be a dictionary")
            _validate_inputs(result["inputs"])
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                "The current assessment is missing saved survey data."
            ) from exc
        previous = conn.execute(
            """SELECT * FROM risk_assessments WHERE Member_ID=? AND assessment_id<?
               ORDER BY assessment_id DESC LIMIT 1""",
            (member_id, current["assessment_id"]),
        ).fetchone()
        return result, _decode_assessment(previous) if previous is not None else None


def get_assessment(
    assessment_id: int, db_path: str | Path = DEFAULT_DB_PATH
) -> dict[str, Any] | None:
    """Load one assessment with decoded JSON snapshots."""
    conn = _connect(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM risk_assessments WHERE assessment_id=?", (assessment_id,)
        ).fetchone()
        return _decode_assessment(row) if row is not None else None
    finally:
        conn.close()


def get_current_assessment(
    member_id: int,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> dict[str, Any] | None:
    """Return a member's current-state pointer and its full assessment."""
    conn = _connect(db_path)
    try:
        row = conn.execute(
            "SELECT assessment_id, updated_at FROM member_assessment_state WHERE Member_ID=?",
            (member_id,),
        ).fetchone()
        if row is None:
            return None
        state = dict(row)
    finally:
        conn.close()
    # Current means latest submitted; it may still be awaiting scoring.
    state["Member_ID"] = member_id
    state["assessment"] = get_assessment(state["assessment_id"], db_path)
    return state
