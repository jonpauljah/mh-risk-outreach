"""Exercise operational scoring with the SQLite assessment contract."""

import json
import sqlite3
from contextlib import closing
from dataclasses import replace
from datetime import datetime

import numpy as np
import pandas as pd
import pytest
from sklearn.cluster import KMeans

from mh_risk_outreach import operational, reasons, scoring
from mh_risk_outreach.bands import BAND_LABELS
from mh_risk_outreach.config import (
    DEFAULT_CSV_PATH,
    FEATURES,
    MEMBER_ID,
    OPERATIONAL_MODEL_ENV,
    TARGET,
)
from mh_risk_outreach.datasets import split_dataset
from mh_risk_outreach.db import operational_scores
from mh_risk_outreach.db.assessments import (
    finalize_scoring,
    get_assessment,
    get_current_assessment,
    load_reassessment_comparison,
    submit_reassessment,
)
from mh_risk_outreach.db.operational_scores import (
    audit_operational_population,
    load_operational_scores,
)
from mh_risk_outreach.db.outreach import (
    accept_case,
    complete_case,
    create_case,
    get_case,
    list_member_history,
    record_case_outcome,
)
from mh_risk_outreach.db.repository import load_from_db, save_records
from mh_risk_outreach.models.train import run as train
from mh_risk_outreach.operational import (
    OPERATIONAL_SCOPE,
    finalize_operational_reassessment,
    operational_model_name,
    refresh_operational_worklist,
    score_operational_member,
    submit_operational_reassessment,
)
from mh_risk_outreach.outreach_policy import OutreachPolicy
from mh_risk_outreach.recommendations import (
    DEFAULT_RECOMMENDATION_RULES,
    SAFETY_REVIEW_ACTION,
)
from mh_risk_outreach.scoring import run as score_comparison

RECOMMENDATION_FIELDS = (
    "recommendation_action",
    "recommendation_reason",
    "recommendation_rule_version",
)


@pytest.fixture
def setup_scoring(tmp_path, monkeypatch):
    monkeypatch.delenv(OPERATIONAL_MODEL_ENV, raising=False)
    records = pd.read_csv(DEFAULT_CSV_PATH)
    records.insert(0, MEMBER_ID, range(1, len(records) + 1))
    records = (
        records.groupby(TARGET, group_keys=False)
        .sample(frac=0.04, random_state=42)
        .sort_values(MEMBER_ID)
    )
    paths = {
        "db_path": str(tmp_path / "patients.db"),
        "artifacts_dir": str(tmp_path / "artifacts"),
    }
    save_records(records, paths["db_path"])
    train(**paths)
    return paths, split_dataset(records).evaluation.sort_values(MEMBER_ID)


def test_configuration(monkeypatch):
    monkeypatch.delenv(OPERATIONAL_MODEL_ENV, raising=False)
    assert operational_model_name() == "logistic_regression"
    monkeypatch.setenv(OPERATIONAL_MODEL_ENV, "random_forest")
    assert operational_model_name() == "random_forest"
    monkeypatch.setenv(OPERATIONAL_MODEL_ENV, "all")
    with pytest.raises(ValueError, match=OPERATIONAL_MODEL_ENV):
        operational_model_name()


def test_training_members_cannot_start_operational_history(setup_scoring):
    paths, held_out = setup_scoring
    db = paths["db_path"]
    training = split_dataset(load_from_db(db)).train.iloc[0]
    member = int(training[MEMBER_ID])
    refresh_operational_worklist(**paths)
    preview = score_operational_member(
        int(held_out[MEMBER_ID].iat[0]), held_out.iloc[0][FEATURES].to_dict(), **paths
    )

    with pytest.raises(ValueError, match="outside the operational population"):
        score_operational_member(member, training[FEATURES].to_dict(), **paths)
    with pytest.raises(ValueError, match="outside the operational population"):
        submit_reassessment(member, {"Suicidal_Thoughts": 1}, db)
    with pytest.raises(ValueError, match="outside the operational population"):
        create_case(member, str(preview["recommendation_action"]), preview, db)
    assert list_member_history(member, db) == {"assessments": [], "cases": []}


def test_legacy_worklist_recovery_preserves_history_and_live_safety(setup_scoring):
    paths, held_out = setup_scoring
    db = paths["db_path"]
    split = split_dataset(load_from_db(db))
    training = split.train.loc[split.train["Self_Harm_Thoughts"].eq(1)].iloc[0]
    outside_member = int(training[MEMBER_ID])
    model = operational_model_name()
    published = refresh_operational_worklist(**paths)
    version = published["model_version"].iat[0]
    member = int(published.loc[~published["safety_review_required"], MEMBER_ID].iat[0])
    inputs = held_out.set_index(MEMBER_ID).loc[member, FEATURES].to_dict()
    create_case(member, "Contact", db_path=db)
    pending = submit_reassessment(member, {"Suicidal_Thoughts": 1}, db)
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("DELETE FROM operational_scores")
        conn.execute(
            """INSERT INTO operational_scores
               SELECT Member_ID, ?, ?, 75, 'High', ROW_NUMBER() OVER (ORDER BY Member_ID),
                      'Legacy evidence', 0, NULL, NULL, 0, 'legacy', '2026-11-16'
               FROM patients""",
            (model, version),
        )
        legacy_baseline = conn.execute(
            """INSERT INTO risk_assessments
               (Member_ID, source, created_at, inputs_json, scoring_status, risk_score,
                band_level_priority, rank_priority, rank_context_json, explanation,
                recommendation_action, operational_model_name, model_version, scored_at)
               VALUES (?, 'baseline', '2026-11-16', ?, 'Scored', 75,
                       'High', 1, '{"scope":"all_imported_members"}', 'Legacy evidence',
                       'Contact', ?, ?, '2026-11-16')""",
            (outside_member, json.dumps(training[FEATURES].to_dict()), model, version),
        ).lastrowid
        legacy_pending = conn.execute(
            """INSERT INTO risk_assessments
               (Member_ID, source, created_at, inputs_json, scoring_status)
               VALUES (?, 'reassessment', '2026-11-16', ?, 'PendingScoring')""",
            (outside_member, json.dumps(training[FEATURES].to_dict())),
        ).lastrowid
        legacy_case = conn.execute(
            """INSERT INTO outreach_cases
               (Member_ID, assessment_id, status, recommended_action, created_at)
               VALUES (?, ?, 'Pending', 'Contact', '2026-11-16')""",
            (outside_member, legacy_baseline),
        ).lastrowid
        conn.execute(
            "INSERT INTO member_assessment_state VALUES (?, ?, '2026-11-16')",
            (outside_member, legacy_pending),
        )

    policy = OutreachPolicy(3, **paths)
    legacy_history = list_member_history(outside_member, db)
    held_out_history = list_member_history(member, db)
    audit = audit_operational_population(db)
    assert audit.published_count == len(split.train) + len(held_out)
    assert audit.requires_refresh
    assert audit.excluded_assessments == [
        (outside_member, legacy_baseline, "Scored"),
        (outside_member, legacy_pending, "PendingScoring"),
    ]
    assert audit.excluded_cases == [(outside_member, legacy_case, "Pending")]
    worklists = policy.worklists()
    assert worklists.requires_score_refresh
    assert worklists.standard_slots == 1  # Both existing active cases consume K.
    assert worklists.standard_outreach == ()
    assert outside_member not in {c.member_id for c in worklists.safety_review}
    concern = next(c for c in worklists.safety_review if c.member_id == member)
    assert concern.pending_scoring and not concern.selectable
    assert concern.cohort_id is None
    other_member = int(held_out.loc[held_out[MEMBER_ID].ne(member), MEMBER_ID].iat[0])
    for operation in (
        lambda: load_operational_scores(db),
        lambda: score_operational_member(member, inputs, **paths),
        lambda: finalize_operational_reassessment(pending, **paths),
        lambda: create_case(other_member, "Contact", db_path=db),
    ):
        with pytest.raises(ValueError, match="refresh scoring"):
            operation()
    with pytest.raises(ValueError, match="outside the operational population"):
        score_operational_member(outside_member, training[FEATURES].to_dict(), **paths)

    recovered = refresh_operational_worklist(**paths)
    assert set(recovered[MEMBER_ID]) == set(held_out[MEMBER_ID])
    assert not policy.worklists().requires_score_refresh
    assert list_member_history(outside_member, db) == legacy_history
    assert list_member_history(member, db) == held_out_history
    with pytest.raises(ValueError, match="current pending reassessment"):
        finalize_operational_reassessment(legacy_pending, **paths)
    with pytest.raises(ValueError, match="outside the operational population"):
        submit_reassessment(outside_member, {}, db)
    with pytest.raises(ValueError, match="outside the operational population"):
        create_case(outside_member, "Contact", db_path=db)
    preview = score_operational_member(member, inputs, **paths)
    with pytest.raises(ValueError, match="outside the operational population"):
        finalize_scoring(legacy_pending, preview, db)
    assert list_member_history(outside_member, db) == legacy_history


def test_policy_uses_published_scores_and_finalized_recommendations(
    setup_scoring, monkeypatch
):
    paths, records = setup_scoring
    db = paths["db_path"]
    policy = OutreachPolicy(1, **paths)
    published = refresh_operational_worklist(**paths)
    (selected,) = policy.worklists().standard_outreach
    assert selected.recommendation_action is not None

    def reject_model_load(*args, **kwargs):
        pytest.fail("case creation should use the recommendation saved at publication")

    with monkeypatch.context() as patch:
        patch.setattr(operational, "load_scoring_artifact", reject_model_load)
        case_id = policy.create_case(selected)
    baseline_case = get_case(case_id, db)
    row = published.loc[published[MEMBER_ID].eq(selected.member_id)].iloc[0]
    inputs = records.loc[records[MEMBER_ID].eq(selected.member_id), FEATURES]
    preview = score_operational_member(
        selected.member_id, inputs.iloc[0].to_dict(), **paths
    )
    assert baseline_case["risk_score"] == row["risk_score"]
    assert baseline_case["model_version"] == row["model_version"]
    assert baseline_case["band_level_priority"] == row["band_level_priority"]
    assert baseline_case["recommended_action"] == preview["recommendation_action"]
    assert baseline_case["recommendation_reason"] == preview["recommendation_reason"]
    assert baseline_case["recommended_action"] == selected.recommendation_action
    assert baseline_case["recommendation_reason"] == selected.recommendation_reason

    assessment_id = submit_reassessment(
        selected.member_id, {"Suicidal_Thoughts": 1}, db
    )
    pending = next(
        c for c in policy.worklists().safety_review if c.member_id == selected.member_id
    )
    assert pending.pending_scoring and not pending.selectable
    finalize_operational_reassessment(assessment_id, **paths)
    accept_case(case_id, db, expected_action=baseline_case["recommended_action"])
    record_case_outcome(case_id, "Reached — engaged", db)
    complete_case(case_id, db, expected_outcome="Reached — engaged")
    no_standard_slots = replace(policy, capacity=0)
    concern = next(
        c
        for c in no_standard_slots.worklists().safety_review
        if c.member_id == selected.member_id
    )
    assert concern.selectable
    flagged_case = get_case(no_standard_slots.create_case(concern), db)
    saved_assessment = get_assessment(assessment_id, db)
    assert flagged_case["assessment_id"] == assessment_id
    assert flagged_case["recommended_action"] == SAFETY_REVIEW_ACTION
    assert (
        flagged_case["band_level_priority"] == saved_assessment["band_level_priority"]
    )


def test_candidate_is_read_only_and_snapshots_survive_refresh(
    setup_scoring, monkeypatch
):
    paths, records = setup_scoring
    db = paths["db_path"]
    original_split = split_dataset(load_from_db(db))
    published = refresh_operational_worklist(**paths)
    assert len(published) == len(records)
    assert set(published[MEMBER_ID]) == set(original_split.evaluation[MEMBER_ID])
    assert set(published[MEMBER_ID]).isdisjoint(original_split.train[MEMBER_ID])
    assert published["operational_model_name"].eq("logistic_regression").all()
    assert published["rank_priority"].tolist() == list(range(1, len(records) + 1))
    with closing(sqlite3.connect(db)) as conn:
        for table in ("risk_assessments", "outreach_cases", "member_assessment_state"):
            assert conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0

    train("xgboost", **paths)

    def unexpected_fit(*args, **kwargs):
        pytest.fail("scoring must use stored cut points")

    monkeypatch.setattr(KMeans, "fit", unexpected_fit)
    original = load_operational_scores(db)
    baseline_row = published.loc[~published["safety_review_required"]].iloc[-1]
    member = int(baseline_row[MEMBER_ID])
    inputs = records.loc[records[MEMBER_ID].eq(member), FEATURES].iloc[0].to_dict()
    baseline_score = score_operational_member(member, inputs, **paths)
    assert baseline_score["risk_score"] == pytest.approx(baseline_row["risk_score"])
    assert baseline_score["band_level_priority"] == baseline_row["band_level_priority"]
    assert baseline_score["rank_priority"] == baseline_row["rank_priority"]
    assert baseline_score["rank_context"]["scope"] == OPERATIONAL_SCOPE
    assert baseline_score["rank_context"]["cohort_size"] == len(records)
    assert baseline_score["rank_context"]["cohort_id"] == baseline_row["cohort_id"]
    pd.testing.assert_frame_equal(load_operational_scores(db), original)

    baseline_action = baseline_score["recommendation_action"]
    case_id = create_case(member, baseline_action, baseline_score, db_path=db)
    baseline_id = get_case(case_id, db)["assessment_id"]
    baseline = get_assessment(baseline_id, db)
    assert baseline["source"] == "baseline"
    assert baseline["inputs"] == inputs
    assert get_current_assessment(member, db)["assessment"] == baseline
    assert_snapshot_matches_worklist(baseline, baseline_row, len(records))
    assert baseline["rank_context"] == baseline_score["rank_context"]
    assert datetime.fromisoformat(baseline["scored_at"]) >= datetime.fromisoformat(
        baseline["rank_context"]["calculated_at"]
    )
    for field in RECOMMENDATION_FIELDS:
        assert baseline[field] == baseline_score[field]
    accept_case(case_id, db, expected_action=baseline_action)
    record_case_outcome(case_id, "Reached — engaged", db)
    complete_case(case_id, db, expected_outcome="Reached — engaged")
    original_case = get_case(case_id, db)
    with pytest.raises(ValueError, match="already been used"):
        create_case(member, baseline_action, db_path=db)
    assert original_case["rank_context"] == baseline["rank_context"]
    assert original_case["recommended_action"] == baseline_action
    for field in RECOMMENDATION_FIELDS[1:]:
        assert original_case[field] == baseline_score[field]

    pending_id = submit_reassessment(
        member, {"Self_Harm_Thoughts": 1, "Sleep_Trouble": 1}, db
    )
    pending = get_assessment(pending_id, db)
    with pytest.raises(ValueError, match="pending scoring"):
        create_case(member, "Contact", db_path=db)
    candidate = score_operational_member(member, pending["inputs"], **paths)
    assert candidate["rank_context"]["safety_review_required"] is True
    assert candidate["rank_priority"] < baseline_score["rank_priority"]
    assert candidate["recommendation_action"] == "Human-led safety review"
    assert candidate["recommendation_rule_version"] == "outreach-rules-v1"
    assert get_assessment(pending_id, db) == pending
    pd.testing.assert_frame_equal(load_operational_scores(db), original)

    pending_worklist = refresh_operational_worklist(**paths).set_index(MEMBER_ID)
    pending_row = pending_worklist.loc[member]
    assert pending_row["inputs_pending_scoring"]
    assert pending_row["score_assessment_id"] == baseline_id
    assert pending_row["safety_assessment_id"] == pending_id
    assert pending_row["safety_review_required"]
    assert pending_row["band_level_priority"] == baseline_score["band_level_priority"]
    assert pending_row["risk_score"] == pytest.approx(baseline_score["risk_score"])

    peer = int(published.loc[~published["safety_review_required"], MEMBER_ID].iat[0])
    peer_case_id = create_case(peer, "Contact", db_path=db)
    peer_baseline_id = get_case(peer_case_id, db)["assessment_id"]
    peer_pending_id = submit_reassessment(peer, {"Self_Harm_Thoughts": 1}, db)
    peer_pending = get_assessment(peer_pending_id, db)

    before_rejection = load_operational_scores(db)
    before_history = list_member_history(member, db)
    matching = {field: candidate[field] for field in RECOMMENDATION_FIELDS}
    for field, mismatched in zip(
        RECOMMENDATION_FIELDS,
        ("General wellness check-in", "Stale reason", "old-v1"),
        strict=True,
    ):
        with pytest.raises(ValueError, match=field):
            finalize_operational_reassessment(
                pending_id, **(matching | {field: mismatched}), **paths
            )
        assert get_current_assessment(member, db)["assessment"] == pending
        assert list_member_history(member, db) == before_history
        pd.testing.assert_frame_equal(load_operational_scores(db), before_rejection)

    finalize_operational_reassessment(pending_id, **matching, **paths)
    finalized = get_assessment(pending_id, db)
    refreshed_worklist = load_operational_scores(db).set_index(MEMBER_ID)
    refreshed = refreshed_worklist.loc[member]
    peer_row = refreshed_worklist.loc[peer]
    assert peer_row["inputs_pending_scoring"]
    assert peer_row["score_assessment_id"] == peer_baseline_id
    assert peer_row["safety_assessment_id"] == peer_pending_id
    assert peer_row["safety_review_required"]
    assert get_assessment(peer_pending_id, db) == peer_pending
    assert finalized["scoring_status"] == "Scored"
    assert finalized["created_at"] == pending["created_at"]
    assert finalized["inputs"] == pending["inputs"]
    assert get_current_assessment(member, db)["assessment"] == finalized
    assert not refreshed["inputs_pending_scoring"]
    assert refreshed["score_assessment_id"] == pending_id
    assert refreshed["safety_assessment_id"] == pending_id
    assert refreshed["cohort_id"] != pending_row["cohort_id"]
    assert finalized["rank_priority"] < baseline["rank_priority"]
    assert (
        refreshed_worklist["rank_priority"].drop(member).sort_index()
        != original.set_index(MEMBER_ID)["rank_priority"].drop(member).sort_index()
    ).any()
    assert_snapshot_matches_worklist(finalized, refreshed, len(records))
    assert set(refreshed_worklist.index) == set(published[MEMBER_ID])
    assert finalized["rank_context"]["calculated_at"] == refreshed["calculated_at"]
    for field in RECOMMENDATION_FIELDS:
        assert finalized[field] == candidate[field]
    reused_case_id = create_case(member, candidate["recommendation_action"], db_path=db)
    reused_case = get_case(reused_case_id, db)
    assert reused_case["assessment_id"] == pending_id
    assert reused_case["recommended_action"] == candidate["recommendation_action"]
    for field in RECOMMENDATION_FIELDS[1:]:
        assert reused_case[field] == finalized[field]
    expected_history = {
        "assessments": [baseline, finalized],
        "cases": [original_case, reused_case],
    }
    assert list_member_history(member, db) == expected_history
    published_after_finalization = load_operational_scores(db)
    with pytest.raises(ValueError, match="current pending reassessment"):
        finalize_operational_reassessment(pending_id, **paths)
    pd.testing.assert_frame_equal(
        load_operational_scores(db), published_after_finalization
    )

    refresh_operational_worklist(**paths)
    before_comparison = load_operational_scores(db)
    score_comparison(**paths)
    pd.testing.assert_frame_equal(load_operational_scores(db), before_comparison)
    monkeypatch.setenv(OPERATIONAL_MODEL_ENV, "xgboost")
    switched = refresh_operational_worklist(**paths)
    assert switched["operational_model_name"].eq("xgboost").all()
    assert set(switched[MEMBER_ID]) == set(published[MEMBER_ID])
    assert list_member_history(member, db) == expected_history
    with closing(sqlite3.connect(db)) as conn:
        imported = pd.read_sql_query("SELECT * FROM patients", conn)
    assert imported.set_index(MEMBER_ID).loc[member, FEATURES].to_dict() == inputs
    pd.testing.assert_frame_equal(
        split_dataset(imported).evaluation, original_split.evaluation
    )


def assert_snapshot_matches_worklist(snapshot, row, cohort_size):
    for field in (
        "risk_score",
        "band_level_priority",
        "rank_priority",
        "operational_model_name",
        "model_version",
    ):
        assert snapshot[field] == row[field]
    assert snapshot["explanation"] == row["reasoning"]
    context = snapshot["rank_context"]
    assert context["cohort_id"] == row["cohort_id"]
    assert context["cohort_calculated_at"] == row["calculated_at"]
    assert context["scope"] == OPERATIONAL_SCOPE
    assert context["cohort_size"] == cohort_size
    assert context["safety_review_required"] == bool(row["safety_review_required"])


def test_operational_rules_use_the_members_evidence_independently_of_display_text(
    setup_scoring, monkeypatch
):
    paths, records = setup_scoring
    db = paths["db_path"]
    published = refresh_operational_worklist(**paths)
    member = int(published.loc[~published["safety_review_required"], MEMBER_ID].iat[0])
    member_position = records[MEMBER_ID].tolist().index(member)
    create_case(member, "Contact", db_path=db)
    pending_id = submit_reassessment(
        member,
        {"Feeling_Sad_Down": 8, "Anxious_Nervous": 0, "Social_Support": 4},
        db,
    )
    inputs = get_assessment(pending_id, db)["inputs"]

    def contributions(_, prepared, *args, **kwargs):
        signed = pd.DataFrame(0.0, index=prepared.index, columns=prepared.columns)
        signed["Feeling_Sad_Down"] = 1.0
        signed["Social_Support"] = -2.0
        target_position = 0 if len(prepared) == 1 else member_position
        signed.iloc[target_position, signed.columns.get_loc("Social_Support")] = 2.0
        return signed.to_numpy()

    monkeypatch.setattr(reasons, "shap_contributions", contributions)
    rules = replace(
        DEFAULT_RECOMMENDATION_RULES, version="test-rules-v2", social_support_max=4
    )
    default_candidate = score_operational_member(member, inputs, **paths)
    assert default_candidate["recommendation_action"] == (
        "Behavioral-health resource review"
    )
    candidate = score_operational_member(
        member, inputs, recommendation_rules=rules, **paths
    )
    assert candidate["recommendation_action"] == "Social-support referral"
    assert candidate["recommendation_rule_version"] == "test-rules-v2"

    monkeypatch.setattr(reasons, "_describe", lambda *_: "different display wording")
    updated_candidate = score_operational_member(
        member, inputs, recommendation_rules=rules, **paths
    )
    assert updated_candidate["explanation"] == "different display wording"
    assert candidate["explanation"] != updated_candidate["explanation"]
    for field in RECOMMENDATION_FIELDS:
        assert candidate[field] == updated_candidate[field]

    finalize_operational_reassessment(pending_id, recommendation_rules=rules, **paths)
    finalized = get_assessment(pending_id, db)
    assert finalized["model_version"] == candidate["model_version"]
    assert finalized["explanation"] == updated_candidate["explanation"]
    for field in RECOMMENDATION_FIELDS:
        assert finalized[field] == candidate[field]


def test_candidate_recommendations_across_risk_bands(setup_scoring, monkeypatch):
    paths, records = setup_scoring
    refresh_operational_worklist(**paths)
    artifact = operational.load_scoring_artifact(
        operational_model_name(), paths["artifacts_dir"]
    )._replace(cut_points=(20.0, 40.0, 60.0, 80.0))
    monkeypatch.setattr(operational, "load_scoring_artifact", lambda *_, **__: artifact)
    risk_score = 0.0
    monkeypatch.setattr(
        scoring, "predict_risk_scores", lambda *_: np.array([risk_score])
    )
    row = records.iloc[0]
    member = int(row[MEMBER_ID])
    inputs = row[FEATURES].to_dict()

    for risk_score, band in zip((10, 30, 50, 70, 90), BAND_LABELS, strict=True):
        for self_harm, suicidal in ((1, 0), (0, 1), (1, 1)):
            candidate = score_operational_member(
                member,
                inputs
                | {"Self_Harm_Thoughts": self_harm, "Suicidal_Thoughts": suicidal},
                **paths,
            )
            assert candidate["band_level_priority"] == band
            assert candidate["recommendation_action"] == "Human-led safety review"

    risk_score = 90
    candidate = score_operational_member(
        member,
        inputs
        | {
            "Self_Harm_Thoughts": 0,
            "Suicidal_Thoughts": 0,
            "Feeling_Sad_Down": 7,
            "Anxious_Nervous": 7,
            "Social_Support": 4,
            "Financial_Stress": 7,
            "Work_Stress_Level": 7,
            "Sleep_Hours_Night": 7,
        },
        **paths,
    )
    assert candidate["band_level_priority"] == "Very High"
    assert candidate["recommendation_action"] == "General wellness check-in"


@pytest.mark.parametrize("failed_table", ["risk_assessments", "outreach_cases"])
def test_first_case_requires_published_member_and_rolls_back_on_insert_failure(
    setup_scoring, failed_table
):
    paths, records = setup_scoring
    db = paths["db_path"]
    member = int(records[MEMBER_ID].iat[0])
    with pytest.raises(ValueError, match="no published operational worklist score"):
        create_case(member, "Contact", db_path=db)
    assert get_current_assessment(member, db) is None
    assert list_member_history(member, db) == {"assessments": [], "cases": []}

    refresh_operational_worklist(**paths)
    original = load_operational_scores(db)
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute(
            f"""CREATE TRIGGER fail_first_case_insert BEFORE INSERT ON {failed_table}
                BEGIN SELECT RAISE(ABORT, 'injected failure'); END"""
        )
    with pytest.raises(sqlite3.IntegrityError, match="injected failure"):
        create_case(member, "Contact", db_path=db)
    assert get_current_assessment(member, db) is None
    assert list_member_history(member, db) == {"assessments": [], "cases": []}
    pd.testing.assert_frame_equal(load_operational_scores(db), original)


def test_operational_finalization_rejects_superseded_and_rolls_back(
    setup_scoring, monkeypatch
):
    paths, records = setup_scoring
    db = paths["db_path"]
    member = int(records[MEMBER_ID].iat[0])
    refresh_operational_worklist(**paths)
    create_case(member, "Contact", db_path=db)
    superseded_id = submit_reassessment(member, {"Sleep_Trouble": 1}, db)
    superseded = get_assessment(superseded_id, db)
    pending_id = submit_reassessment(member, {}, db)
    pending_state = get_current_assessment(member, db)
    assert pending_id != superseded_id
    assert pending_state["assessment"]["inputs"] == superseded["inputs"]
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("DELETE FROM operational_scores")
    with pytest.raises(ValueError, match="no operational worklist"):
        finalize_operational_reassessment(pending_id, **paths)
    assert get_current_assessment(member, db) == pending_state

    refresh_operational_worklist(**paths)
    original = load_operational_scores(db)
    with pytest.raises(ValueError, match="current pending reassessment"):
        finalize_operational_reassessment(superseded_id, **paths)
    monkeypatch.setenv(OPERATIONAL_MODEL_ENV, "random_forest")
    with pytest.raises(ValueError, match="refresh scoring"):
        finalize_operational_reassessment(pending_id, **paths)
    monkeypatch.delenv(OPERATIONAL_MODEL_ENV)
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("UPDATE operational_scores SET model_version='outdated'")
    outdated = load_operational_scores(db)
    with pytest.raises(ValueError, match="refresh scoring"):
        finalize_operational_reassessment(pending_id, **paths)
    pd.testing.assert_frame_equal(load_operational_scores(db), outdated)
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute(
            "UPDATE operational_scores SET model_version=?",
            (original["model_version"].iat[0],),
        )
        conn.execute(
            """CREATE TRIGGER fail_finalized_worklist_insert
               BEFORE INSERT ON operational_scores WHEN NEW.rank_priority = 2
               BEGIN SELECT RAISE(ABORT, 'injected failure'); END"""
        )
    with pytest.raises(sqlite3.IntegrityError, match="injected failure"):
        finalize_operational_reassessment(pending_id, **paths)
    assert get_current_assessment(member, db) == pending_state
    assert get_assessment(superseded_id, db) == superseded
    pd.testing.assert_frame_equal(load_operational_scores(db), original)

    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("DROP TRIGGER fail_finalized_worklist_insert")
    candidate = score_operational_member(
        member, pending_state["assessment"]["inputs"], **paths
    )
    finalize_operational_reassessment(pending_id, **paths)
    finalized = get_assessment(pending_id, db)
    for field in RECOMMENDATION_FIELDS:
        assert finalized[field] == candidate[field]


@pytest.mark.parametrize(
    "change", ["assessment inputs", "operational worklist", "operational model"]
)
@pytest.mark.parametrize("append", [False, True])
def test_operational_finalization_rejects_concurrent_changes(
    setup_scoring, monkeypatch, change, append
):
    paths, records = setup_scoring
    db = paths["db_path"]
    member = int(records[MEMBER_ID].iat[0])
    refresh_operational_worklist(**paths)
    create_case(member, "Contact", db_path=db)
    if not append:
        submit_reassessment(member, {"Sleep_Trouble": 1}, db)
    original = get_current_assessment(member, db)["assessment"]
    score_members = operational.score_members
    latest_worklist = None
    latest_state = None

    def score_with_concurrent_change(*args, **kwargs):
        nonlocal latest_worklist, latest_state
        scored = score_members(*args, **kwargs)
        monkeypatch.setattr(operational, "score_members", score_members)
        if change == "assessment inputs":
            submit_reassessment(member, {"Self_Harm_Thoughts": 1}, db)
        elif change == "operational worklist":
            refresh_operational_worklist(**paths)
        else:
            monkeypatch.setenv(OPERATIONAL_MODEL_ENV, "xgboost")
        latest_worklist = load_operational_scores(db)
        latest_state = get_current_assessment(member, db)
        return scored

    monkeypatch.setattr(operational, "score_members", score_with_concurrent_change)
    with pytest.raises(ValueError, match=f"{change} changed during scoring"):
        if append:
            submit_operational_reassessment(
                member,
                {"Sleep_Trouble": 1},
                expected_assessment_id=original["assessment_id"],
                **paths,
            )
        else:
            finalize_operational_reassessment(original["assessment_id"], **paths)
    assert get_assessment(original["assessment_id"], db) == original
    assert get_current_assessment(member, db) == latest_state
    pd.testing.assert_frame_equal(load_operational_scores(db), latest_worklist)


@pytest.mark.parametrize("append", [False, True])
def test_finalization_checks_artifact_version_under_publication_lock(
    setup_scoring, monkeypatch, append
):
    paths, records = setup_scoring
    db = paths["db_path"]
    member = int(records[MEMBER_ID].iat[0])
    refresh_operational_worklist(**paths)
    original = load_operational_scores(db)
    create_case(member, "Contact", db_path=db)
    if not append:
        submit_reassessment(member, {"Sleep_Trouble": 1}, db)
    state = get_current_assessment(member, db)
    history = list_member_history(member, db)
    artifact_model_version = operational.artifact_model_version

    def version_with_concurrent_retraining(*args):
        with closing(sqlite3.connect(db, timeout=0)) as probe:
            try:
                probe.execute("BEGIN IMMEDIATE")
            except sqlite3.OperationalError as exc:
                assert exc.sqlite_errorcode == sqlite3.SQLITE_BUSY
                return "new"
        return artifact_model_version(*args)

    monkeypatch.setattr(
        operational, "artifact_model_version", version_with_concurrent_retraining
    )
    with pytest.raises(ValueError, match="operational model changed during scoring"):
        if append:
            submit_operational_reassessment(
                member,
                {"Sleep_Trouble": 1},
                expected_assessment_id=state["assessment_id"],
                **paths,
            )
        else:
            finalize_operational_reassessment(state["assessment_id"], **paths)
    assert get_current_assessment(member, db) == state
    assert list_member_history(member, db) == history
    pd.testing.assert_frame_equal(load_operational_scores(db), original)


def test_reassessment_comparison_does_not_create_database(tmp_path):
    missing = tmp_path / "missing.db"
    with pytest.raises(ValueError, match="Member 1 was not found"):
        load_reassessment_comparison(1, missing)
    assert not missing.exists()


def test_manual_submission_rejects_review_of_in_place_finalized_assessment(
    setup_scoring,
):
    paths, records = setup_scoring
    db = paths["db_path"]
    member = int(records[MEMBER_ID].iat[0])
    refresh_operational_worklist(**paths)
    create_case(member, "Contact", db_path=db)
    assessment_id = submit_reassessment(member, {}, db)
    reviewed, _ = load_reassessment_comparison(member, db)
    assert reviewed["scoring_status"] == "PendingScoring"

    finalize_operational_reassessment(assessment_id, **paths)
    original = load_operational_scores(db)
    history = list_member_history(member, db)
    assert get_assessment(assessment_id, db)["scoring_status"] == "Scored"
    with pytest.raises(ValueError, match="current assessment changed; reload"):
        submit_operational_reassessment(
            member,
            {},
            expected_assessment_id=reviewed["assessment_id"],
            expected_scoring_status=reviewed["scoring_status"],
            **paths,
        )

    assert list_member_history(member, db) == history
    pd.testing.assert_frame_equal(load_operational_scores(db), original)


def test_manual_submission_preserves_large_peer_provenance(setup_scoring):
    paths, records = setup_scoring
    db = paths["db_path"]
    member, peer = map(int, records[MEMBER_ID].iloc[:2])
    training_member = int(split_dataset(load_from_db(db)).train[MEMBER_ID].iat[0])
    refresh_operational_worklist(**paths)
    create_case(member, "Contact", db_path=db)
    original, _ = load_reassessment_comparison(member, db)
    # Advance SQLite's next assessment ID beyond the exact float range.
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute(
            """INSERT INTO risk_assessments
               (assessment_id, Member_ID, source, created_at, inputs_json, scoring_status)
               VALUES (?, ?, 'reassessment', '2026-11-16', ?, 'PendingScoring')""",
            (2**53, training_member, json.dumps(original["inputs"])),
        )
    create_case(peer, "Contact", db_path=db)
    peer_id = get_current_assessment(peer, db)["assessment_id"]
    assert peer_id == 2**53 + 1

    scored_id = submit_operational_reassessment(
        member, {}, expected_assessment_id=original["assessment_id"], **paths
    )
    with closing(sqlite3.connect(db)) as conn:
        saved = conn.execute(
            """SELECT Member_ID, score_assessment_id, safety_assessment_id
               FROM operational_scores WHERE Member_ID IN (?, ?)""",
            (member, peer),
        ).fetchall()
        assert not conn.execute(
            "PRAGMA foreign_key_check(operational_scores)"
        ).fetchall()
    assert set(saved) == {(member, scored_id, scored_id), (peer, peer_id, peer_id)}


def test_manual_submission_scores_and_preserves_history(setup_scoring):
    paths, records = setup_scoring
    db = paths["db_path"]
    published = refresh_operational_worklist(**paths)
    member = int(published.loc[~published["safety_review_required"], MEMBER_ID].iat[0])
    unassessed = next(int(value) for value in records[MEMBER_ID] if value != member)
    training = int(split_dataset(load_from_db(db)).train[MEMBER_ID].iat[0])
    for invalid, message in (
        (-1, "was not found"),
        (training, "outside the operational holdout"),
        (unassessed, "no saved baseline assessment"),
    ):
        with pytest.raises(ValueError, match=message):
            load_reassessment_comparison(invalid, db)
        with pytest.raises(ValueError, match=message):
            submit_operational_reassessment(
                invalid, {}, expected_assessment_id=1, **paths
            )

    case_id = create_case(member, "Contact", db_path=db)
    original_case = get_case(case_id, db)
    baseline, previous = load_reassessment_comparison(member, db)
    assert previous is None
    baseline_id = baseline["assessment_id"]
    before_submission = load_operational_scores(db)
    with pytest.raises(ValueError, match="exactly the 50 survey fields"):
        submit_operational_reassessment(
            member, {TARGET: 1}, expected_assessment_id=baseline_id, **paths
        )
    with pytest.raises(ValueError, match="invalid model input.*Sleep_Trouble"):
        submit_operational_reassessment(
            member, {"Sleep_Trouble": 11}, expected_assessment_id=baseline_id, **paths
        )
    assert load_reassessment_comparison(member, db) == (baseline, None)
    pd.testing.assert_frame_equal(load_operational_scores(db), before_submission)

    edits = {"Suicidal_Thoughts": 1}
    updated = {**baseline["inputs"], **edits}
    preview = score_operational_member(member, updated, **paths)
    scored_id = submit_operational_reassessment(
        member,
        edits,
        expected_assessment_id=baseline_id,
        expected_scoring_status=baseline["scoring_status"],
        **paths,
    )
    scored, previous = load_reassessment_comparison(member, db)
    assert previous == baseline
    assert scored["assessment_id"] == scored_id
    assert scored["inputs"] == updated
    assert scored["scoring_status"] == "Scored"
    assert scored["risk_score"] == pytest.approx(preview["risk_score"])
    for field in (
        "band_level_priority",
        "rank_priority",
        "explanation",
        *RECOMMENDATION_FIELDS,
    ):
        assert scored[field] == preview[field]

    refreshed = load_operational_scores(db)
    row = refreshed.loc[refreshed[MEMBER_ID].eq(member)].iloc[0]
    assert len(refreshed) == len(records)
    assert row["score_assessment_id"] == row["safety_assessment_id"] == scored_id
    assert not row["inputs_pending_scoring"]
    assert row["safety_review_required"]
    assert scored["rank_context"]["cohort_id"] == row["cohort_id"]
    assert scored["rank_context"]["cohort_size"] == len(records)
    assert get_case(case_id, db) == original_case
    with pytest.raises(ValueError, match="current assessment changed"):
        submit_operational_reassessment(
            member, edits, expected_assessment_id=baseline_id, **paths
        )
    pd.testing.assert_frame_equal(load_operational_scores(db), refreshed)

    unchanged_id = submit_operational_reassessment(
        member, {}, expected_assessment_id=scored_id, **paths
    )
    unchanged, previous = load_reassessment_comparison(member, db)
    assert unchanged["assessment_id"] == unchanged_id != scored_id
    assert unchanged["inputs"] == updated
    assert previous == scored

    with closing(sqlite3.connect(db)) as conn, conn:
        malformed = conn.execute(
            """INSERT INTO risk_assessments
               (Member_ID, source, created_at, inputs_json, scoring_status)
               VALUES (?, 'reassessment', '2026-11-16', ?, 'PendingScoring')""",
            (member, json.dumps({**updated, "Sleep_Trouble": "unknown"})),
        ).lastrowid
        conn.execute(
            "UPDATE member_assessment_state SET assessment_id=? WHERE Member_ID=?",
            (malformed, member),
        )
    with pytest.raises(ValueError, match="missing saved survey data"):
        load_reassessment_comparison(member, db)


@pytest.mark.parametrize(
    ("trigger_event", "trigger_condition", "message"),
    [
        ("UPDATE ON member_assessment_state", "", "assessment inputs changed"),
        (
            "INSERT ON operational_scores",
            "WHEN NEW.rank_priority=2",
            "cover the held-out",
        ),
    ],
)
def test_manual_submission_rolls_back_if_persistence_is_incomplete(
    setup_scoring, trigger_event, trigger_condition, message
):
    paths, records = setup_scoring
    db = paths["db_path"]
    member = int(records[MEMBER_ID].iat[0])
    refresh_operational_worklist(**paths)
    create_case(member, "Contact", db_path=db)
    original = load_operational_scores(db)
    history = list_member_history(member, db)
    state = get_current_assessment(member, db)
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute(
            f"""CREATE TRIGGER suppress_write BEFORE {trigger_event} {trigger_condition}
                BEGIN SELECT RAISE(IGNORE); END"""
        )

    with pytest.raises(ValueError, match=message):
        submit_operational_reassessment(
            member,
            {"Sleep_Trouble": 1},
            expected_assessment_id=state["assessment_id"],
            **paths,
        )
    assert list_member_history(member, db) == history
    assert get_current_assessment(member, db) == state
    pd.testing.assert_frame_equal(load_operational_scores(db), original)


def test_manual_submission_rechecks_holdout_before_publication(
    setup_scoring, monkeypatch
):
    paths, records = setup_scoring
    db = paths["db_path"]
    member, peer = map(int, records[MEMBER_ID].iloc[:2])
    refresh_operational_worklist(**paths)
    create_case(member, "Contact", db_path=db)
    original = load_operational_scores(db)
    state = get_current_assessment(member, db)
    history = list_member_history(member, db)
    changed_holdout = set(records[MEMBER_ID]) - {peer}

    with monkeypatch.context() as changed:
        changed.setattr(
            operational_scores,
            "load_operational_member_ids",
            lambda conn: changed_holdout,
        )
        with pytest.raises(ValueError, match="cover the held-out population"):
            submit_operational_reassessment(
                member, {}, expected_assessment_id=state["assessment_id"], **paths
            )

    assert get_current_assessment(member, db) == state
    assert list_member_history(member, db) == history
    pd.testing.assert_frame_equal(load_operational_scores(db), original)


def test_model_switch_requires_refresh_and_failed_refresh_preserves_worklist(
    setup_scoring, monkeypatch
):
    paths, records = setup_scoring
    db = paths["db_path"]
    refresh_operational_worklist(**paths)
    original = load_operational_scores(db)
    row = records.iloc[0]
    member = int(row[MEMBER_ID])
    inputs = row[FEATURES].to_dict()

    train("xgboost", **paths)
    monkeypatch.setenv(OPERATIONAL_MODEL_ENV, "xgboost")
    with pytest.raises(ValueError, match="refresh scoring"):
        score_operational_member(member, inputs, **paths)
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute(
            """CREATE TRIGGER fail_worklist_insert BEFORE INSERT ON operational_scores
               WHEN NEW.rank_priority = 2
               BEGIN SELECT RAISE(ABORT, 'injected failure'); END"""
        )
    with pytest.raises(sqlite3.IntegrityError, match="injected failure"):
        refresh_operational_worklist(**paths)
    pd.testing.assert_frame_equal(load_operational_scores(db), original)

    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("DROP TRIGGER fail_worklist_insert")
    updated = refresh_operational_worklist(**paths)
    assert updated["operational_model_name"].eq("xgboost").all()
    candidate = score_operational_member(member, inputs, **paths)
    assert candidate["model_version"] == updated["model_version"].iat[0]
    assert candidate["operational_model_name"] == "xgboost"


def test_assessment_change_during_refresh_preserves_worklist(
    setup_scoring, monkeypatch
):
    paths, records = setup_scoring
    db = paths["db_path"]
    refresh_operational_worklist(**paths)
    original = load_operational_scores(db)
    row = records.iloc[0]
    member = int(row[MEMBER_ID])
    result = score_operational_member(member, row[FEATURES].to_dict(), **paths)
    create_case(member, "Contact", result, db)
    score_members = operational.score_members

    def score_with_concurrent_change(*args, **kwargs):
        worklist = score_members(*args, **kwargs)
        submit_reassessment(member, {"Self_Harm_Thoughts": 1}, db)
        return worklist

    monkeypatch.setattr(operational, "score_members", score_with_concurrent_change)
    with pytest.raises(ValueError, match="assessment inputs changed during scoring"):
        refresh_operational_worklist(**paths)
    pd.testing.assert_frame_equal(load_operational_scores(db), original)


@pytest.mark.parametrize("has_existing_worklist", [False, True])
def test_overlapping_refresh_preserves_newer_worklist(
    setup_scoring, monkeypatch, has_existing_worklist
):
    paths, _ = setup_scoring
    db = paths["db_path"]
    if has_existing_worklist:
        refresh_operational_worklist(**paths)
    save_scores = operational.save_operational_scores
    newer = None

    def save_after_newer_refresh(*args, **kwargs):
        nonlocal newer
        monkeypatch.setattr(operational, "save_operational_scores", save_scores)
        refresh_operational_worklist(**paths)
        newer = load_operational_scores(db)
        save_scores(*args, **kwargs)

    monkeypatch.setattr(
        operational, "save_operational_scores", save_after_newer_refresh
    )
    with pytest.raises(ValueError, match="operational worklist changed during scoring"):
        refresh_operational_worklist(**paths)
    pd.testing.assert_frame_equal(load_operational_scores(db), newer)
