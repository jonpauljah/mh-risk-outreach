"""End-to-end Milestone 3 checks on the approved 10,000-row dataset (#43).

These tests run the real pipeline with no mocks: ETL import, model training,
operational scoring with SHAP explanations, recommendations, manager-selected
cases, the case lifecycle, reassessment, and read-only reporting. The import,
training, and first scoring run once per module; each test works on its own
copy of the resulting SQLite database.
"""

import shutil
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from mh_risk_outreach import config
from mh_risk_outreach.bands import BAND_LABELS, assign_bands
from mh_risk_outreach.config import (
    DEFAULT_CSV_PATH,
    FEATURES,
    MEMBER_ID,
    OPERATIONAL_MODEL_ENV,
    OUTREACH_CAPACITY_ENV,
)
from mh_risk_outreach.datasets import split_dataset
from mh_risk_outreach.db.assessments import get_assessment, load_reassessment_comparison
from mh_risk_outreach.db.operational_scores import (
    audit_operational_population,
    load_operational_scores,
)
from mh_risk_outreach.db.outreach import (
    accept_case,
    complete_case,
    create_case,
    get_case,
    list_active_cases,
    record_case_outcome,
)
from mh_risk_outreach.db.reporting import (
    load_member_history,
    load_reporting_overview,
    search_completed_cases,
)
from mh_risk_outreach.db.repository import load_from_db
from mh_risk_outreach.etl.pipeline import run_etl
from mh_risk_outreach.models import artifacts
from mh_risk_outreach.models.artifacts import load_scoring_artifact
from mh_risk_outreach.models.train import run as train
from mh_risk_outreach.operational import (
    refresh_operational_worklist,
    score_operational_member,
    submit_operational_reassessment,
)
from mh_risk_outreach.outreach_policy import OutreachCandidate, OutreachPolicy
from mh_risk_outreach.recommendations import OUTREACH_ACTIONS, SAFETY_REVIEW_ACTION

pytestmark = pytest.mark.integration
PAGE = (
    Path(__file__).resolve().parents[2]
    / "src"
    / "mh_risk_outreach"
    / "ui"
    / "pages"
    / "3_Outreach_management.py"
)

MODEL = "logistic_regression"
RULE_VERSION = "outreach-rules-v1"
HIGH_BANDS = ("High", "Very High")
DATASET_ROWS = 10_000
HELD_OUT = 2_000
TRAINING = 8_000


@pytest.fixture(scope="module")
def built(tmp_path_factory) -> dict[str, str]:
    """Import, train, and publish operational scores once for the module."""
    root = tmp_path_factory.mktemp("milestone3")
    paths = {
        "db_path": str(root / "patients.db"),
        "artifacts_dir": str(root / "artifacts"),
    }
    with pytest.MonkeyPatch.context() as patch:
        patch.delenv(OPERATIONAL_MODEL_ENV, raising=False)
        assert run_etl(db_path=paths["db_path"]) is not None
        train(MODEL, **paths)
        refresh_operational_worklist(**paths)
    return paths


@pytest.fixture
def system(built, tmp_path, monkeypatch) -> dict[str, str]:
    """Give each test its own copy of the scored database."""
    monkeypatch.delenv(OPERATIONAL_MODEL_ENV, raising=False)
    db_path = str(tmp_path / "patients.db")
    shutil.copyfile(built["db_path"], db_path)
    return {"db_path": db_path, "artifacts_dir": built["artifacts_dir"]}


def _dump(db_path: str) -> list[str]:
    with closing(sqlite3.connect(db_path)) as conn:
        return list(conn.iterdump())


def _case(case_id: int, db_path: str) -> dict:
    case = get_case(case_id, db_path)
    assert case is not None
    return case


def _member_ids(candidates: tuple[OutreachCandidate, ...]) -> list[int]:
    return [candidate.member_id for candidate in candidates]


def _complete(case_id: int, outcome: str, db_path: str, decision=None) -> None:
    case = _case(case_id, db_path)
    accept_case(
        case_id,
        db_path,
        expected_action=case["recommended_action"],
        decision=decision,
    )
    record_case_outcome(case_id, outcome, db_path)
    complete_case(case_id, db_path, expected_outcome=outcome)


def test_import_populations_and_operational_worklist(system):
    db = system["db_path"]
    records = load_from_db(db)
    split = split_dataset(records)
    assert len(records) == DATASET_ROWS
    assert records[MEMBER_ID].tolist() == list(range(1, DATASET_ROWS + 1))
    assert (len(split.train), len(split.evaluation)) == (TRAINING, HELD_OUT)

    audit = audit_operational_population(db)
    assert (audit.training_count, audit.held_out_count) == (TRAINING, HELD_OUT)
    assert audit.published_count == HELD_OUT
    assert not audit.requires_refresh

    artifact = load_scoring_artifact(MODEL, system["artifacts_dir"])
    scores = load_operational_scores(db)
    assert set(scores[MEMBER_ID]) == set(split.evaluation[MEMBER_ID])
    assert set(scores["operational_model_name"]) == {MODEL}
    assert set(scores["model_version"]) == {artifact.model_version}
    assert scores["cohort_id"].nunique() == 1
    assert scores["reasoning"].str.len().gt(0).all()

    # Bands come from the cut points frozen in the artifact, not from this cohort.
    assert set(scores["band_level_priority"]) <= set(BAND_LABELS)
    expected = assign_bands(scores["risk_score"].to_numpy(), artifact.cut_points)
    assert scores["band_level_priority"].tolist() == list(expected)

    # Safety review first, then descending score, then ascending Member ID.
    ranked = scores.sort_values("rank_priority")
    assert ranked["rank_priority"].tolist() == list(range(1, HELD_OUT + 1))
    flagged = ranked["safety_review_required"].astype(bool).to_numpy()
    assert not np.any(np.diff(flagged.astype(int)) > 0)
    for group in (ranked[flagged], ranked[~flagged]):
        keys = list(zip(-group["risk_score"].round(10), group[MEMBER_ID], strict=True))
        assert keys == sorted(keys)


def test_rescoring_keeps_bands_versions_and_member_scores_stable(system):
    db = system["db_path"]
    first = load_operational_scores(db).set_index(MEMBER_ID).sort_index()
    refresh_operational_worklist(**system)
    second = load_operational_scores(db).set_index(MEMBER_ID).sort_index()

    for column in ("risk_score", "band_level_priority", "rank_priority", "reasoning"):
        pd.testing.assert_series_equal(first[column], second[column])
    assert set(second["model_version"]) == set(first["model_version"])

    # A single member scored on its own matches its row in the 2,000-member batch.
    member = int(second.index[second["safety_review_required"] == 0][0])
    records = load_from_db(db)
    (row,) = records.loc[records[MEMBER_ID].eq(member), FEATURES].to_dict("records")
    single = score_operational_member(member, row, **system)
    assert single["risk_score"] == pytest.approx(second.loc[member, "risk_score"])
    assert single["band_level_priority"] == second.loc[member, "band_level_priority"]
    assert single["rank_priority"] == second.loc[member, "rank_priority"]


def test_full_case_lifecycle_reassessment_and_reporting(system):
    db = system["db_path"]
    artifact = load_scoring_artifact(MODEL, system["artifacts_dir"])
    policy = OutreachPolicy(3, **system)
    scores = load_operational_scores(db).set_index(MEMBER_ID)

    # 1. Recommendation: the worklist shows the published score and an explained action.
    lists = policy.worklists()
    assert (lists.active_cases, lists.standard_slots) == (0, 3)
    assert not lists.requires_score_refresh
    top, second, third = lists.standard_outreach
    for candidate in lists.standard_outreach:
        row = scores.loc[candidate.member_id]
        assert candidate.selectable and not candidate.safety_flags
        assert candidate.band in HIGH_BANDS
        assert candidate.risk_score == pytest.approx(row["risk_score"])
        assert candidate.rank == row["rank_priority"]
        assert candidate.explanation == row["reasoning"]
        assert candidate.recommendation_action in OUTREACH_ACTIONS
        assert candidate.recommendation_action != SAFETY_REVIEW_ACTION
        assert candidate.recommendation_reason
        assert candidate.recommendation_rule_version == RULE_VERSION
    assert [top.rank, second.rank, third.rank] == sorted(
        [top.rank, second.rank, third.rank]
    )

    # 2. Manual case creation: nothing exists until the manager selects members.
    assert list_active_cases(db) == []
    with pytest.raises(ValueError, match="only once"):
        policy.create_cases([top, top])
    wider = OutreachPolicy(10, **system).worklists().standard_outreach
    with pytest.raises(ValueError, match="at capacity"):
        policy.create_cases(wider[:4])
    assert list_active_cases(db) == []

    case_a, case_b = policy.create_cases([top, second])
    created = _case(case_a, db)
    assert created["status"] == "Pending"
    assert created["recommended_action"] == top.recommendation_action
    assert created["recommendation_reason"] == top.recommendation_reason
    baseline = get_assessment(created["assessment_id"], db)
    assert baseline is not None
    assert baseline["source"] == "baseline"
    assert baseline["risk_score"] == pytest.approx(top.risk_score)
    assert baseline["band_level_priority"] == top.band
    assert baseline["explanation"] == top.explanation
    assert baseline["operational_model_name"] == MODEL
    assert baseline["model_version"] == artifact.model_version
    assert baseline["rank_context"]["cohort_size"] == HELD_OUT

    # 3. Duplicate active cases are rejected by the policy and by SQLite.
    assert policy.worklists().standard_slots == 1
    with pytest.raises(ValueError, match="no longer eligible"):
        policy.create_case(top)
    with pytest.raises((ValueError, sqlite3.IntegrityError)):
        create_case(top.member_id, top.recommendation_action, db_path=db)
    assert len(list_active_cases(db)) == 2
    policy.create_case(third)

    # 4. Standard capacity is full, but safety concerns at any band stay visible.
    lists = policy.worklists()
    assert (lists.active_cases, lists.standard_slots) == (3, 0)
    assert lists.standard_outreach == ()
    safety = [c for c in lists.safety_review if c.selectable]
    assert safety
    assert all(c.recommendation_action == SAFETY_REVIEW_ACTION for c in safety)
    assert {c.band for c in safety} - set(HIGH_BANDS), (
        "safety review should include members outside the High bands"
    )
    low_band_safety = next(c for c in safety if c.band not in HIGH_BANDS)
    safety_case = policy.create_case(low_band_safety)
    assert policy.worklists().active_cases == 4  # one above K = 3

    # 5. Invalid transitions leave the case unchanged.
    before = _case(case_a, db)
    with pytest.raises(ValueError, match="must be Accepted"):
        record_case_outcome(case_a, "Not reached", db)
    with pytest.raises(ValueError, match="must be Accepted"):
        complete_case(case_a, db, expected_outcome=None)
    alternative = next(
        action
        for action in OUTREACH_ACTIONS
        if action not in (top.recommendation_action, SAFETY_REVIEW_ACTION)
    )
    with pytest.raises(ValueError, match="justification"):
        accept_case(
            case_a,
            db,
            expected_action=top.recommendation_action,
            decision=(alternative, "  "),
        )
    assert _case(case_a, db) == before

    # 6. Acceptance with an override keeps the original recommendation.
    accept_case(
        case_a,
        db,
        expected_action=top.recommendation_action,
        decision=(alternative, "Member asked for a different service"),
    )
    accepted = _case(case_a, db)
    assert accepted["status"] == "Accepted"
    assert accepted["accepted_action"] == alternative
    assert accepted["recommended_action"] == top.recommendation_action
    assert accepted["override_justification"] == "Member asked for a different service"
    with pytest.raises(ValueError, match="must be Pending"):
        accept_case(case_a, db, expected_action=alternative)
    with pytest.raises(ValueError, match="record an outcome"):
        complete_case(case_a, db, expected_outcome=None)

    # 7. Outcome and completion.
    record_case_outcome(case_a, "Reached — engaged", db)
    with pytest.raises(ValueError, match="outcome changed"):
        complete_case(case_a, db, expected_outcome="Not reached")
    complete_case(case_a, db, expected_outcome="Reached — engaged")
    completed = _case(case_a, db)
    assert completed["status"] == "Completed" and completed["completed_at"]
    with pytest.raises(ValueError, match="Completed cases cannot be edited"):
        record_case_outcome(case_a, "Not reached", db)
    _complete(safety_case, "Referral completed", db)
    lists = policy.worklists()
    assert (lists.active_cases, lists.standard_slots) == (2, 1)

    # 8. A completed member returns only after a newer qualifying assessment.
    assert top.member_id not in _member_ids(
        OutreachPolicy(50, **system).worklists().standard_outreach
    )
    repeat_assessment = submit_operational_reassessment(
        top.member_id,
        {},
        expected_assessment_id=baseline["assessment_id"],
        expected_scoring_status="Scored",
        **system,
    )
    repeat = policy.worklists().standard_outreach
    assert _member_ids(repeat) == [top.member_id]
    assert repeat[0].assessment_id == repeat_assessment
    repeat_case = policy.create_case(repeat[0])
    assert _case(repeat_case, db)["assessment_id"] == repeat_assessment

    # 9. Deliberate reassessment of a member with an active case.
    second_baseline = get_assessment(_case(case_b, db)["assessment_id"], db)
    assert second_baseline is not None
    sleep = second_baseline["inputs"]["Sleep_Trouble"]
    edits = {"Sleep_Trouble": 2 if sleep >= 6 else 9}
    reassessed = submit_operational_reassessment(
        second.member_id,
        edits,
        expected_assessment_id=second_baseline["assessment_id"],
        expected_scoring_status="Scored",
        **system,
    )
    current, previous = load_reassessment_comparison(second.member_id, db)
    assert previous == second_baseline
    assert current["assessment_id"] == reassessed
    assert current["source"] == "reassessment"
    assert current["scoring_status"] == "Scored"
    assert current["inputs"] == {**second_baseline["inputs"], **edits}
    assert current["model_version"] == artifact.model_version
    assert current["recommendation_rule_version"] == RULE_VERSION
    assert current["rank_context"]["cohort_size"] == HELD_OUT
    preview = score_operational_member(second.member_id, current["inputs"], **system)
    assert current["risk_score"] == pytest.approx(preview["risk_score"])
    assert current["recommendation_action"] == preview["recommendation_action"]
    _complete(case_b, "Not reached", db)

    # 10. History is preserved through rescoring.
    refresh_operational_worklist(**system)
    assert get_assessment(baseline["assessment_id"], db) == baseline
    assert get_assessment(second_baseline["assessment_id"], db) == second_baseline
    assert _case(case_a, db) == completed

    # 11. Reporting reconciles with the lifecycle and never writes.
    snapshot = _dump(db)
    overview = load_reporting_overview(db)
    assert overview.completed_cases == 3
    assert overview.outcome_counts == {
        "Not reached": 1,
        "Reached — declined": 0,
        "Reached — engaged": 1,
        "Referral completed": 1,
    }
    assert overview.manual_reassessments == 2
    assert overview.reassessments_pending_scoring == 0
    assert overview.completed_without_reassessment == 1  # the safety case

    (found,) = search_completed_cases(db, member_id=top.member_id)
    assert found["case_id"] == case_a
    assert found["next_assessment_id"] == repeat_assessment
    (found,) = search_completed_cases(db, member_id=second.member_id)
    assert found["next_assessment_id"] == reassessed
    assert found["next_risk_score"] == pytest.approx(current["risk_score"])

    history = load_member_history(second.member_id, db)
    assert [a["assessment_id"] for a in history.assessments] == [
        second_baseline["assessment_id"],
        reassessed,
    ]
    assert [c["case_id"] for c in history.cases] == [case_b]
    assert _dump(db) == snapshot


def test_identical_changed_and_reordered_imports_do_not_touch_history(
    system, tmp_path, capsys
):
    db = system["db_path"]
    policy = OutreachPolicy(3, **system)
    case_id = policy.create_case(policy.worklists().standard_outreach[0])
    _complete(case_id, "Reached — declined", db)
    snapshot = _dump(db)

    source = pd.read_csv(DEFAULT_CSV_PATH)
    changed = source.copy()
    changed.loc[0, "Age"] = changed.loc[0, "Age"] + 1
    reordered = source.sample(frac=1, random_state=0)
    variants = {"identical": DEFAULT_CSV_PATH}
    for name, frame in (("changed", changed), ("reordered", reordered)):
        variants[name] = tmp_path / f"{name}.csv"
        frame.to_csv(variants[name], index=False)

    for name, csv_path in variants.items():
        assert run_etl(csv_path, db) is None, name
        assert "Skipped import" in capsys.readouterr().out
        assert _dump(db) == snapshot, name


def test_recommendations_are_outreach_actions_not_diagnoses(system):
    lists = OutreachPolicy(50, **system).worklists()
    candidates = [
        c
        for c in (*lists.standard_outreach, *lists.safety_review)
        if c.recommendation_action is not None
    ]
    assert candidates
    for candidate in candidates:
        assert candidate.recommendation_action in OUTREACH_ACTIONS
        text = f"{candidate.recommendation_action} {candidate.recommendation_reason}"
        assert "diagnos" not in text.lower()


def _button(container, label):
    return next(button for button in container.button if button.label == label)


def _widget(widgets, label):
    return next(widget for widget in widgets if widget.label == label)


def _open_case(at: AppTest, case_id: int):
    at.tabs[2].selectbox[0].select(case_id).run()
    _button(at.tabs[2], "Update Case").click().run()
    assert not at.exception
    return at.tabs[2]


def test_streamlit_walkthrough_on_full_dataset(system, monkeypatch):
    """Follow the documented demo steps through the Outreach Management page."""
    db = system["db_path"]
    monkeypatch.setattr(config, "DEFAULT_DB_PATH", db)
    monkeypatch.setattr(artifacts, "DEFAULT_ARTIFACTS_DIR", system["artifacts_dir"])
    monkeypatch.setenv(OUTREACH_CAPACITY_ENV, "5")
    at = AppTest.from_file(str(PAGE), default_timeout=120).run()
    assert not at.exception
    metrics = {metric.label: metric.value for metric in at.metric}
    assert metrics["Shared capacity (K)"] == "5"
    assert metrics["Remaining standard slots"] == "5"

    safety, standard, _, _ = at.tabs
    flagged = safety.dataframe[0].value
    assert len(flagged) > 0
    assert set(flagged["Risk band"]) - set(HIGH_BANDS)
    offered = standard.dataframe[0].value
    assert len(offered) == 5
    assert set(offered["Risk band"]) <= set(HIGH_BANDS)
    assert offered["Recommended action"].notna().all()

    # Create one standard case from the worklist.
    member = int(offered["Member ID"].iloc[0])
    standard.multiselect[0].set_value([member])
    _button(standard, "Create Outreach Cases").click().run()
    assert at.success[0].value == "Created one Pending case."
    (case,) = list_active_cases(db)
    case_id = case["case_id"]

    # Accept, record an outcome, and complete it from Active Cases.
    active = _open_case(at, case_id)
    assert "Accept Case" in active.caption[0].value
    _button(active, "Accept Case").click().run()
    assert at.tabs[2].success[0].value == f"Accepted case {case_id}."
    active = _open_case(at, case_id)
    assert "Save Outcome" in active.caption[0].value
    _widget(active.selectbox, "Outreach outcome").select("Reached — engaged")
    _button(active, "Save Outcome").click().run()
    assert at.tabs[2].success[0].value == f"Saved outcome for case {case_id}."
    active = _open_case(at, case_id)
    _button(active, "Complete Case").click().run()
    assert at.tabs[2].success[0].value == f"Completed case {case_id}."
    assert _case(case_id, db)["status"] == "Completed"

    # Reassess the member and see the previous and new risk side by side.
    _button(at, "Reassess Member").click().run()
    _widget(at.text_input, "Member ID").set_value(str(member))
    _button(at, "Find Member").click().run()
    assert not at.exception
    sleep = _widget(at.number_input, "Sleep Trouble")
    old_sleep = sleep.value
    new_sleep = 2 if old_sleep >= 6 else 9
    sleep.set_value(new_sleep)
    _button(at, "Save Operational Reassessment").click().run()
    assert not at.exception
    assert at.success[0].value.startswith("Saved operational reassessment")
    change = {metric.label: metric for metric in at.metric}
    assert "from" in change["New risk score (0–100)"].delta
    assert change["New risk band"].delta.startswith("was ")
    assert change["New contact rank"].value.endswith(f"of {HELD_OUT}")
    texts = [item.value for item in at.text]
    assert (
        f"Changed survey responses · Sleep Trouble {old_sleep} → {new_sleep}" in texts
    )

    # History shows both assessments and the score change between them.
    _button(at, "Back to Outreach Management").click().run()
    at.tabs[3].radio[0].set_value("Member History & Comparison").run()
    _widget(at.tabs[3].text_input, "Member ID").set_value(str(member))
    _button(at.tabs[3], "Look Up Member").click().run()
    assert not at.exception
    assessments = at.tabs[3].dataframe[1].value
    assert assessments["Source"].tolist() == ["Baseline", "Reassessment"]
    assert assessments["Change from previous"].iloc[0] == "—"
    assert assessments["Change from previous"].iloc[1].startswith(("+", "-"))
    assert "New risk score (0–100)" in [metric.label for metric in at.tabs[3].metric]


@pytest.fixture(scope="module")
def all_models(built, tmp_path_factory) -> dict[str, str]:
    """Train the two comparison models alongside the operational model."""
    root = tmp_path_factory.mktemp("comparison")
    paths = {
        "db_path": str(root / "patients.db"),
        "artifacts_dir": str(root / "artifacts"),
    }
    shutil.copyfile(built["db_path"], paths["db_path"])
    shutil.copytree(built["artifacts_dir"], paths["artifacts_dir"])
    for model in ("random_forest", "xgboost"):
        train(model, **paths)
    return paths


def test_all_three_models_are_evaluated_on_the_same_holdout(all_models):
    db = all_models["db_path"]
    held_out = set(split_dataset(load_from_db(db)).evaluation[MEMBER_ID])
    with closing(sqlite3.connect(db)) as conn:
        for model in ("logistic_regression", "random_forest", "xgboost"):
            artifact = load_scoring_artifact(model, all_models["artifacts_dir"])
            assert artifact.model_name == model
            assert len(artifact.cut_points) == len(BAND_LABELS) - 1
            results = pd.read_sql(f"SELECT * FROM {model}", conn)
            assert len(results) >= 1
            assert results.iloc[-1]["n_eval"] == len(held_out)
            assert 0 <= results.iloc[-1]["roc_auc"] <= 1
    assert Path(all_models["artifacts_dir"], "logistic_regression").is_dir()
