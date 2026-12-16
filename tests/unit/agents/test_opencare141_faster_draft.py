"""OPENCARE-141 (retest 16/12): drafts ran past 2 minutes because a plan was sent back to the agent
for "leaves out details of [id]" alone (Falls: 24 -> 17 -> 10, each revision 15-50 s). Those
details still show on the card for staff; on their own they no longer send the plan back."""

import pytest

from careplan_ai.agents.care_plan import agent
from careplan_ai.agents.care_plan.agent import AgentRun, _submit, needs_revision
from careplan_ai.agents.care_plan.schemas import DraftPlanOut
from careplan_ai.agents.care_plan.validation import ValidationResult

MISSING = 'Action "Staff walk with Agnes" leaves out details of [N3]: walker'
SERIOUS = "[A1] must be covered by an action but no action cites it: Falls in last 6 months: Yes"


def result(problems: list[str], minor: list[str]) -> ValidationResult:
    return ValidationResult(
        risks=[], not_used=[], cards=[], invalid_reference_count=0, dropped_action_count=0,
        backfilled_count=0, unsupported_count=0, missing_detail_count=len(minor),
        problems=problems, minor_problems=minor,
    )


@pytest.fixture(autouse=True)
def no_model_settings(monkeypatch):
    # _submit records which model wrote the plan kept; that needs the Azure settings.
    monkeypatch.setattr(agent, "model_for_role", lambda role: (role, "test-model"))


@pytest.fixture
def revise_for_missing(monkeypatch):
    def set_to(value: bool) -> None:
        monkeypatch.setattr(
            agent, "_setting",
            lambda name: value if name == "careplan_revise_for_missing_details" else None,
        )
    return set_to


def test_only_missing_details_is_not_sent_back():
    assert not needs_revision(result([MISSING], [MISSING]))


def test_a_real_problem_is_still_sent_back():
    assert needs_revision(result([MISSING, SERIOUS], [MISSING]))
    assert needs_revision(result([SERIOUS], []))


def test_no_problems_is_accepted():
    assert not needs_revision(result([], []))


def test_setting_on_brings_back_the_old_behaviour(revise_for_missing):
    revise_for_missing(True)
    assert needs_revision(result([MISSING], [MISSING]))
    revise_for_missing(False)
    assert not needs_revision(result([MISSING], [MISSING]))


def _draft_args() -> dict:
    # The smallest plan the schema accepts: every required list empty.
    return {name: [] for name, f in DraftPlanOut.model_fields.items() if f.is_required()}


def test_submit_accepts_a_plan_whose_only_problems_are_missing_details():
    run = AgentRun(messages=[], seen={})
    content, accepted = _submit(
        run, _draft_args(), "primary", lambda ev, d: result([MISSING], [MISSING]), [],
        last=False, max_revisions=2,
    )
    assert accepted and content == "Accepted."
    assert run.revisions == 0
    # The plan kept still carries the detail for the card.
    assert run.best is not None and run.best.minor_problems == [MISSING]


def test_submit_sends_back_a_real_problem_with_every_problem_listed():
    run = AgentRun(messages=[], seen={})
    content, accepted = _submit(
        run, _draft_args(), "primary", lambda ev, d: result([SERIOUS, MISSING], [MISSING]), [],
        last=False, max_revisions=2,
    )
    assert not accepted and run.revisions == 1
    assert SERIOUS in content and MISSING in content
