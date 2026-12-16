"""OPENCARE-141 (Dan, 15/12): care plans read as a plan, not advice; every action says how often
or when (the care standard frequency when the records give none); timings for every draft step;
staff see "Open Care Buddy", not "AI"."""

import asyncio

import pytest

from careplan_ai.agents.care_plan.graph import _timed
from careplan_ai.agents.care_plan.plan_wording import (
    NO_FREQUENCY_WARNING,
    advice_words,
    directive,
    evidence_warnings,
    has_frequency,
    wording_warnings,
)
from careplan_ai.agents.care_plan.prompts import (
    build_agent_messages,
    build_outcome_messages,
    build_redraft_messages,
)
from careplan_ai.agents.care_plan.schemas import (
    ActionOut,
    Confidence,
    DraftPlanOut,
    EvidenceItem,
    RiskFlagOut,
    SourceType,
)
from careplan_ai.agents.care_plan.service import coverage_notice
from careplan_ai.agents.care_plan.standards import care_standards
from careplan_ai.agents.care_plan.validation import validate_draft


@pytest.mark.parametrize("text, words", [
    ("Staff should offer Agnes help with her dentures.", ["should"]),
    ("Agnes may need help, so staff could consider a sensor mat.", ["may", "could", "consider"]),
    ("Staff try to encourage William to drink. He might refuse; maybe offer squash.",
     ["try to", "might", "maybe"]),
    ("Staff can help Agnes, and would check on her.", ["can", "would"]),
])
def test_advice_words_are_found(text: str, words: list[str]) -> None:
    assert advice_words(text) == words


@pytest.mark.parametrize("text", [
    "Staff clean Agnes's denture every morning and every night.",
    "Staff will weigh William weekly on the same scales.",
    "Agnes can't use the call bell, so staff check on her every hour.",  # can't is not "can"
    "Staff scan the room for trip hazards every morning.",  # scan is not "can"
    "Staff review Agnes's falls risk on 12 May and every month after.",  # the month
    "Staff help Agnes, who cannot stand alone, to the toilet every 2 to 3 hours.",
])
def test_a_plan_has_no_advice_words(text: str) -> None:
    assert advice_words(text) == []


@pytest.mark.parametrize("before, after", [
    ("Staff should offer Agnes help with her dentures.",
     "Staff offer Agnes help with her dentures."),
    ("Staff could also check William's skin.", "Staff also check William's skin."),
    ("Carers should be present at every meal.", "Carers are present at every meal."),
    ("staff should prompt Agnes after meals.", "staff prompt Agnes after meals."),
])
def test_staff_should_becomes_a_direct_instruction(before: str, after: str) -> None:
    assert directive(before) == after


def test_only_the_safe_rewrite_is_made() -> None:
    # Anything other than "Staff <advice word> <verb>" is left for the agent or for staff.
    text = "Agnes may need help; consider a sensor mat."
    assert directive(text) == text


@pytest.mark.parametrize("text", [
    "Staff clean Agnes's denture every morning and every night.",
    "Staff weigh William weekly on the same scales.",
    "Staff help Agnes change position every 2 to 3 hours.",
    "Staff offer Agnes a drink at each meal.",
    "Staff walk with Agnes to the toilet at night.",
    "Staff tell the nurse if Agnes eats less than half of each meal.",
    "Staff give William his drink at 10:00.",
    "Staff keep the walking frame within reach at all times.",
])
def test_actions_with_a_frequency(text: str) -> None:
    assert has_frequency(text)
    assert wording_warnings(text, action=True) == []


@pytest.mark.parametrize("text", [
    "Staff help Agnes with her dentures.",
    "Staff support William with his diet.",
    "Staff place the sensor mat by Agnes's bed.",
])
def test_actions_without_a_frequency_are_flagged(text: str) -> None:
    assert not has_frequency(text)
    assert wording_warnings(text, action=True) == [NO_FREQUENCY_WARNING]
    # Outcomes are measured by the review date - no frequency asked of them.
    assert wording_warnings(text, action=False) == []


def test_wording_warnings_do_not_lower_confidence() -> None:
    warnings = wording_warnings("Staff may help Agnes.", action=True)
    assert len(warnings) == 2
    assert evidence_warnings(warnings + ["Contains a number"]) == ["Contains a number"]


EVIDENCE = [
    EvidenceItem(id="A1", source_type=SourceType.ASSESSMENT, label="Dentures", text="Yes"),
    EvidenceItem(id="A2", source_type=SourceType.ASSESSMENT, label="Oral cleanliness",
                 text="Some plaque in a few areas"),
    EvidenceItem(id="K1", source_type=SourceType.CARE_STANDARD, supporting=True,
                 label="Oral Health care standard - how often",
                 text="Clean Agnes's teeth or dentures every morning and every night."),
]


def _draft(*texts: str) -> DraftPlanOut:
    return DraftPlanOut(
        risks=[RiskFlagOut(evidence_id="A1", reason="Has dentures"),
               RiskFlagOut(evidence_id="A2", reason="Some plaque")],
        note_classes=[],
        not_used=[],
        actions=[ActionOut(text=t, evidence_ids=["A1", "A2", "K1"]) for t in texts],
    )


def test_a_plan_written_as_a_plan_passes() -> None:
    result = validate_draft(EVIDENCE, _draft(
        "Staff clean Agnes's dentures and the plaque from her teeth every morning and every night."
    ), resident_name="Agnes", pathway="Oral Health")
    assert result.wording_count == 0
    assert result.cards[0].warnings == []
    # The "how often" care standard is supporting: never required, so never backfilled.
    assert result.backfilled_count == 0


def test_staff_should_is_rewritten_and_a_missing_frequency_is_sent_back() -> None:
    draft = _draft("Staff should help Agnes with her dentures and plaque.")
    result = validate_draft(EVIDENCE, draft, resident_name="Agnes", pathway="Oral Health")
    card = result.cards[0]
    assert card.text == "Staff help Agnes with her dentures and plaque."
    # Sent back to the agent (its revision), and shown with a warning if it still fails.
    assert any("doesn't say how often or when" in p and "care standard" in p
               for p in result.problems)
    assert card.warnings == [NO_FREQUENCY_WARNING]
    assert card.confidence != Confidence.LOW  # still grounded - staff only reword it
    assert result.wording_count == 1


def test_advice_the_code_cannot_fix_is_sent_back_then_flagged() -> None:
    result = validate_draft(EVIDENCE, _draft(
        "Staff consider prompting Agnes to clean her dentures and the plaque every morning, "
        "and may help her."
    ), resident_name="Agnes", pathway="Oral Health")
    card = result.cards[0]
    assert card.text.startswith("Staff consider prompting")
    assert any("reads as advice (consider, may)" in p for p in result.problems)
    assert card.warnings == ["Edit before adding: reads as advice (consider, may) - say what "
                             "staff do."]
    # The best of the draft and its revisions is kept: fewer wording problems wins.
    assert result.problem_score > validate_draft(EVIDENCE, _draft(
        "Staff prompt Agnes to clean her dentures and the plaque every morning."
    ), resident_name="Agnes", pathway="Oral Health").problem_score


def test_banned_words_come_from_settings(base_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CAREPLAN_AI_CAREPLAN_BANNED_WORDS", '["should"]')
    monkeypatch.setenv("CAREPLAN_AI_CAREPLAN_REQUIRE_FREQUENCY", "false")
    assert advice_words("Agnes may need help and staff should check.") == ["should"]
    assert wording_warnings("Staff help Agnes.", action=True) == []


@pytest.mark.parametrize("pathway, count", [
    ("Oral Health Assessment", 4), ("Falls Risk Assessment", 4), ("Bladder and Bowel", 4),
    ("Choking Risk", None),
])
def test_how_often_standards_for_pathways_with_no_scored_standard(pathway: str,
                                                                  count: int | None) -> None:
    items = care_standards([], pathway=pathway, resident_name="Agnes", chart_types={},
                           chart_fields={})
    how_often = [k for k in items if k.label.endswith("how often")]
    if count is None:
        assert how_often == []
        return
    assert len(how_often) == count
    assert all(k.supporting and k.source_type == SourceType.CARE_STANDARD for k in how_often)
    assert all(has_frequency(k.text) and "Agnes" in k.text for k in how_often)


def test_prompts_ask_for_a_plan_and_list_the_banned_words() -> None:
    agent = build_agent_messages(resident_name="Agnes", pathway="Oral Health",
                                 evidence=EVIDENCE)[0].content
    redraft = build_redraft_messages(resident_name="Agnes", target="action", current_text="x",
                                     earlier_wordings=[], evidence=EVIDENCE,
                                     action_text=None)[0].content
    outcome = build_outcome_messages(resident_name="Agnes", actions=[])[0].content
    for prompt in (agent, redraft, outcome):
        assert "{banned}" not in prompt
        assert '"should", "would", "could", "might", "may", "maybe", "can", "consider", ' \
               '"try to"' in prompt
    assert 'starts with "Staff should"' not in agent
    assert "A PLAN, NOT ADVICE" in agent
    assert "HOW OFTEN" in agent and "care standard" in agent
    assert "checkable by the review date" in outcome


def test_coverage_notice_says_open_care_buddy_and_counts_only_records() -> None:
    notice = coverage_notice(EVIDENCE, [], [])
    assert notice == "Open Care Buddy read all 2 records."
    assert "AI" not in coverage_notice(EVIDENCE, [], ["A1"])


def test_each_draft_step_is_timed() -> None:
    def sync_step(state: dict) -> dict:  # type: ignore[type-arg]
        return {"pack": 1}

    async def async_step(state: dict) -> dict:  # type: ignore[type-arg]
        return {"run": 2}

    first = asyncio.run(_timed("pack", sync_step)({}))  # type: ignore[arg-type]
    assert first["pack"] == 1 and set(first["timings"]) == {"pack"}
    second = asyncio.run(_timed("agent", async_step)(first))  # type: ignore[arg-type]
    assert set(second["timings"]) == {"pack", "agent"}
    # A step run again (the agent after the verifier) adds up.
    third = asyncio.run(_timed("agent", async_step)(second))  # type: ignore[arg-type]
    assert third["timings"]["agent"] >= second["timings"]["agent"]
