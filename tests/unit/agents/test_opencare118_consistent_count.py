"""OPENCARE-118 (retest 30/11): the flagged-answer count is the same on every run for the same
assessment (Agnes - Bladder showed 18 in one run and 10 in another)."""

from careplan_ai.agents.care_plan.schemas import (
    ActionOut,
    DraftPlanOut,
    EvidenceItem,
    RiskFlagOut,
    SourceType,
)
from careplan_ai.agents.care_plan.validation import validate_draft


def _answer(i: int, question: str, answer: str, flagged: bool,
            rule: str | None = None) -> EvidenceItem:
    return EvidenceItem(id=f"A{i}", source_type=SourceType.ASSESSMENT, label=question,
                        date="18/11/2026", text=answer, risk_flagged=flagged, risk_rule=rule)


EVIDENCE = [
    _answer(1, "Urgency", "Yes", True),
    _answer(2, "Night-time toileting", "Yes", True),
    _answer(3, "Fluid intake", "About 1 litre a day", False),
    _answer(4, "Continence aids", "Pads at night", False),
    _answer(5, "Aware of desire to void", "Yes", False, rule="no_risk"),
]


def _draft(risk_ids: list[str]) -> DraftPlanOut:
    return DraftPlanOut(
        risks=[RiskFlagOut(evidence_id=i, reason="listed") for i in risk_ids],
        note_classes=[], not_used=[],
        actions=[ActionOut(
            text="Staff should take Agnes to the toilet before bed and when she wakes.",
            evidence_ids=["A1", "A2", "A4"])],
    )


def test_the_same_assessment_gives_the_same_flagged_risks_whatever_the_model_lists() -> None:
    runs = [[], ["A1"], ["A1", "A2", "A3", "A4", "A5"], ["A3", "A4"]]
    counts = set()
    for risk_ids in runs:
        result = validate_draft(EVIDENCE, _draft(risk_ids), resident_name="Agnes",
                                pathway="Continence Assessment")
        assert sorted(r.evidence_id for r in result.risks) == ["A1", "A2"]
        counts.add(len(result.risks))
    assert counts == {2}


def test_an_answer_the_model_listed_but_the_rules_did_not_flag_is_not_a_problem() -> None:
    result = validate_draft(EVIDENCE, _draft(["A3"]), resident_name="Agnes",
                            pathway="Continence Assessment")
    assert not any("[A3]" in p for p in result.problems)


def test_with_nothing_flagged_by_the_rules_the_models_risks_are_used_as_before() -> None:
    evidence = [_answer(1, "Fluid intake", "About 1 litre a day", False),
                _answer(2, "Continence aids", "Pads at night", False)]
    result = validate_draft(evidence, _draft(["A2"]), resident_name="Agnes",
                            pathway="Continence Assessment")
    assert [r.evidence_id for r in result.risks] == ["A2"]
