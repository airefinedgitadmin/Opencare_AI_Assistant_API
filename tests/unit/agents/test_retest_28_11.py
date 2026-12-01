"""Retest 28/11/2026 (OPENCARE-114, OPENCARE-115): Nell's invented thickened fluids, the oxygen-only
ear check in Waterlow, the Choking steps only some residents need, and reasons tacked on to actions
as a second sentence."""

import pytest

from careplan_ai.agents.care_plan.evidence import build_evidence
from careplan_ai.agents.care_plan.schemas import (
    ActionOut,
    DraftPlanOut,
    EvidenceItem,
    SourceType,
)
from careplan_ai.agents.care_plan.standards import (
    choking_levels,
    choking_not_recorded,
    unsupported_thickening,
)
from careplan_ai.agents.care_plan.validation import strip_descriptions, validate_draft
from careplan_ai.api.schemas.agent import StartSessionRequest


def _request(pathway: str, name: str, answers: list[tuple[str, str]],
             notes: list[str] = ()) -> StartSessionRequest:  # type: ignore[assignment]
    return StartSessionRequest.model_validate({
        "assessmentTemplateUserId": 1, "pathway": pathway, "residentName": name,
        "assessment": {"completedDate": "18/11/2026", "answers": [
            {"questionId": f"q{i}", "question": q, "answer": a}
            for i, (q, a) in enumerate(answers)]},
        "notes": [{"noteId": 900 + i, "noteType": "nursing", "createdDate": "18/11/2026",
                   "pathwayLinked": True, "note": n} for i, n in enumerate(notes)],
    })


def _steps(evidence: list[EvidenceItem]) -> list[EvidenceItem]:
    return [e for e in evidence if e.source_type == SourceType.CARE_STANDARD]


NELL_CHOKING = [
    ("Requires thickened fluids", "No"),
    ("Confusion/disorientation", "Yes"),
    ("Eats rapidly", "Yes"),
]


# --- OPENCARE-115: Nell - no thickened fluids invented ---

def test_nell_requires_thickened_fluids_no_is_normal_fluids() -> None:
    evidence = build_evidence(_request("Choking Risk Assessment", "Nell", NELL_CHOKING))

    levels = choking_levels(evidence)
    assert levels.thick is None and not levels.modified
    steps = _steps(evidence)
    assert {s.label for s in steps} == {"Choking care standard - Low risk"}
    texts = " ".join(s.text for s in steps).casefold()
    assert "thick" not in texts
    assert "small mouthfuls" in texts and "upright" in texts
    assert "coughs" in texts  # stop if coughing, tell the nurse
    assert "prompt nell" in texts  # confusion is recorded
    # An explicit "No" is a recorded fluid level: no "Diet level not recorded" notice.
    assert choking_not_recorded(evidence, pathway="Choking Risk Assessment",
                                resident_name="Nell") is None


@pytest.mark.parametrize("answer", ["No", "no", "None", "Not required", "N/A"])
def test_any_negative_answer_to_thickened_fluids_is_not_thickened(answer: str) -> None:
    evidence = build_evidence(_request("Choking Risk Assessment", "Nell",
                                       [("Requires thickened fluids?", answer)]))
    assert choking_levels(evidence).thick is None


def test_yes_to_thickened_fluids_is_still_thickened() -> None:
    evidence = build_evidence(_request("Choking Risk Assessment", "Rab",
                                       [("Requires thickened fluids", "Yes")]))
    assert choking_levels(evidence).thick == "thickened"
    assert choking_levels(evidence).modified


def test_rab_slt_note_levels_are_unchanged() -> None:
    evidence = build_evidence(_request(
        "Choking Risk Assessment", "Rab", [("Requires thickened fluids", "Yes")],
        notes=["SLT visit: IDDSI Level 5 minced and moist diet, Level 2 mildly thick fluids. "
               "Sit upright at 90 degrees, one-to-one at meals."]))
    levels = choking_levels(evidence)
    assert levels.diet_level == 5
    assert levels.thick == "mildly thick"
    texts = " ".join(s.text for s in _steps(evidence))
    assert "Level 2 mildly thick" in texts


def test_a_note_that_stops_thickened_fluids_means_normal_fluids() -> None:
    evidence = build_evidence(_request(
        "Choking Risk Assessment", "Nell", [("Eats rapidly", "Yes")],
        notes=["SLT review: Nell no longer needs thickened fluids, normal drinks are safe."]))
    assert choking_levels(evidence).thick is None


def test_a_thickened_drinks_action_for_nell_is_dropped() -> None:
    evidence = build_evidence(_request("Choking Risk Assessment", "Nell", NELL_CHOKING))
    k = _steps(evidence)[0].id
    draft = DraftPlanOut(risks=[], note_classes=[], not_used=[], actions=[
        ActionOut(text="Staff should give Nell drinks only as thickened fluids.",
                  evidence_ids=["A1", k]),
        ActionOut(text="Staff should remind Nell to eat slowly and take small mouthfuls.",
                  evidence_ids=["A3", k]),
    ])
    result = validate_draft(evidence, draft, resident_name="Nell",
                            pathway="Choking Risk Assessment", with_outcomes=False)
    assert all("thick" not in c.text.casefold() for c in result.cards)
    assert any("needs thickened fluids" in p for p in result.problems)


def test_unsupported_thickening_outside_choking_needs_a_record_against_it() -> None:
    # An Oral Health plan may not be shown the SLT note: thickened drinks are kept...
    nothing = build_evidence(_request("Oral Health", "Rab", [("Dry mouth", "Yes")]))
    text = "Staff should support Rab with Level 2 mildly thick drinks during mouth care."
    assert unsupported_thickening(text, nothing, "Oral Health") is None
    # ...unless a record says he does not have them.
    against = build_evidence(_request("Oral Health", "Nell",
                                      [("Requires thickened fluids", "No")]))
    assert unsupported_thickening(text, against, "Oral Health") == "Level 2 mildly thick drinks"


def test_saying_no_thickened_fluids_is_not_unsupported() -> None:
    evidence = build_evidence(_request("Choking Risk Assessment", "Nell", NELL_CHOKING))
    assert unsupported_thickening("Staff should give Nell normal drinks, not thickened fluids.",
                                  evidence, "Choking Risk Assessment") is None


# --- OPENCARE-115: steps only some residents need ---

def test_kate_parkinsons_adds_meal_timing() -> None:
    evidence = build_evidence(_request(
        "Choking Risk Assessment", "Kate", [("Neurological condition", "Yes")],
        notes=["SLT: IDDSI Level 6 soft and bite-sized, normal fluids. Kate has Parkinson's "
               "disease; swallowing is slower when her medicines wear off."]))
    texts = " ".join(s.text for s in _steps(evidence))
    assert "Parkinson's medicines are working" in texts
    assert "Level 6" in texts


def test_no_parkinsons_no_meal_timing_step() -> None:
    evidence = build_evidence(_request("Choking Risk Assessment", "Nell", NELL_CHOKING))
    assert "Parkinson" not in " ".join(s.text for s in _steps(evidence))


def test_no_confusion_no_prompting_step() -> None:
    evidence = build_evidence(_request("Choking Risk Assessment", "Nell",
                                       [("Eats rapidly", "Yes"),
                                        ("Confusion/disorientation", "No")]))
    assert "prompt" not in " ".join(s.text for s in _steps(evidence)).casefold()


# --- OPENCARE-115: Waterlow ears only with oxygen ---

def test_waterlow_without_oxygen_has_no_ear_check() -> None:
    evidence = build_evidence(_request("Waterlow", "Rab", [("Total Score", "18")]))
    texts = " ".join(s.text for s in _steps(evidence))
    assert "ears" not in texts and "oxygen" not in texts
    assert "sacrum, heels, hips and elbows." in texts


def test_waterlow_with_oxygen_keeps_the_ear_check() -> None:
    evidence = build_evidence(_request("Waterlow", "Willie",
                                       [("Total Score", "16"), ("On oxygen", "Yes")]))
    assert "hips and elbows, and the ears." in " ".join(s.text for s in _steps(evidence))


def test_oxygen_saturation_is_not_oxygen_therapy() -> None:
    evidence = build_evidence(_request("Waterlow", "Kate", [("Total Score", "12")],
                                       notes=["Oxygen saturation 96% on room air."]))
    assert "ears" not in " ".join(s.text for s in _steps(evidence))


# --- all of it from the care standards file, not code ---

def test_waterlow_conditions_and_answer_words_come_from_the_config(
    tmp_path, monkeypatch  # type: ignore[no-untyped-def]
) -> None:
    import json

    from careplan_ai.agents.care_plan import standards

    conf = standards.config()
    edited = json.loads(json.dumps(conf))
    edited["waterlow"]["conditions"]["oxygen_ears"]["when"] = r"(?i)cpap"
    edited["answers"]["negative"] = r"^\s*(?:nope)"
    path = tmp_path / "standards.json"
    path.write_text(json.dumps(edited), encoding="utf-8")
    monkeypatch.setenv("CAREPLAN_AI_CARE_STANDARDS_FILE", str(path))

    cpap = build_evidence(_request("Waterlow", "Willie", [("Total Score", "16"), ("CPAP", "Yes")]))
    assert ", and the ears." in " ".join(s.text for s in _steps(cpap))
    nope = build_evidence(_request("Choking Risk Assessment", "Nell",
                                   [("Requires thickened fluids", "Nope")]))
    assert choking_levels(nope).thick is None


# --- OPENCARE-114: reasons tacked on as another sentence ---

@pytest.mark.parametrize(("text", "expected"), [
    ("Staff should walk with Agnes to the toilet at night. She is taking 4 or more medicines "
     "and has lost weight recently.",
     "Staff should walk with Agnes to the toilet at night."),
    ("Staff should make sure Agnes's glasses are clean and within reach. Agnes has poor vision.",
     "Staff should make sure Agnes's glasses are clean and within reach."),
])
def test_a_sentence_that_only_describes_the_resident_is_taken_out(text: str,
                                                                  expected: str) -> None:
    assert strip_descriptions(text, "Agnes McPhail") == expected


@pytest.mark.parametrize("text", [
    "Staff should offer Agnes a warm drink before bed. She likes tea with milk.",
    "Staff should walk with Agnes at night. She must use her frame.",
    "Staff should check Willie's weight weekly (46.8 kg on 18/11/2026).",
])
def test_care_and_preferences_in_a_second_sentence_stay(text: str) -> None:
    assert strip_descriptions(text, "Agnes McPhail") == text
