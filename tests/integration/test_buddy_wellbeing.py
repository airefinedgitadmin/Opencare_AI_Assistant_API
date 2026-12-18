"""AI assisted Well-being Summary (OPENCARE-144): /buddy/wellbeing/summary with the model faked -
the contract with Java and the deterministic guardrails."""

import asyncio
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import BaseMessage

from careplan_ai.api.app import create_app
from careplan_ai.buddy import wellbeing
from careplan_ai.buddy.wellbeing import (
    ModelEvent,
    ModelLine,
    ModelSource,
    ModelSummary,
    placeholders_ok,
)

pytestmark = pytest.mark.integration

HEADERS = {"X-Api-Key": "test-api-key"}
PATH = "/buddy/wellbeing/summary"

GP = "GP visited about a chest infection. Antibiotics started."
FLUID_LINE = "Fluid intake averaged {fluid_avg} ml a day against a {fluid_target} ml target."
SON = "Son phoned and asked for an update on her appetite."


def _fact(key: str, direction: str, values: dict[str, str], default: str) -> dict[str, Any]:
    return {"key": key, "area": key.split("_")[0].title(), "direction": direction,
            "values": values, "default_text": default}


def _request(**kw: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "request_id": "w-1",
        "period": {"label": "November 2026", "from": "01/11/2026", "to": "30/11/2026",
                   "compare_from": "01/10/2026", "compare_to": "31/10/2026"},
        "facts": [
            _fact("fluid", "worse", {"fluid_avg": "990", "fluid_target": "1,500"},
                  "Fluid intake averaged 990 ml a day against a 1,500 ml target."),
            _fact("falls", "better", {"falls": "0", "falls_before": "2"},
                  "No falls, down from 2."),
            _fact("food", "same", {"eaten": "75"}, "Ate about 75% of meals, as before."),
            _fact("weight", "worse", {"weight": "58.2", "change": "1.4"},
                  "Weight 58.2 kg, down 1.4 kg."),
            _fact("mood", "same", {}, "No distress episodes recorded."),
        ],
        "records": [
            {"id": "note:11", "type": "External Professional Note", "local_date": "12/11/2026",
             "local_time": "11:30", "text": GP},
            {"id": "note:12", "type": "Relative Communications", "local_date": "20/11/2026",
             "local_time": "15:00", "text": SON},
        ],
    }
    data.update(kw)
    return data


def _fake(monkeypatch: pytest.MonkeyPatch, result: Any, sent: list | None = None,
          timeouts: list | None = None) -> None:
    async def structured(role: str, schema: type, messages: list[BaseMessage],
                         *, timeout: float | None = None) -> Any:
        if sent is not None:
            sent.append((role, schema, messages))
        if timeouts is not None:
            timeouts.append(timeout)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(wellbeing, "invoke_structured", structured)


def _post(body: dict[str, Any], headers: dict[str, str] | None = None) -> Any:
    with TestClient(create_app()) as client:
        return client.post(PATH, headers=HEADERS if headers is None else headers, json=body)


def test_lines_keep_placeholders_and_come_worse_better_same(
    base_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent: list = []
    _fake(monkeypatch, ModelSummary(lines=[
        ModelLine(fact_key="food", text="Ate about {eaten}% of meals, the same as before."),
        ModelLine(fact_key="falls", text="• No falls this month, down from {falls_before}."),
        ModelLine(fact_key="fluid", text=FLUID_LINE),
        ModelLine(fact_key="weight", text="Weight was {weight} kg, down {change} kg."),
    ]), sent)

    response = _post(_request())

    assert response.status_code == 200
    body = response.json()
    assert [line["fact_key"] for line in body["lines"]] == ["fluid", "weight", "falls", "food"]
    assert body["lines"][0]["text"] == FLUID_LINE
    assert body["lines"][2]["text"] == "No falls this month, down from {falls_before}."
    assert body["events"] == []
    role, schema, messages = sent[0]
    assert role == "primary" and schema is ModelSummary
    data = messages[1].content
    assert "November 2026 (01/11/2026 to 30/11/2026), compared with 01/10/2026" in data
    assert "{fluid_avg}, {fluid_target}" in data and "[note:11]" in data


def test_a_line_with_a_written_number_or_unknown_placeholder_or_fact_is_dropped(
    base_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake(monkeypatch, ModelSummary(lines=[
        ModelLine(fact_key="fluid", text="Fluid intake averaged 990 ml a day."),
        ModelLine(fact_key="weight", text="Weight was {weight} kg against {fluid_target}."),
        ModelLine(fact_key="sleep", text="Slept well."),
        ModelLine(fact_key="falls", text="No falls, down from {falls_before}."),
        ModelLine(fact_key="falls", text="A second falls line."),
        ModelLine(fact_key="mood", text="   "),
    ]))
    body = _post(_request()).json()
    # only the model's own line that passed; Java adds the facts' wording up to its minimum, so
    # it knows which wording is the model's.
    assert [(line["fact_key"], line["text"]) for line in body["lines"]] == [
        ("falls", "No falls, down from {falls_before}."),
    ]


@pytest.mark.parametrize("fact_key,text", [
    ("fluid", "Fluid intake was about nine hundred ml, below {fluid_target}."),
    ("fluid", "Fluid intake improved to {fluid_avg} ml."),
    ("falls", "Falls got worse than {falls_before} before."),
    ("food", "Ate about {eaten}% of meals, an improvement."),
    ("food", "Ate about {eaten}% of meals; see https://example.com"),
    ("fluid", "Staff should offer more drinks than {fluid_avg} ml."),
    ("weight", "Weight {weight kg} stable {change"),
    ("mood", "Settled. " + "Calm. " * 60),
])
def test_number_words_advice_links_contradictions_and_stray_braces_are_dropped(
    base_env: None, monkeypatch: pytest.MonkeyPatch, fact_key: str, text: str
) -> None:
    _fake(monkeypatch, ModelSummary(lines=[ModelLine(fact_key=fact_key, text=text)]))
    assert _post(_request()).json()["lines"] == []


def test_short_quotes_are_not_evidence_and_events_have_no_number_words(
    base_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake(monkeypatch, ModelSummary(
        lines=[ModelLine(fact_key="mood", text="Settled and calm.",
                         sources=[ModelSource(id="note:12", quote="e")])],
        events=[ModelEvent(id="note:11", label="Hospital admission on the third of March")],
    ))
    body = _post(_request()).json()
    assert body["lines"][0]["sources"] == [{"id": "note:12", "quote": None}]
    assert body["events"] == []


def test_sources_must_be_records_sent_and_quotes_exact(
    base_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake(monkeypatch, ModelSummary(lines=[
        ModelLine(fact_key="mood", text="Her son asked for an update on her appetite.", sources=[
            ModelSource(id="note:12", quote="asked for an update on her appetite"),
            ModelSource(id="note:12", quote="again"),
            ModelSource(id="note:99", quote="made up"),
            ModelSource(id="note:11", quote="GP said she is fine"),
        ]),
    ]))
    body = _post(_request(facts=[_request()["facts"][4]])).json()
    assert body["lines"][0]["sources"] == [
        {"id": "note:12", "quote": "asked for an update on her appetite"},
        {"id": "note:11", "quote": None},
    ]


def test_events_are_records_sent_with_short_labels_and_no_digits(
    base_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake(monkeypatch, ModelSummary(lines=[], events=[
        ModelEvent(id="note:11", label="GP visit: chest infection, antibiotics started"),
        ModelEvent(id="note:11", label="Repeat"),
        ModelEvent(id="note:12", label="Son phoned on 20/11"),
        ModelEvent(id="note:77", label="Made up"),
        ModelEvent(id="note:12", label="x" * 81),
    ]))
    body = _post(_request()).json()
    assert body["events"] == [
        {"id": "note:11", "label": "GP visit: chest infection, antibiotics started"}]


def test_at_most_ten_events_and_the_line_cap(
    base_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    records = [{"id": f"note:{n}", "type": "Daily Note", "text": "t"} for n in range(12)]
    facts = [_fact(f"f{chr(97 + n)}", "same", {}, f"Fact {chr(97 + n)}.") for n in range(10)]
    _fake(monkeypatch, ModelSummary(
        lines=[ModelLine(fact_key=f["key"], text="Stayed the same.") for f in facts],
        events=[ModelEvent(id=r["id"], label="GP visit") for r in records],
    ))
    body = _post(_request(facts=facts, records=records)).json()
    assert len(body["events"]) == 10
    assert len(body["lines"]) == 8

    monkeypatch.setenv("CAREPLAN_AI_WELLBEING_MAX_LINES", "5")
    wellbeing.get_settings.cache_clear()
    assert len(_post(_request(facts=facts, records=records)).json()["lines"]) == 5


def test_no_facts_means_no_model_call(base_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list = []
    _fake(monkeypatch, RuntimeError("should not be called"), sent)
    assert _post(_request(facts=[])).json() == {"lines": [], "events": []}
    assert sent == []


def test_request_schema(base_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
    _fake(monkeypatch, ModelSummary())
    bad = _request()
    bad["facts"][0]["direction"] = "sideways"
    assert _post(bad).status_code == 422
    bad = _request()
    bad["records"][0]["id"] = ""
    assert _post(bad).status_code == 422
    req = wellbeing.SummaryRequest.model_validate(_request())
    assert req.period.from_ == "01/11/2026"


def test_the_api_key_is_required(base_env: None) -> None:
    assert _post(_request(), headers={}).status_code == 401
    assert _post(_request(), headers={"X-Api-Key": "wrong"}).status_code == 401


def test_a_failing_model_is_503_ai_unavailable(
    base_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake(monkeypatch, RuntimeError("down"))
    response = _post(_request())
    assert response.status_code == 503
    assert response.json() == {"error": "ai_unavailable"}


def test_wellbeing_has_its_own_time_limits(
    base_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    timeouts: list = []
    _fake(monkeypatch, ModelSummary(), timeouts=timeouts)
    _post(_request())
    assert timeouts == [80.0]

    async def slow(*args: Any, **kwargs: Any) -> Any:
        await asyncio.sleep(5)
        return ModelSummary()

    monkeypatch.setattr(wellbeing, "invoke_structured", slow)
    monkeypatch.setenv("CAREPLAN_AI_WELLBEING_TIMEOUT_SECONDS", "0.05")
    wellbeing.get_settings.cache_clear()
    response = _post(_request())
    assert response.status_code == 503


def test_placeholders_ok(base_env: None) -> None:
    assert placeholders_ok("Averaged {fluid_avg} ml", {"fluid_avg"})
    assert not placeholders_ok("Averaged {fluid_avg} ml over 30 days", {"fluid_avg"})
    assert not placeholders_ok("Averaged {other} ml", {"fluid_avg"})
    assert placeholders_ok("No change.", set())
    assert not placeholders_ok("Averaged {fluid_avg} ml, about twice the target", {"fluid_avg"})
    assert not placeholders_ok("Averaged {fluid_avg ml", {"fluid_avg"})
