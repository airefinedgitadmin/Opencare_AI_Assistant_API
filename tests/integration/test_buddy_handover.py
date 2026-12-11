"""AI assisted handover notes (OPENCARE-137): /buddy/handover/draft and /improve with the model
faked - the contract with Java and the deterministic guardrails."""

import asyncio
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import BaseMessage

from careplan_ai.agents.base.llm import get_agent_model
from careplan_ai.api.app import create_app
from careplan_ai.buddy import handover
from careplan_ai.buddy.handover import (
    ModelDraft,
    ModelImproved,
    ModelImprovedLine,
    ModelLine,
    ModelSource,
    digit_tokens,
)
from careplan_ai.buddy.orchestrator.skills import all_skills

pytestmark = pytest.mark.integration

HEADERS = {"X-Api-Key": "test-api-key"}

GP = "GP visited at 11:30 about the sacral area. Cream prescribed."
FALL = "Found on the floor beside his bed at 10:40. Bruise to the left elbow."
SON = "Son phoned, asked to be called back about the GP visit."


def _draft_request(**kw: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "request_id": "h-1",
        "kind": "draft",
        "shift": {"name": "Day", "date": "2026-12-09", "start": "07:45", "end": "20:00"},
        "records": [
            {"id": "note:123", "type": "External Professional Note", "category": "clinical",
             "local_time": "11:30", "local_date": "09/12/2026", "text": GP},
            {"id": "note:200", "type": "Relative Communications", "category": "family",
             "local_time": "14:00", "local_date": "09/12/2026", "text": SON},
            {"id": "falls:7", "type": "Falls Diary", "category": "safety",
             "local_time": "10:40", "local_date": "09/12/2026", "text": FALL},
        ],
        "previous_handover": {"id": "handover:8", "text": "• Chase the pharmacy about the cream."},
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

    monkeypatch.setattr(handover, "invoke_structured", structured)


def _post(path: str, body: dict[str, Any], headers: dict[str, str] | None = None) -> Any:
    with TestClient(create_app()) as client:
        return client.post(path, headers=HEADERS if headers is None else headers, json=body)


def test_a_draft_keeps_cited_lines_in_safety_clinical_plans_family_order(
    base_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent: list = []
    _fake(monkeypatch, ModelDraft(lines=[
        ModelLine(text="• Son to be called back about the GP visit.",
                  sources=[ModelSource(id="note:200", quote="asked to be called back")]),
        ModelLine(text="GP visited at 11:30 about the sacral area.",
                  sources=[ModelSource(id="note:123", quote=GP[:41])]),
        ModelLine(text="Pharmacy still to be chased about the cream.",
                  sources=[ModelSource(id="handover:8", quote="Chase the pharmacy")]),
        ModelLine(text="Found on the floor beside his bed at 10:40.",
                  sources=[ModelSource(id="falls:7", quote="Found on the floor beside his bed")]),
    ]), sent)

    response = _post("/buddy/handover/draft", _draft_request())

    assert response.status_code == 200
    body = response.json()
    assert body == {"no_changes": False, "lines": [
        {"text": "Found on the floor beside his bed at 10:40.",
         "sources": [{"id": "falls:7", "quote": "Found on the floor beside his bed"}]},
        {"text": "GP visited at 11:30 about the sacral area.",
         "sources": [{"id": "note:123", "quote": "GP visited at 11:30 about the sacral area"}]},
        {"text": "Pharmacy still to be chased about the cream.",
         "sources": [{"id": "handover:8", "quote": "Chase the pharmacy"}]},
        {"text": "Son to be called back about the GP visit.",
         "sources": [{"id": "note:200", "quote": "asked to be called back"}]},
    ]}
    role, schema, messages = sent[0]
    assert role == "primary" and schema is ModelDraft
    assert "No diagnosis" in str(messages[0].content)
    data = str(messages[1].content)
    assert "[note:123] External Professional Note | clinical | 09/12/2026 11:30" in data
    assert GP in data and "SHIFT: Day on 2026-12-09, 07:45 to 20:00" in data
    assert "[handover:8]" in data and "REDRAFT" not in data


def test_lines_citing_no_valid_record_are_dropped_and_bad_quotes_removed(
    base_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake(monkeypatch, ModelDraft(lines=[
        ModelLine(text="Made up line.", sources=[ModelSource(id="note:999", quote="x")]),
        ModelLine(text="No source at all.", sources=[]),
        ModelLine(text="GP visited about the sacral area.",
                  sources=[ModelSource(id="note:123", quote="GP came to see him"),
                           ModelSource(id="note:404", quote="anything"),
                           ModelSource(id="note:123", quote="GP visited")]),
    ]))

    body = _post("/buddy/handover/draft", _draft_request(kind="redraft")).json()

    assert body == {"no_changes": False, "lines": [
        {"text": "GP visited about the sacral area.",
         "sources": [{"id": "note:123", "quote": None}]},
    ]}


def test_a_line_with_a_number_no_cited_record_has_is_dropped(
    base_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake(monkeypatch, ModelDraft(lines=[
        ModelLine(text="GP visited at 13:15.", sources=[ModelSource(id="note:123")]),
        ModelLine(text="Fall at 10:40 on 09/12.", sources=[ModelSource(id="falls:7")]),
    ]))

    body = _post("/buddy/handover/draft", _draft_request()).json()

    assert [line["text"] for line in body["lines"]] == ["Fall at 10:40 on 09/12."]


def test_nothing_surviving_or_nothing_recorded_is_no_changes(
    base_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake(monkeypatch, ModelDraft(lines=[ModelLine(text="No changes recorded.", sources=[])]))
    body = _post("/buddy/handover/draft", _draft_request()).json()
    assert body == {"no_changes": True, "lines": []}

    sent: list = []
    _fake(monkeypatch, RuntimeError("should not be called"), sent)
    body = _post("/buddy/handover/draft",
                 _draft_request(records=[], previous_handover=None)).json()
    assert body == {"no_changes": True, "lines": []} and sent == []


def test_draft_request_schema(base_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
    _fake(monkeypatch, ModelDraft(lines=[]))
    assert _post("/buddy/handover/draft", _draft_request(kind="rewrite")).status_code == 422
    bad = _draft_request()
    bad["records"][0]["id"] = ""
    assert _post("/buddy/handover/draft", bad).status_code == 422
    # An unknown category is ordered last, not rejected.
    req = handover.DraftRequest.model_validate(
        {"records": [{"id": "a", "category": "Weather", "text": "t"},
                     {"id": "b", "category": " SAFETY ", "text": "t"}]})
    assert [r.category for r in req.records] == ["other", "safety"]


def test_the_api_key_is_required(base_env: None) -> None:
    assert _post("/buddy/handover/draft", _draft_request(), headers={}).status_code == 401
    assert _post("/buddy/handover/improve", {"request_id": "x", "lines": []},
                 headers={"X-Api-Key": "wrong"}).status_code == 401


def test_a_failing_model_is_503_ai_unavailable(
    base_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake(monkeypatch, RuntimeError("down"))
    draft = _post("/buddy/handover/draft", _draft_request())
    improve = _post("/buddy/handover/improve",
                    {"request_id": "x", "lines": [{"text": "GP came", "source_ids": ["note:1"]}]})
    for response in (draft, improve):
        assert response.status_code == 503
        assert response.json() == {"error": "ai_unavailable"}


def test_handover_has_its_own_longer_time_limits(
    base_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A draft often takes 30-50 s: each try gets handover's own limit (80 s by default), not the
    shared 30 s per try, so a slow draft is not cut off and started again."""
    timeouts: list = []
    _fake(monkeypatch, ModelDraft(lines=[]), timeouts=timeouts)
    _post("/buddy/handover/draft", _draft_request())
    _post("/buddy/handover/improve",
          {"request_id": "x", "lines": [{"text": "GP came", "source_ids": ["note:1"]}]})
    assert timeouts == [80.0, 80.0]

    monkeypatch.setenv("CAREPLAN_AI_HANDOVER_LLM_TIMEOUT_SECONDS", "55")
    handover.get_settings.cache_clear()
    timeouts.clear()
    _post("/buddy/handover/draft", _draft_request())
    assert timeouts == [55.0]


def test_a_draft_over_the_handover_time_limit_is_503_ai_unavailable(
    base_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def slow(*args: Any, **kwargs: Any) -> Any:
        await asyncio.sleep(5)
        return ModelDraft(lines=[])

    monkeypatch.setattr(handover, "invoke_structured", slow)
    monkeypatch.setenv("CAREPLAN_AI_HANDOVER_TIMEOUT_SECONDS", "0.05")
    handover.get_settings.cache_clear()
    response = _post("/buddy/handover/draft", _draft_request())
    assert response.status_code == 503
    assert response.json() == {"error": "ai_unavailable"}


def test_the_shared_model_keeps_its_own_timeout(base_env: None) -> None:
    """Care plan and Buddy chat still get llm_request_timeout_seconds; only a caller that asks
    for a different timeout (handover) gets one."""
    shared = get_agent_model("primary")
    longer = get_agent_model("primary", 80.0)
    assert shared.request_timeout == 30.0
    assert longer.request_timeout == 80.0
    assert get_agent_model("primary") is shared


def test_improve_changes_wording_only_and_keeps_count_order_and_sources(
    base_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent: list = []
    _fake(monkeypatch, ModelImproved(lines=[
        ModelImprovedLine(index=2, text="Fluids 1100 ml of a 1,500 ml target; target not met."),
        ModelImprovedLine(index=1, text="GP visited at 11:45 about the sacral area."),
        ModelImprovedLine(index=4, text=""),
        ModelImprovedLine(index=5, text="Not a line that was sent."),
    ]), sent)
    lines = [
        {"text": "GP visited at 11:30 about sacral area .", "source_ids": ["note:123"]},
        {"text": "Fluids 1,100 ml of 1,500 ml target. Target not met .", "source_ids": ["f:1"]},
        {"text": "Son to be called back.", "source_ids": []},
        {"text": "Pain score 7, paracetamol given.", "source_ids": ["p:1", "p:2"]},
    ]

    response = _post("/buddy/handover/improve", {"request_id": "i-1", "lines": lines})

    assert response.status_code == 200
    assert response.json() == {"lines": [
        lines[0],  # 11:30 became 11:45: returned unchanged
        {"text": "Fluids 1100 ml of a 1,500 ml target; target not met.", "source_ids": ["f:1"]},
        lines[2],  # not returned by the model
        lines[3],  # returned empty
    ]}
    role, schema, messages = sent[0]
    assert schema is ModelImproved and "1. GP visited at 11:30" in str(messages[1].content)
    assert "Never add, remove or change a fact" in str(messages[0].content)


def test_digit_tokens_compare_numbers_times_and_dates() -> None:
    assert digit_tokens("1,100 ml at 09:30 on 9/12") == digit_tokens("1100 ml at 9:30 on 09/12")
    assert digit_tokens("at 11:30") != digit_tokens("at 11:45")
    assert digit_tokens("score 7 and 7") != digit_tokens("score 7")


def test_the_handover_skill_ships_for_buddy_chat(base_env: None) -> None:
    skill = all_skills()["handover"]
    assert skill.tools == ()
    assert "acknowledge" in skill.description
    for words in ("Fluid and Food Chart", "Dressing Change Log", "Carers do not acknowledge",
                  "60 minutes before shift end", "open actions still relevant"):
        assert words in skill.instructions, words
