"""Buddy's memory: the memory agent (/buddy/memory/extract) with the model faked, and memory in
the agents' prompts."""

from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import BaseMessage

from careplan_ai.api.app import create_app
from careplan_ai.buddy.orchestrator import memory
from careplan_ai.buddy.orchestrator.agents import base_values
from careplan_ai.buddy.orchestrator.memory import Memory, MemoryUpdate, NewMemory, SessionState
from careplan_ai.buddy.orchestrator.schemas import OrchestrateRequest

pytestmark = pytest.mark.integration

HEADERS = {"X-Api-Key": "test-api-key"}


def _request(**kw: Any) -> dict[str, Any]:
    data = {
        "request_id": "r-1",
        "user": {"first_name": "Laura", "role": "Nurse", "home": "Stobhill", "shift": ""},
        "now": "02/12/2026 10:15",
        "question": "I work nights now. Keep answers short. How is Agnes's weight?",
        "answer": "**Agnes weighs 52.4 kg [1].**",
        "session": {"residents": ["Agnes McPhail"], "topic": "eating"},
        "long_term": [{"id": 5, "kind": "work_context", "text": "Works day shifts"},
                      {"id": 6, "kind": "preference", "text": "Likes tables"}],
    }
    data.update(kw)
    return data


def test_the_memory_agent_updates_the_session_and_open_care_keeps_only_what_is_allowed(
    base_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent: list[list[BaseMessage]] = []

    async def structured(role: str, schema: type, messages: list[BaseMessage]) -> Any:
        sent.append(messages)
        assert schema is MemoryUpdate and role == "reader"
        return MemoryUpdate(
            session=SessionState(residents=["Agnes McPhail"], topic="weight",
                                 summary="Asked about Agnes's weight; NHS 943 476 5919"),
            remember=[
                NewMemory(kind="work_context", text="Works night shifts"),
                NewMemory(kind="preference", text="Prefers short answers"),
                NewMemory(kind="correction", text="Her number is 07700 900123"),
            ],
            forget=[5, 99],
        )

    monkeypatch.setattr(memory, "invoke_structured", structured)
    with TestClient(create_app()) as client:
        body = client.post("/buddy/memory/extract", headers=HEADERS, json=_request()).json()

    assert body["session"]["topic"] == "weight"
    assert "943" not in body["session"]["summary"]  # identifiers never kept, even in a summary
    assert body["remember"] == [{"kind": "work_context", "text": "Works night shifts"},
                                {"kind": "preference", "text": "Prefers short answers"}]
    assert body["forget"] == [5]  # 99 is not the user's
    prompt = str(sent[0][0].content)
    assert "id 5 (work_context): Works day shifts" in prompt
    assert "Never remember" in prompt and "facts about residents' health" in prompt


def test_a_failing_memory_agent_is_no_error(
    base_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def broken(*a: Any, **k: Any) -> Any:
        raise RuntimeError("down")

    monkeypatch.setattr(memory, "invoke_structured", broken)
    with TestClient(create_app()) as client:
        response = client.post("/buddy/memory/extract", headers=HEADERS, json=_request())
    assert response.status_code == 200 and response.json() == {}


def test_memory_reaches_the_agents_as_context_never_as_evidence(base_env: None) -> None:
    req = OrchestrateRequest.model_validate({
        "request_id": "r", "user": {"first_name": "Laura", "role": "Nurse", "home": "Stobhill",
                                    "shift": ""},
        "now": "02/12/2026 10:15", "question": "And her weight?", "tool_url": "https://x/tool",
        "memory": {"session": {"residents": ["Agnes McPhail"], "topic": "eating"},
                   "long_term": [{"id": 6, "kind": "preference", "text": "Likes tables"}]},
    })
    text = base_values(req)["memory"]
    assert "THIS CHAT SO FAR" in text and "Agnes McPhail" in text
    assert "(preference) Likes tables" in text
    assert "never evidence about residents" in text
    assert memory.as_text(None) == "" and memory.as_text(Memory()) == ""
