"""Open Care Buddy answers streamed token by token: /buddy/chat/stream and
/buddy/agent/step/stream, with the model faked."""

import json
from collections.abc import AsyncIterator
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessageChunk, BaseMessage

from careplan_ai.api.app import create_app
from careplan_ai.buddy import agent, service
from careplan_ai.buddy.streaming import LineGate

pytestmark = pytest.mark.integration

HEADERS = {"X-Api-Key": "test-api-key"}


class FakeStreamModel:
    """Streams the given pieces as the model would; can fail after some of them."""

    def __init__(self, pieces: list[str], fail_after: int | None = None) -> None:
        self.pieces = pieces
        self.fail_after = fail_after

    async def astream(self, messages: list[BaseMessage], **_: Any) -> AsyncIterator[AIMessageChunk]:
        for i, piece in enumerate(self.pieces):
            if self.fail_after is not None and i == self.fail_after:
                raise RuntimeError("model went away")
            yield AIMessageChunk(content=piece)
        yield AIMessageChunk(
            content="",
            usage_metadata={"input_tokens": 1500, "output_tokens": 60, "total_tokens": 1560},
        )


def events(body: str) -> list[tuple[str, dict[str, Any]]]:
    out = []
    for block in body.strip().split("\n\n"):
        if block.startswith(":"):
            continue  # a comment (keep-alive), as an SSE client skips it
        lines = dict(line.split(": ", 1) for line in block.split("\n"))
        out.append((lines["event"], json.loads(lines["data"])))
    return out


def _chat_request(question: str = "How is Ewan eating?") -> dict[str, Any]:
    return {
        "request_id": "8b6f4c1e-0000-4000-8000-000000000003",
        "user": {"first_name": "Laura", "role": "Carer", "home": "Stobhill", "shift": ""},
        "now": "02/12/2026 10:15",
        "screen": "Residents list",
        "question": question,
        "history": [],
        "context": {},
    }


def test_the_answer_streams_token_by_token_and_the_sources_line_never_shows(
    base_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    pieces = [
        "Ewan",
        " ate",
        " well",
        " at lunch.",
        "\nSou",
        "rces: [Source: Notes · Carer Note",
        " · 23/11/2026 14:10]",
    ]
    monkeypatch.setattr(service, "get_buddy_model", lambda: FakeStreamModel(pieces))
    with TestClient(create_app()) as client:
        response = client.post("/buddy/chat/stream", headers=HEADERS, json=_chat_request())

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    got = events(response.text)
    tokens = [d["t"] for e, d in got if e == "token"]
    # Each piece on as it came; the Sources line held back and dropped.
    assert tokens[:4] == ["Ewan", " ate", " well", " at lunch."]
    assert "".join(tokens).strip() == "Ewan ate well at lunch."
    name, done = got[-1]
    assert name == "done"
    assert done["answer_markdown"] == "Ewan ate well at lunch."
    assert done["sources"] == [{"area": "Notes", "item": "Carer Note", "date": "23/11/2026 14:10"}]
    assert done["output_tokens"] == 60


def test_a_failure_part_way_ends_with_an_error_event(
    base_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        service, "get_buddy_model", lambda: FakeStreamModel(["Ewan", " ate"], fail_after=1)
    )
    with TestClient(create_app()) as client:
        got = events(client.post("/buddy/chat/stream", headers=HEADERS, json=_chat_request()).text)
    assert got[0] == ("token", {"t": "Ewan"})
    assert got[-1] == ("error", {"error": "ai_unavailable", "reason": "RuntimeError"})


def test_the_agent_answer_streams_after_a_progress_line(
    base_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        service, "get_buddy_model", lambda: FakeStreamModel(["Agnes was", " anxious [S3]."])
    )
    request = {
        **_chat_request("How has Agnes been?"),
        "step": 3,
        "must_answer": True,
        "evidence": [
            {
                "ref": "S3",
                "resident": "Agnes McPhail",
                "when": "27/11/2026 18:39",
                "type": "Carer Notes",
                "text": "Agnes is getting anxious.",
            }
        ],
    }
    request.pop("context")
    with TestClient(create_app()) as client:
        got = events(client.post("/buddy/agent/step/stream", headers=HEADERS, json=request).text)

    assert got[0] == ("progress", {"text": agent.WRITING})
    assert [d["t"] for e, d in got if e == "token"] == ["Agnes was", " anxious [S3]."]
    name, done = got[-1]
    assert name == "done"
    assert done["action"] == "answer"
    assert done["answer_markdown"] == "Agnes was anxious [S3]."
    assert done["evidence"][0]["ref"] == "S3"


def test_an_agent_planning_step_streams_one_tools_event(
    base_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def planner(role: str, messages: Any, tools: Any, *, force: Any = None) -> Any:
        from langchain_core.messages import AIMessage

        return AIMessage(
            content="",
            tool_calls=[
                {"name": "Notes", "args": {"resident": "Agnes McPhail", "days": 7}, "id": "t0"}
            ],
        )

    monkeypatch.setattr(agent, "invoke_with_tools", planner)
    request = {**_chat_request("How has Agnes been?"), "tools": ["notes"]}
    request.pop("context")
    with TestClient(create_app()) as client:
        got = events(client.post("/buddy/agent/step/stream", headers=HEADERS, json=request).text)
    assert [e for e, _ in got] == ["tools"]
    assert got[0][1]["calls"][0]["args"] == {"resident": "Agnes McPhail", "days": 7}
    assert got[0][1]["progress"] == "Reading Agnes McPhail's notes"


@pytest.mark.parametrize(
    ("pieces", "shown"),
    [
        (["Some", " text"], "Some text"),
        (["Nurse in charge decides."], "Nurse in charge decides."),
        (["A", "\n", "Next: ask about lunch"], "A\n"),
        (["Done.\n**Sources:** [Source: Notes · X · 1/1/2026]"], "Done.\n"),
        (["See the Sources line below."], "See the Sources line below."),
        (["[1] is a note"], "[1] is a note"),
    ],
)
def test_the_line_gate(pieces: list[str], shown: str) -> None:
    gate = LineGate()
    out = "".join(gate.feed(p) for p in pieces) + gate.finish()
    assert out == shown


def test_ordinary_text_is_passed_on_at_once_not_at_the_end_of_the_line() -> None:
    gate = LineGate()
    assert gate.feed("Agnes") == "Agnes"
    assert gate.feed(" ate") == " ate"
    # "S" may start "Sources" at the start of a line: held until clear, then passed on.
    assert gate.feed("\nS") == "\n"
    assert gate.feed("he slept well") == "She slept well"
