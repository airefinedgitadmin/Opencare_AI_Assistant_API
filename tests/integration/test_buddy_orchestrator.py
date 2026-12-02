"""POST /buddy/orchestrate/stream end to end: the planner, parallel workers calling a fake Open
Care with the user's token, the streamed writer and the guardrails - every model faked."""

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage

from careplan_ai.api.app import create_app
from careplan_ai.buddy import service
from careplan_ai.buddy.orchestrator import agents, tools
from careplan_ai.buddy.orchestrator.schemas import GeneralAnswer, Plan, Task

pytestmark = pytest.mark.integration

HEADERS = {"X-Api-Key": "test-api-key", "X-Opencare-Authorization": "Bearer user-jwt"}


def events(body: str) -> list[tuple[str, dict[str, Any]]]:
    out = []
    for block in body.strip().split("\n\n"):
        if block.startswith(":"):
            continue
        lines = dict(line.split(": ", 1) for line in block.split("\n"))
        out.append((lines["event"], json.loads(lines["data"])))
    return out


class Writer:
    def __init__(self, pieces: list[str], fixed: str | None = None) -> None:
        self.pieces, self.fixed = pieces, fixed
        self.sent: list[BaseMessage] = []

    async def astream(self, messages: list[BaseMessage], **_: Any) -> AsyncIterator[AIMessageChunk]:
        self.sent = messages
        for p in self.pieces:
            yield AIMessageChunk(content=p)

    async def ainvoke(self, messages: list[BaseMessage]) -> AIMessage:
        return AIMessage(content=self.fixed or "")


class FakeOpenCare:
    """Records each tool call and the token it came with; answers like Java's tool endpoint."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.active = 0
        self.max_active = 0

    async def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.calls.append({"token": request.headers.get("X-Authorization"), **body})
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        await asyncio.sleep(0.05)
        self.active -= 1
        if body["name"] == "chart_entries":
            item = {"ref": "S1", "resident": "Agnes McPhail", "when": "01/12/2026 08:00",
                    "chart": "Weight", "value": "Weight (kg): 52.4"}
        else:
            item = {"ref": "S2", "resident": "Agnes McPhail", "name": "MUST", "score": "1",
                    "date": "18/11/2026", "risk": "Medium risk"}
        return httpx.Response(200, json={"ok": True, "items": [item]})


def _request(**kw: Any) -> dict[str, Any]:
    data = {
        "request_id": "r-1",
        "user": {"first_name": "Laura", "role": "Nurse", "home": "Stobhill", "shift": ""},
        "now": "02/12/2026 10:15",
        "screen": "Resident record",
        "resident_on_screen": {"id": 81362, "name": "Agnes McPhail"},
        "question": "How is Agnes's weight and MUST?",
        "tools": ["find_residents", "chart_entries", "chart_summary", "assessments",
                  "assessment_history"],
        "tool_url": "https://opencare.test/buddy/agent/tool",
        "chart_metrics": [{"metric": "weight", "label": "Weight (kg)", "types": ["line", "bar"]}],
        "cards": {"must:<id>": "the latest MUST score"},
    }
    data.update(kw)
    return data


@pytest.fixture
def opencare(monkeypatch: pytest.MonkeyPatch) -> FakeOpenCare:
    fake = FakeOpenCare()
    real = tools.OpenCareTools.__init__

    def init(self: tools.OpenCareTools, url: str, token: str, rid: str, client: Any = None) -> None:
        real(self, url, token, rid, httpx.AsyncClient(transport=httpx.MockTransport(fake.handler)))

    monkeypatch.setattr(tools.OpenCareTools, "__init__", init)
    return fake


def _plan(tasks: list[Task], scope: str = "open_care") -> Plan:
    return Plan(understanding="Agnes's weight and MUST", scope=scope, tasks=tasks,  # type: ignore[arg-type]
                answer_outline="one line, then a line chart of weight")


def _fake_workers(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Each worker: one tool call for its skill, then Report citing what it got."""
    seen: list[str] = []

    async def invoke(role: str, messages: list[BaseMessage], tools_: list[Any], *,
                     force: str | None = None) -> AIMessage:
        names = [t.__name__ for t in tools_]
        seen.append(",".join(names))
        tool = "ChartEntries" if "ChartEntries" in names else "Assessments"
        if any(getattr(m, "tool_call_id", None) for m in messages):
            ref = "S1" if tool == "ChartEntries" else "S2"
            fact = "Weight 52.4 kg on 01/12/2026" if ref == "S1" else "MUST 1, Medium risk"
            return AIMessage(content="", tool_calls=[{"name": "Report", "id": "rep",
                             "args": {"facts": [{"refs": [ref, "S99"], "fact": fact}]}}])
        return AIMessage(content="", tool_calls=[{"name": tool, "id": f"c-{tool}",
                         "args": {"resident": "Agnes McPhail"}}])

    monkeypatch.setattr(agents, "invoke_with_tools", invoke)
    return seen


def test_plan_parallel_workers_with_the_users_token_then_a_checked_answer(
    base_env: None, monkeypatch: pytest.MonkeyPatch, opencare: FakeOpenCare
) -> None:
    async def plan(req: Any) -> Plan:
        return _plan([Task(id="t1", skill="observations", goal="Agnes's weight, 6 months"),
                      Task(id="t2", skill="assessments", goal="Agnes's latest MUST")])

    monkeypatch.setattr(agents, "make_plan", plan)
    _fake_workers(monkeypatch)
    writer = Writer(["**Agnes weighs 52.4 kg [S1].**\n\n", "MUST **1** (Medium risk) [S2, S7].\n",
                     "[[chart:line:weight:81362]]\n\n_Based on 2 records._"])
    monkeypatch.setattr(service, "get_buddy_model", lambda: writer)

    with TestClient(create_app()) as client:
        response = client.post("/buddy/orchestrate/stream", headers=HEADERS, json=_request())
    got = events(response.text)
    kinds = [k for k, _ in got]

    assert response.status_code == 200
    # Both sub-tasks called Open Care at the same time, each with the user's own token.
    assert opencare.max_active == 2
    assert {c["name"] for c in opencare.calls} == {"chart_entries", "assessments"}
    assert all(c["token"] == "Bearer user-jwt" and c["request_id"] == "r-1" for c in opencare.calls)
    # Steps shown live, then tokens, then the checked answer.
    steps = [d["text"] for k, d in got if k == "step"]
    assert steps[0] == "Understanding the question" and "Writing the answer" in steps
    assert kinds.index("token") < kinds.index("done")
    done = dict(got)["done"]
    assert "[S7]" not in done["answer_markdown"] and "[S2]" in done["answer_markdown"]
    assert done["guard"]["dropped_labels"] == ["S7"] and done["guard"]["unsupported"] == []
    assert [t["skill"] for t in done["plan"]] == ["observations", "assessments"]
    # The writer saw the facts (S99, never returned, dropped), the chart metrics and the rules.
    prompt = str(writer.sent[0].content)
    assert "Weight 52.4 kg" in prompt and "S99" not in prompt
    assert "weight (Weight (kg); resident): line, bar" in prompt
    assert "Never invent a fact" in prompt and "### General information" in prompt


def test_a_value_not_in_the_evidence_is_repaired_before_it_is_shown(
    base_env: None, monkeypatch: pytest.MonkeyPatch, opencare: FakeOpenCare
) -> None:
    async def plan(req: Any) -> Plan:
        return _plan([Task(id="t1", skill="observations", goal="weight")])

    monkeypatch.setattr(agents, "make_plan", plan)
    _fake_workers(monkeypatch)
    writer = Writer(["**Agnes weighs 54.9 kg [S1].**"], fixed="**Agnes weighs 52.4 kg [S1].**")
    monkeypatch.setattr(service, "get_buddy_model", lambda: writer)

    with TestClient(create_app()) as client:
        got = events(client.post("/buddy/orchestrate/stream", headers=HEADERS,
                                 json=_request()).text)
    done = dict(got)["done"]
    assert done["answer_markdown"] == "**Agnes weighs 52.4 kg [S1].**"
    assert done["guard"]["repaired"] is True
    assert "Checking every value against the records" in [d["text"] for k, d in got if k == "step"]


def test_general_questions_need_no_tools_and_are_labelled(
    base_env: None, monkeypatch: pytest.MonkeyPatch, opencare: FakeOpenCare
) -> None:
    async def plan(req: Any) -> Plan:
        return _plan([Task(id="t1", skill="general_knowledge", goal="What IDDSI level 5 is")],
                     scope="general")

    async def structured(role: str, schema: type, messages: list[BaseMessage]) -> Any:
        assert schema is GeneralAnswer
        return GeneralAnswer(text="IDDSI level 5 is minced and moist.")

    monkeypatch.setattr(agents, "make_plan", plan)
    monkeypatch.setattr(agents, "invoke_structured", structured)
    writer = Writer(["**Minced and moist.**\n\n### General information\n_Not from Open Care "
                     "records._\nIDDSI level 5 is minced and moist."])
    monkeypatch.setattr(service, "get_buddy_model", lambda: writer)

    with TestClient(create_app()) as client:
        got = events(client.post("/buddy/orchestrate/stream", headers=HEADERS,
                                 json=_request(question="What is IDDSI level 5?")).text)
    assert opencare.calls == []
    assert "IDDSI level 5 is minced and moist." in str(writer.sent[0].content)
    assert dict(got)["done"]["scope"] == "general"


def test_a_failed_plan_falls_back_and_a_failed_worker_is_a_gap_not_an_error(
    base_env: None, monkeypatch: pytest.MonkeyPatch, opencare: FakeOpenCare
) -> None:
    async def plan(req: Any) -> Plan:
        raise RuntimeError("planner down")

    async def broken(*a: Any, **k: Any) -> AIMessage:
        raise RuntimeError("worker model down")

    monkeypatch.setattr(agents, "make_plan", plan)
    monkeypatch.setattr(agents, "invoke_with_tools", broken)
    writer = Writer(["**I couldn't read Agnes's records just now.**"])
    monkeypatch.setattr(service, "get_buddy_model", lambda: writer)

    with TestClient(create_app()) as client:
        got = events(client.post("/buddy/orchestrate/stream", headers=HEADERS,
                                 json=_request()).text)
    done = dict(got)["done"]
    assert done["plan"][0]["skill"] == "resident_overview"  # the resident on screen
    assert "Could not finish" in str(writer.sent[0].content)


def test_the_user_token_and_api_key_are_both_required(base_env: None) -> None:
    with TestClient(create_app()) as client:
        no_token = client.post("/buddy/orchestrate/stream", headers={"X-Api-Key": "test-api-key"},
                               json=_request())
        no_key = client.post("/buddy/orchestrate/stream",
                             headers={"X-Opencare-Authorization": "Bearer x"}, json=_request())
    assert no_token.status_code == 422
    assert no_key.status_code == 401
