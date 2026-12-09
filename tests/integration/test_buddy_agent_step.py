"""The agentic Buddy: POST /buddy/agent/step, with the planner, reader and answer models faked.

Java runs the loop and the tools; these tests check what this service owns: the tool calls it
asks for (Java's names and arguments), the evidence it keeps between steps, reading large
results down to labelled facts, the answer prompt, and errors.
"""

import re
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, BaseMessage

from careplan_ai.api.app import create_app
from careplan_ai.buddy import agent, service
from careplan_ai.buddy.agent_schemas import Relevant

pytestmark = pytest.mark.integration

HEADERS = {"X-Api-Key": "test-api-key"}


class FakeAnswerModel:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.sent: list[BaseMessage] = []

    async def ainvoke(self, messages: list[BaseMessage]) -> AIMessage:
        self.sent = messages
        return AIMessage(
            content=self.reply,
            usage_metadata={"input_tokens": 2100, "output_tokens": 90, "total_tokens": 2190},
        )


class FakePlanner:
    """Answers each planning turn with the tool calls it was given, in order."""

    def __init__(self, *turns: list[dict[str, Any]], error: Exception | None = None) -> None:
        self.turns = list(turns)
        self.error = error
        self.prompts: list[str] = []
        self.tools: list[str] = []

    async def __call__(
        self, role: str, messages: list[BaseMessage], tools: list[Any], *, force: str | None = None
    ) -> AIMessage:
        self.prompts.append(str(messages[0].content))
        self.tools = [t.__name__ for t in tools]
        if self.error:
            raise self.error
        calls = self.turns.pop(0)
        return AIMessage(
            content="",
            tool_calls=[
                {"name": c["name"], "args": c["args"], "id": f"t{i}"} for i, c in enumerate(calls)
            ],
        )


def _request(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "request_id": "8b6f4c1e-0000-4000-8000-000000000002",
        "user": {"first_name": "Laura", "role": "Nurse", "home": "Stobhill", "shift": ""},
        "now": "02/12/2026 10:15",
        "screen": "Residents list",
        "question": "What did the nursing note on 18/11 say about Agnes McPhail?",
        "tools": ["notes", "resident_profile", "chart_entries"],
    }
    data.update(overrides)
    return data


NOTE = {
    "ref": "S1",
    "resident": "Agnes McPhail",
    "when": "18/11/2026 10:15",
    "type": "Nursing Notes",
    "text": "GP told about Agnes's poor appetite. Fortified diet started.",
    "by": "Bea",
}


def test_step_one_asks_for_the_tools_with_javas_argument_names(
    base_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    planner = FakePlanner(
        [
            {
                "name": "Notes",
                "args": {
                    "resident": "Agnes McPhail",
                    "from_date": "18/11/2026",
                    "to_date": "18/11/2026",
                    "note_type": "Nursing",
                    "contains": None,
                },
            },
            {"name": "ResidentProfile", "args": {"resident": "Agnes McPhail"}},
        ]
    )
    monkeypatch.setattr(agent, "invoke_with_tools", planner)
    with TestClient(create_app()) as client:
        response = client.post("/buddy/agent/step", headers=HEADERS, json=_request())

    assert response.status_code == 200
    body = response.json()
    assert body["action"] == "tools"
    assert body["calls"][0]["name"] == "notes"
    # from_date / to_date are Java's from / to; empty arguments are left out.
    assert body["calls"][0]["args"] == {
        "resident": "Agnes McPhail",
        "from": "18/11/2026",
        "to": "18/11/2026",
        "note_type": "Nursing",
    }
    assert body["calls"][1]["name"] == "resident_profile"
    assert body["progress"] == "Reading Agnes McPhail's notes and profile"
    # Only the tools Java offered, plus ReadyToAnswer.
    assert planner.tools == ["Notes", "ResidentProfile", "ChartEntries", "ReadyToAnswer"]
    assert "Today is 02/12/2026" in planner.prompts[0]
    assert 'on 18/11" = from_date and to_date 18/11/2026' in planner.prompts[0]


def test_with_the_results_in_it_answers_citing_the_labels(
    base_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        agent,
        "invoke_with_tools",
        FakePlanner([{"name": "ReadyToAnswer", "args": {"reason": "found"}}]),
    )
    model = FakeAnswerModel("The nursing note says the GP was told about her poor appetite [S1].")
    monkeypatch.setattr(service, "get_buddy_model", lambda: model)
    results = [
        {
            "id": "t0",
            "name": "notes",
            "args": {"resident": "Agnes McPhail"},
            "result": {"ok": True, "items": [NOTE]},
        }
    ]
    with TestClient(create_app()) as client:
        response = client.post(
            "/buddy/agent/step", headers=HEADERS, json=_request(step=2, new_results=results)
        )

    body = response.json()
    assert body["action"] == "answer"
    assert (
        body["answer_markdown"]
        == "The nursing note says the GP was told about her poor appetite [S1]."
    )
    assert body["evidence"][0]["ref"] == "S1"
    assert body["input_tokens"] == 2100
    prompt = str(model.sent[0].content)
    assert '"ref": "S1"' in prompt
    assert "Cite every fact from a record with its label" in prompt
    assert "The nurse in charge and Stobhill's procedures decide what happens next." in prompt
    # A care situation: the records table, the nurse line, then the Open Care records table.
    assert "| Record | What it says |" in prompt
    assert "If you want to record it, Open Care has:" in prompt
    assert "| Record | Where in Open Care | What it asks for |" in prompt
    # A resident summary: overview cards, the period line, then a table of the areas.
    assert "| Area | What the records show | Last recorded |" in prompt
    assert "never rate a resident yourself" in prompt
    assert "at most about 250 words" in prompt
    # Tester 02/12/2026: no invented features, no graphs described in words, no stray safety line.
    assert "never say where to \"view or generate\" charts" in prompt
    assert "never describe in words what a graph \"would show\"" in prompt
    assert "belongs only to a care situation" in prompt
    assert "A table has at most 3 columns" in prompt


def test_the_last_step_answers_without_planning(
    base_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    planner = FakePlanner()
    monkeypatch.setattr(agent, "invoke_with_tools", planner)
    monkeypatch.setattr(
        service,
        "get_buddy_model",
        lambda: FakeAnswerModel("I can't find a nursing note on 18/11/2026."),
    )
    with TestClient(create_app()) as client:
        body = client.post(
            "/buddy/agent/step", headers=HEADERS, json=_request(step=5, must_answer=True)
        ).json()
    assert body["action"] == "answer"
    assert planner.prompts == []


def test_errors_and_nothing_found_are_kept_for_the_planner(base_env: None) -> None:
    results = [
        {
            "id": "a",
            "name": "resident_profile",
            "args": {"resident": "John Smith"},
            "result": {"ok": False, "error": "No resident called 'John Smith' at Stobhill."},
        },
        {
            "id": "b",
            "name": "notes",
            "args": {"resident": "David"},
            "result": {
                "ok": True,
                "items": [],
                "note": "No notes found from 26/11/2026 to 02/12/2026.",
            },
        },
    ]
    evidence = agent.flatten(results, 800)
    assert evidence[0]["error"] == "No resident called 'John Smith' at Stobhill."
    assert evidence[1] == {
        "tool": "notes",
        "args": {"resident": "David"},
        "found": 0,
        "note": "No notes found from 26/11/2026 to 02/12/2026.",
    }


async def test_large_results_are_read_down_to_the_records_that_help(
    base_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CAREPLAN_AI_BUDDY_AGENT_CHUNK_TOKENS", "500")
    from careplan_ai.core.config import get_settings

    get_settings.cache_clear()
    entries = [
        {
            "ref": f"S{i}",
            "resident": "David Stirling",
            "when": f"{i:02d}/11/2026 08:00",
            "chart": "TPR",
            "entry": "Temperature: 36.8; Pulse: 72; " + "x" * 300,
        }
        for i in range(1, 13)
    ]
    entries.append({"tool": "chart_entries", "args": {}, "more_not_returned": 40})
    chunks_read: list[int] = []

    async def reader(role: str, schema: type, messages: list[BaseMessage]) -> Relevant:
        records = str(messages[0].content)
        chunks_read.append(records.count('"ref"'))
        keep = (
            # A label the chunk didn't hold (S99) is dropped, never invented into the evidence.
            [Relevant.Fact(refs=["S3", "S99"], fact="Temperature 38.4 on 03/11")]
            if '"S3"' in records
            else []
        )
        return Relevant(facts=keep)

    monkeypatch.setattr(agent, "invoke_structured", reader)
    progress: list[str] = []
    kept = await agent.read_down("Has David had a temperature?", entries, progress.append)

    assert len(chunks_read) > 1  # every record read, in several chunks
    assert sum(chunks_read) == 12
    assert progress[-1] == f"Reading 12 records, part {len(chunks_read)} of {len(chunks_read)}"
    assert {"tool": "chart_entries", "args": {}, "more_not_returned": 40} in kept
    facts = [e for e in kept if e.get("refs")]
    assert facts == [
        {
            "refs": ["S3"],
            "resident": "David Stirling",
            "when": "03/11/2026 08:00",
            "chart": "TPR",
            "fact": "Temperature 38.4 on 03/11",
        }
    ]
    get_settings.cache_clear()


def test_a_failed_model_call_is_ai_unavailable(
    base_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(agent, "invoke_with_tools", FakePlanner(error=RuntimeError("model down")))
    with TestClient(create_app()) as client:
        response = client.post("/buddy/agent/step", headers=HEADERS, json=_request())
    assert response.status_code == 502
    assert response.json() == {"error": "ai_unavailable"}


def test_without_the_api_key_it_is_refused(base_env: None) -> None:
    with TestClient(create_app()) as client:
        response = client.post("/buddy/agent/step", json=_request())
    assert response.status_code == 401


async def test_facts_still_too_many_are_combined_keeping_every_label(
    base_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A year of notes: every one is read (map); the facts, still over the evidence budget, are
    combined (reduce) into fewer, each keeping the labels of all the notes it comes from."""
    monkeypatch.setenv("CAREPLAN_AI_BUDDY_AGENT_CHUNK_TOKENS", "500")
    monkeypatch.setenv("CAREPLAN_AI_BUDDY_AGENT_EVIDENCE_TOKENS", "1000")
    from careplan_ai.core.config import get_settings

    get_settings.cache_clear()
    notes = [
        {
            "ref": f"S{i}",
            "resident": "Agnes McPhail",
            "when": f"{1 + i % 28:02d}/{1 + i // 28:02d}/2026",
            "type": "Carer Notes",
            "text": f"Agnes ate half her lunch and was settled. {'x' * 120}",
        }
        for i in range(1, 301)
    ]
    rounds: list[str] = []

    async def reader(role: str, schema: type, messages: list[BaseMessage]) -> Relevant:
        instruction = str(messages[1].content)
        records = str(messages[0].content)
        refs = sorted(set(re.findall(r'"(S\d+)"', records)), key=lambda r: int(r[1:]))
        rounds.append("combine" if instruction.startswith("Combine") else "read")
        if instruction.startswith("Combine"):
            return Relevant(
                facts=[Relevant.Fact(refs=refs, fact="Ate about half at lunch; settled")]
            )
        return Relevant(
            facts=[
                Relevant.Fact(refs=[r], fact="Ate half her lunch; settled " + "y" * 60)
                for r in refs
            ]
        )

    monkeypatch.setattr(agent, "invoke_structured", reader)
    kept = await agent.read_down("How has Agnes eaten this year?", notes)

    assert rounds.count("read") > 1 and "combine" in rounds
    assert agent.estimate_tokens(kept) <= 1000
    cited = {r for e in kept for r in e["refs"]}
    assert cited == {f"S{i}" for i in range(1, 301)}  # every note still cited
    get_settings.cache_clear()


def test_how_to_questions_call_how_to_and_the_answer_keeps_the_card_and_link(
    base_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    planner = FakePlanner(
        [{"name": "HowTo", "args": {"topic": "add a note", "resident": "Agnes McPhail"}}]
    )
    monkeypatch.setattr(agent, "invoke_with_tools", planner)
    with TestClient(create_app()) as client:
        response = client.post(
            "/buddy/agent/step",
            headers=HEADERS,
            json=_request(question="How do I add a note for Agnes?", tools=["how_to", "notes"]),
        )

    body = response.json()
    assert body["calls"] == [
        {"id": "t0", "name": "how_to", "args": {"topic": "add a note", "resident": "Agnes McPhail"}}
    ]
    assert body["progress"] == "Reading Agnes McPhail's Open Care guides"
    assert planner.tools == ["HowTo", "Notes", "ReadyToAnswer"]
    assert "call how_to with the topic" in planner.prompts[0]

    ready = FakePlanner([{"name": "ReadyToAnswer", "args": {"reason": "ok"}}])
    monkeypatch.setattr(agent, "invoke_with_tools", ready)
    model = FakeAnswerModel("Open the Notes tab [S1].\n\n[[howto:notes]]")
    monkeypatch.setattr(service, "get_buddy_model", lambda: model)
    guide = {
        "ref": "S1",
        "title": "Add a note",
        "steps": ["Open the Notes tab and click Add Note."],
        "card": "[[howto:notes]]",
        "link": "/service-user/daily-notes?id=81362",
    }
    results = [
        {"id": "t0", "name": "how_to", "args": {}, "result": {"ok": True, "items": [guide]}}
    ]
    with TestClient(create_app()) as client:
        response = client.post(
            "/buddy/agent/step",
            headers=HEADERS,
            json=_request(question="How do I add a note for Agnes?", step=2, new_results=results),
        )

    assert response.json()["action"] == "answer"
    prompt = str(model.sent[0].content)
    assert "[[howto:notes]]" in prompt
    assert "/service-user/daily-notes?id=81362" in prompt
    assert "Never invent a link or a card." in prompt
    assert "even when the evidence holds them" in prompt


def test_the_ai_chooses_the_charts_and_cards_and_the_guardrail_keeps_only_real_ones(
    base_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    reply = ("**Agnes's TPR [S1].**\n\n[[chart:line:temp:81362]]\n[[chart:line:temp:99999]]\n"
             "[[chart:bar:fluid:81362]]\n[[must:81362]]\n[[made:up]]")
    model = FakeAnswerModel(reply)
    monkeypatch.setattr(agent, "invoke_with_tools", FakePlanner())
    monkeypatch.setattr(service, "get_buddy_model", lambda: model)
    evidence = [{"ref": "S1", "resident": "Agnes McPhail", "resident_id": "81362",
                 "chart": "TPR & BP", "value": "Temperature: 36.6"}]
    request = _request(
        step=5, must_answer=True, question="give me summary for tpr to Agnes?", evidence=evidence,
        chart_metrics=[{"metric": "temp", "label": "Temperature", "types": ["line", "bar"]},
                       {"metric": "stats", "label": "a get_stats result", "types": ["bar"],
                        "scope": "result"}],
        cards={"must:<id>": "a resident's latest MUST score"},
    )
    with TestClient(create_app()) as client:
        body = client.post("/buddy/agent/step", headers=HEADERS, json=request).json()
    # The prompt offers exactly Open Care's charts and cards; no rule from the question's words.
    prompt = str(model.sent[0].content)
    assert "- temp (Temperature; resident): line, bar" in prompt
    assert "[[must:<id>]] = a resident's latest MUST score" in prompt
    # Only real charts and cards for ids the tools returned are kept.
    assert "[[chart:line:temp:81362]]" in body["answer_markdown"]
    assert "[[must:81362]]" in body["answer_markdown"]
    for gone in ("99999", "fluid", "made:up"):
        assert gone not in body["answer_markdown"]


def test_a_call_already_made_is_not_made_again_so_the_step_answers(
    base_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 09/12/2026: "Who needs my attention?" read every resident's tasks four times.
    planner = FakePlanner([{"name": "Notes", "args": {"resident": "Agnes McPhail"}}])
    monkeypatch.setattr(agent, "invoke_with_tools", planner)
    monkeypatch.setattr(
        service, "get_buddy_model", lambda: FakeAnswerModel("The GP was told [S1].")
    )
    results = [
        {
            "id": "t0",
            "name": "notes",
            "args": {"resident": "Agnes McPhail"},
            "result": {"ok": True, "items": [NOTE]},
        }
    ]
    made = [{"name": "notes", "args": {"resident": "Agnes McPhail"}}]
    with TestClient(create_app()) as client:
        body = client.post(
            "/buddy/agent/step",
            headers=HEADERS,
            json=_request(step=2, new_results=results, calls_made=made),
        ).json()
    assert body["action"] == "answer"
    assert body["answer_markdown"] == "The GP was told [S1]."


def test_the_same_tool_with_other_arguments_is_still_called(
    base_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    planner = FakePlanner(
        [
            {"name": "Notes", "args": {"resident": "Agnes McPhail"}},
            {"name": "Notes", "args": {"resident": "Agnes McPhail", "from_date": "01/11/2026"}},
        ]
    )
    monkeypatch.setattr(agent, "invoke_with_tools", planner)
    made = [{"name": "notes", "args": {"resident": "Agnes McPhail"}}]
    with TestClient(create_app()) as client:
        body = client.post(
            "/buddy/agent/step", headers=HEADERS, json=_request(step=2, calls_made=made)
        ).json()
    assert body["action"] == "tools"
    assert [c["args"] for c in body["calls"]] == [
        {"resident": "Agnes McPhail", "from": "01/11/2026"}
    ]
