"""QA report 14/12/2026: repeated look-ups, the document search limit, the nurse-in-charge line
on non-care answers, the team tool and the prompt rules the answers rely on."""

import asyncio
import json
from typing import Any

import httpx
import pytest
from langchain_core.messages import AIMessage

from careplan_ai.buddy import prompt_files
from careplan_ai.buddy.agent_schemas import TOOLS
from careplan_ai.buddy.orchestrator import agents, guardrails
from careplan_ai.buddy.orchestrator.schemas import OrchestrateRequest, Task
from careplan_ai.buddy.orchestrator.skills import all_skills
from careplan_ai.buddy.orchestrator.tools import OpenCareTools, call_key


def _tools(seen: list[dict[str, Any]], ok: bool = True) -> OpenCareTools:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        if not ok:
            return httpx.Response(500)
        return httpx.Response(200, json={"ok": True, "items": [{"ref": "S1", "q": body["args"]}]})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return OpenCareTools("http://oc/tool", "Bearer t", "r-1", client)


# --- BUG-13 / BUG-24: one look-up once ----------------------------------------------------------


def test_the_same_document_search_in_any_word_order_is_one_key() -> None:
    a = call_key("home_documents", {"query": "visiting hours family evening policy"})
    b = call_key("home_documents", {"query": "Policy  visiting EVENING hours family visiting"})
    assert a == b
    assert call_key("notes", {"contains": "fall b"}) != call_key("notes", {"contains": "b fall"})


async def test_a_repeated_look_up_is_answered_from_the_first_call(base_env: None) -> None:
    seen: list[dict[str, Any]] = []
    tools = _tools(seen)
    first = await tools.run("notes", {"days": 30, "contains": "fall"})
    again = await tools.run("notes", {"days": 30, "contains": " Fall "})
    assert first == again
    assert len(seen) == 1
    assert len(tools.calls) == 1  # what Buddy did lists it once


async def test_the_same_look_up_at_the_same_time_makes_one_call(base_env: None) -> None:
    seen: list[dict[str, Any]] = []
    tools = _tools(seen)
    a, b = await asyncio.gather(tools.run("notes", {"days": 30}), tools.run("notes", {"days": 30}))
    assert a == b and len(seen) == 1


async def test_a_failed_look_up_may_be_tried_again(base_env: None) -> None:
    seen: list[dict[str, Any]] = []
    tools = _tools(seen, ok=False)
    await tools.run("notes", {"days": 30})
    await tools.run("notes", {"days": 30})
    assert len(seen) == 2


async def test_the_home_documents_are_searched_at_most_the_set_number_of_times(
    base_env: None,
) -> None:
    seen: list[dict[str, Any]] = []
    tools = _tools(seen)
    await tools.run("home_documents", {"query": "visiting policy"})
    await tools.run("home_documents", {"query": "family visits"})
    third = await tools.run("home_documents", {"query": "evening visits"})
    assert len(seen) == 2
    assert third["ok"] and third["items"] == [] and "already searched" in third["note"]
    # a repeat of an earlier search is still answered from it, not refused
    repeat = await tools.run("home_documents", {"query": "policy visiting"})
    assert repeat["items"] and len(seen) == 2


def test_fresh_says_which_calls_are_shown_as_steps(base_env: None) -> None:
    tools = _tools([])
    assert tools.fresh("home_documents", {"query": "visiting policy"})
    assert not tools.fresh("home_documents", {"query": "policy visiting"})
    assert tools.fresh("home_documents", {"query": "family visits"})
    assert not tools.fresh("home_documents", {"query": "evening visits"})  # over the limit
    assert tools.fresh("notes", {"days": 30})


async def test_a_worker_shows_a_repeated_look_up_once_but_keeps_its_evidence(
    base_env: None,
) -> None:
    seen: list[dict[str, Any]] = []
    tools = _tools(seen)
    steps: list[str] = []
    calls = iter([
        AIMessage(content="", tool_calls=[
            {"name": "HomeDocuments", "id": "a", "args": {"query": "visiting policy"}},
            {"name": "HomeDocuments", "id": "b", "args": {"query": "policy visiting"}},
        ]),
        AIMessage(content="", tool_calls=[{"name": "Report", "id": "r", "args": {
            "facts": [{"fact": "Visits until 20:00", "refs": ["S1"]}], "gaps": []}}]),
    ])

    async def invoke(*_a: Any, **_k: Any) -> AIMessage:
        return next(calls)

    req = OrchestrateRequest.model_validate({
        "request_id": "r-1", "question": "Can family visit in the evening?",
        "tool_url": "http://oc/tool", "tools": ["home_documents"],
        "user": {"first_name": "Dev", "role": "Manager", "home": "Stobhill"},
        "now": "14/12/2026 12:00",
    })
    skill = all_skills()["home_policies"]
    found, evidence = await agents.run_worker(
        Task(id="t1", skill="home_policies", goal="visiting"), skill, req, tools, [], {},
        lambda _i, _s, text: steps.append(text), invoke,
    )
    assert len(seen) == 1
    assert len(steps) == 1
    assert found.facts and found.facts[0]["refs"] == ["S1"]
    assert evidence


# --- BUG-23: the nurse-in-charge line only for care situations ----------------------------------

PHRASE = "procedures decide what happens next"


def test_the_nurse_line_is_removed_from_a_non_care_answer() -> None:
    text = ("**3 residents had a fall in the last month.**\n\n| Resident | Falls |\n|---|---|\n"
            "| Abhi Wagh | 2 [S1] |\n\nThe nurse in charge and Stobhill's procedures decide what "
            "happens next.\n\n_Based on 5 Falls Diary entries._")
    out, dropped = guardrails.drop_care_line(text, PHRASE)
    assert dropped
    assert "nurse in charge" not in out
    assert "| Abhi Wagh | 2 [S1] |" in out and out.endswith("_Based on 5 Falls Diary entries._")
    assert "\n\n\n" not in out


def test_the_nurse_line_in_bold_with_more_on_its_line_keeps_the_rest() -> None:
    text = ("**The nurse in charge and Stobhill's procedures decide what happens next.** If you "
            "want to record it, Open Care has:")
    out, dropped = guardrails.drop_care_line(text, PHRASE)
    assert dropped and out == "If you want to record it, Open Care has:"
    out, _ = guardrails.drop_care_line(
        "**Two falls. The nurse in charge and Stobhill's procedures decide what happens next.**",
        PHRASE)
    assert out == "**Two falls.**"


def test_an_answer_without_the_line_is_unchanged() -> None:
    text = "**Agnes is well.**\n\n\nMore."
    assert guardrails.drop_care_line(text, PHRASE) == (text, False)


def test_the_line_is_allowed_only_for_care_situations_and_emergencies() -> None:
    assert guardrails.care_line_allowed("open_care", ["care_situation"])
    assert guardrails.care_line_allowed("emergency", [])
    assert not guardrails.care_line_allowed("open_care", ["notes", "statistics"])


# --- BUG-19 / BUG-18: the team tool and own figures ---------------------------------------------


def test_the_team_tool_is_known_and_used_by_the_staff_skill_only(base_env: None) -> None:
    assert "team_figures" in TOOLS
    assert set(TOOLS["team_figures"].model_fields) == {"from_date", "to_date"}
    skills = all_skills()
    assert "team_figures" in skills["staff_statistics"].tools
    assert "team_figures" not in skills["my_development"].tools
    assert "my_development" not in skills["staff_statistics"].tools
    assert agents._did("team_figures", {}, {"ok": True}) == "Worked out the team's figures"


# --- prompt rules the answers rely on -----------------------------------------------------------


@pytest.mark.parametrize(("name", "phrase"), [
    ("orch_writer_prompt.md", "This is from ${home}'s <document title>."),  # BUG-12
    ("agent_answer_prompt.md", "This is from ${home}'s <document title>."),  # BUG-12
    ("orch_writer_prompt.md", "No reason was recorded with the status change."),  # BUG-02
    ("orch_writer_prompt.md", "Never put the status at the end."),  # BUG-02
    ("orch_writer_prompt.md", "no card, no figures, nothing else"),  # BUG-17
    ("orch_writer_prompt.md", "Never use my_development figures"),  # BUG-18
    ("orch_writer_prompt.md", "never say there are no entries when the EVIDENCE has a result"),
    ("orch_writer_prompt.md", "never say a chart can be found or viewed anywhere in Open Care"),
    ("orch_writer_prompt.md", "before any table, also when the answer is mostly a table"),  # 23
    ("orch_planner_prompt.md", "never a care_situation task"),  # BUG-23
    ("orch_planner_prompt.md", "one staff_statistics task for team_figures"),  # BUG-19
    ("orch_planner_prompt.md", "choose the nearest chart that does"),  # BUG-21
    ("open_care_guide.md", "Open Care has no chart or graph screens"),  # BUG-22
])
def test_prompt_rules_are_present(base_env: None, name: str, phrase: str) -> None:
    assert phrase in prompt_files.load(name)


def test_document_search_retries_are_limited_in_the_skill(base_env: None) -> None:
    text = all_skills()["home_policies"].instructions
    assert "never the same words in" in text and "Never search a third time." in text
    assert "try a second wording if nothing is found" not in text
