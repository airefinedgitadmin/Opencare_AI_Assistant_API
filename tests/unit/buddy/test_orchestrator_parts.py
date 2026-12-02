"""The orchestrator's parts without a model: skills, guardrails, the order sub-tasks run in."""

import pytest

from careplan_ai.buddy.agent_schemas import TOOLS
from careplan_ai.buddy.orchestrator import guardrails
from careplan_ai.buddy.orchestrator.run import waves
from careplan_ai.buddy.orchestrator.schemas import Task
from careplan_ai.buddy.orchestrator.skills import all_skills, catalog, parse, tools_for, usable


def test_every_shipped_skill_loads_with_real_tools(base_env: None) -> None:
    skills = all_skills()
    assert {"resident_overview", "observations", "assessments", "care_plans", "notes",
            "tasks_today", "my_development", "home_policies", "portal_how_to",
            "care_situation", "general_knowledge"} <= set(skills)
    for s in skills.values():
        assert s.description and all(t in TOOLS for t in s.tools)
    assert skills["general_knowledge"].tools == ()


def test_the_planner_only_sees_skills_whose_tools_are_offered(base_env: None) -> None:
    offered = ["find_residents", "chart_entries", "chart_summary"]
    names = set(usable(offered))
    assert "observations" in names and "general_knowledge" in names
    assert "my_development" not in names and "home_policies" not in names
    assert "- observations:" in catalog(offered)
    assert tools_for(all_skills()["observations"], offered) == offered


def test_a_bad_skill_file_is_refused() -> None:
    with pytest.raises(ValueError):
        parse("no header")
    with pytest.raises(ValueError):
        parse("---\nname: x\ndescription: y\ntools: drop_tables\n---\nhi")


def test_labels_no_tool_returned_are_removed() -> None:
    out = guardrails.check_answer("Agnes ate well [S1, S9]. Slept [S7].", {"S1"}, "")
    assert out.markdown == "Agnes ate well [S1]. Slept ."
    assert out.dropped_labels == ["S9", "S7"]


def test_identifiers_are_hidden_but_tokens_and_links_are_kept() -> None:
    text = ("NHS 943 476 5919, NI AB123456C, phone 07700 900123, mail a.b@example.org, "
            "date of birth 12/04/1937.\n[[chart:line:weight:81362]]\n"
            "[Open](/service-user?id=81362)")
    out = guardrails.check_answer(text, set(), "")
    assert "943" not in out.markdown and "AB123456C" not in out.markdown
    assert "07700" not in out.markdown and "@" not in out.markdown and "1937" not in out.markdown
    assert "[[chart:line:weight:81362]]" in out.markdown and "id=81362" in out.markdown
    assert out.redacted >= 5


def test_values_not_in_the_evidence_are_caught_and_dates_times_steps_are_not() -> None:
    evidence = '{"value": "Weight (kg): 52.4", "count": 186, "total": "1,240"}'
    answer = ("**Agnes weighs 52.4 kg [S1].**\n1. Open the chart\n2. Add\n"
              "Recorded 186 times on 18/11/2026 at 14:30; 1240 notes. BMI 19.7. 3 overdue.")
    out = guardrails.check_answer(answer, {"S1"}, evidence)
    assert out.unsupported == ["19.7"]
    assert out.needs_repair


def test_sub_tasks_run_in_waves_by_dependency() -> None:
    tasks = [Task(id="a", skill="x", goal="g"), Task(id="b", skill="x", goal="g", depends_on=["a"]),
             Task(id="c", skill="x", goal="g"), Task(id="d", skill="x", goal="g", depends_on=["e"]),
             Task(id="e", skill="x", goal="g", depends_on=["d"])]
    order = [[t.id for t in w] for w in waves(tasks)]
    assert order[0] == ["a", "c"] and order[1] == ["b"] and order[2] == ["d", "e"]


def test_questions_are_cleaned() -> None:
    assert guardrails.clean_question("  hi\x00 there\x07 ") == "hi there"
    assert len(guardrails.clean_question("x" * 9000)) == 4000


def test_statistics_skills_and_tools_and_javas_nested_argument_names(base_env: None) -> None:
    from careplan_ai.buddy.orchestrator.tools import _java_args

    skills = all_skills()
    assert skills["statistics"].tools == ("get_stats", "my_development")
    assert skills["staff_statistics"].tools == ("find_staff", "get_stats")
    assert {"get_stats", "find_staff"} <= set(TOOLS)
    args = {"measure": "count", "group_by": ["week"],
            "filters": {"user": "me", "from_date": "01/11/2026", "to_date": None, "item_name": ""}}
    assert _java_args(args) == {"measure": "count", "group_by": ["week"],
                                "filters": {"user": "me", "from": "01/11/2026"}}
