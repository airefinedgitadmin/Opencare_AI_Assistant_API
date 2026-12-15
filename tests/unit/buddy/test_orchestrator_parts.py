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


def test_the_single_agent_gets_each_skills_lookup_guidance(base_env: None) -> None:
    # Prototype check 09/12/2026: for a fall the agent only called how_to - it never saw the
    # care_situation skill's "look up the care plan, assessment and notes".
    from careplan_ai.buddy.orchestrator.skills import guidance
    text = guidance(["find_residents", "assessments", "care_plans", "notes", "how_to"])
    assert "### care_situation - " in text
    assert "the latest related assessment" in text
    assert "Tools: find_residents, assessments, care_plans, notes, how_to" in text
    assert "### my_development" not in text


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
    # OPENCARE-126: find_residents too - a name that is both a resident's and a staff member's.
    # QA 14/12 BUG-19: team_figures for "How is the team doing?".
    assert skills["staff_statistics"].tools == ("find_staff", "find_residents", "get_stats",
                                                "team_figures")
    assert {"get_stats", "find_staff"} <= set(TOOLS)
    args = {"measure": "count", "group_by": ["week"],
            "filters": {"user": "me", "from_date": "01/11/2026", "to_date": None, "item_name": ""}}
    assert _java_args(args) == {"measure": "count", "group_by": ["week"],
                                "filters": {"user": "me", "from": "01/11/2026"}}


def _metrics() -> list:
    from careplan_ai.buddy.orchestrator.schemas import ChartMetric

    return [
        ChartMetric(metric="temp", label="Temperature", types=["line", "bar"], scope="resident"),
        ChartMetric(metric="must_risk", label="MUST risk", types=["pie", "bar"], scope="home"),
        ChartMetric(metric="stats", label="a get_stats result", types=["bar", "pie"],
                    scope="result"),
    ]


CARDS = {"today": "home tasks", "today:<id>": "one resident's tasks", "must:<id>": "MUST",
         "dev:summary": "my figures"}


def test_charts_and_cards_must_be_offered_and_for_ids_the_agents_saw() -> None:
    evidence = '{"resident_id": "81310", "chart_id": "st1"}'
    answer = ("TPR.\n\n[[chart:line:temp:81310]]\n[[chart:pie:temp:81310]]\n"
              "[[chart:line:temp:99999]]\n"
              "[[chart:line:fluid:81310]]\n[[chart:pie:must_risk:home]]\n[[chart:bar:stats:st1]]\n"
              "[[chart:bar:stats:st9]]\n[[must:81310]]\n[[must:55555]]\n[[today]]\n[[dev:summary]]\n"
              "[[made:up]]\n[[howto:notes]]")
    text, dropped = guardrails.check_tokens(answer, _metrics(), CARDS, evidence)
    kept = [line for line in text.splitlines() if line.startswith("[[")]
    assert kept == ["[[chart:line:temp:81310]]", "[[chart:line:temp:81310]]",
                    "[[chart:pie:must_risk:home]]", "[[chart:bar:stats:st1]]", "[[must:81310]]",
                    "[[today]]", "[[dev:summary]]", "[[howto:notes]]"]
    assert dropped == ["chart:line:temp:99999", "chart:line:fluid:81310", "chart:bar:stats:st9",
                       "must:55555", "made:up"]


def test_links_are_kept_only_when_the_evidence_gave_them() -> None:
    record = "/service-user/profile?id=12&fullName=Mr%20Douglas%20Ferguson"
    fluid = "/service-user/observations/fluid-chart?id=12&fullName=Mr%20Douglas%20Ferguson"
    evidence = f'{{"name": "Mr Douglas Ferguson", "link": "{record}", "why_links": ["{fluid}"]}}'
    answer = (f"| Resident | Why |\n|---|---|\n| [Douglas Ferguson]({record}) | "
              f"Overdue: [Fluid Chart]({fluid}); [TPR](/service-user/observations/tpr?id=12) |"
              "\n\nSee [the guide](https://example.com/x). [S1]")
    text, dropped = guardrails.check_tokens(answer, _metrics(), CARDS, evidence)
    assert f"[Douglas Ferguson]({record})" in text
    assert f"[Fluid Chart]({fluid})" in text
    assert "; TPR |" in text and "See the guide." in text and "[S1]" in text
    assert dropped == ["link:/service-user/observations/tpr?id=12", "link:https://example.com/x"]


def test_the_resident_on_screen_is_a_known_id_and_an_untyped_chart_is_kept() -> None:
    text, dropped = guardrails.check_tokens("[[chart:temp:81326]]", _metrics(), CARDS, "{}",
                                            "81326")
    assert text == "[[chart:temp:81326]]" and dropped == []


def test_the_plan_keeps_only_offered_charts_in_a_type_they_have_and_offered_cards() -> None:
    from careplan_ai.buddy.orchestrator.agents import checked_choices
    from careplan_ai.buddy.orchestrator.schemas import ChartChoice, OrchestrateRequest, Plan

    req = OrchestrateRequest.model_validate({
        "request_id": "r1", "user": {"first_name": "Laura", "role": "Carer", "home": "Stobhill"},
        "now": "03/12/2026 10:00", "question": "TPR and MUST for Ankit", "tool_url": "http://oc/tool",
        "chart_metrics": [m.model_dump() for m in _metrics()], "cards": CARDS})
    plan = Plan(understanding="x", scope="open_care", charts=[
        ChartChoice(metric="temp", type="line", resident="Ankit"),
        ChartChoice(metric="temp", type="scatter", resident="Ankit"),
        ChartChoice(metric="fluid", type="bar", resident="Ankit")],
        cards=["must:<id>", "[[today]]", "nothing"])
    out = checked_choices(plan, req)
    assert [(c.metric, c.type) for c in out.charts] == [("temp", "line")]
    assert out.cards == ["must:<id>", "[[today]]"]
