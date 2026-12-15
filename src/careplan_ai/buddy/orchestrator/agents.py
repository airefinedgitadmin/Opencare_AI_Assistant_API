"""The planner, the worker agents and the writer.

Models: the planner and the workers use the fast "reader" model (tool choice and reading); the
writer uses Buddy's own model and streams. Every model call has a time limit.
"""

import asyncio
import json
from collections.abc import Awaitable, Callable
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage

from careplan_ai.agents.base.llm import invoke_structured, invoke_with_tools
from careplan_ai.buddy import agent, prompt_files
from careplan_ai.buddy.agent import estimate_tokens, flatten, labels, read_down
from careplan_ai.buddy.agent_schemas import TOOLS
from careplan_ai.buddy.orchestrator import memory
from careplan_ai.buddy.orchestrator.schemas import (
    Findings,
    GeneralAnswer,
    OrchestrateRequest,
    Plan,
    Report,
    Task,
)
from careplan_ai.buddy.orchestrator.skills import Skill, catalog, tools_for, usable
from careplan_ai.buddy.orchestrator.tools import ToolRunner
from careplan_ai.buddy.prompt import recent_history
from careplan_ai.core.config import get_settings
from careplan_ai.core.logging import get_logger

logger = get_logger(__name__)

PLANNER_PROMPT = "orch_planner_prompt.md"
WORKER_PROMPT = "orch_worker_prompt.md"
WRITER_PROMPT = "orch_writer_prompt.md"
REPORT = Report.__name__

Usage = dict[str, int]


def fill(name: str, values: dict[str, str]) -> str:
    """A prompt file with ${...} filled in one pass (record text is never a placeholder)."""
    template = prompt_files.load(name)
    return prompt_files.PLACEHOLDER.sub(lambda m: values.get(m.group(1), m.group(0)), template)


def base_values(req: OrchestrateRequest) -> dict[str, str]:
    day, _, clock = req.now.partition(" ")
    on_screen = ""
    if req.resident_on_screen and req.resident_on_screen.get("name"):
        r = req.resident_on_screen
        on_screen = f" The resident on screen is {r.get('name')} (id {r.get('id')})."
    return {
        "user_name": req.user.first_name,
        "role": req.user.role,
        "home": req.user.home,
        "today": day,
        "now": clock,
        "year": day[-4:],
        "screen": req.screen or "Open Care",
        "on_screen": on_screen,
        "question": req.question,
        "memory": memory.as_text(req.memory),
    }


def history(req: OrchestrateRequest) -> list[BaseMessage]:
    return [
        HumanMessage(content=t.text) if t.role == "user" else AIMessage(content=t.text)
        for t in recent_history(req.history)
    ]


def add_usage(usage: Usage, message: Any) -> None:
    meta = getattr(message, "usage_metadata", None) or {}
    usage["input_tokens"] = usage.get("input_tokens", 0) + int(meta.get("input_tokens", 0))
    usage["output_tokens"] = usage.get("output_tokens", 0) + int(meta.get("output_tokens", 0))


# --- planner ------------------------------------------------------------------------------------


def fallback_plan(req: OrchestrateRequest) -> Plan:
    """When planning fails: the resident on screen's overview, else general knowledge."""
    skills = usable(req.tools)
    if req.resident_on_screen and "resident_overview" in skills:
        task = Task(id="t1", skill="resident_overview", goal=req.question,
                    resident=str(req.resident_on_screen.get("name") or ""))
    else:
        task = Task(id="t1", skill="general_knowledge", goal=req.question)
    return Plan(understanding=req.question, scope="mixed", tasks=[task])


def metric_lines(req: OrchestrateRequest) -> str:
    """CHART METRICS as the planner and the writer see them (the list Java sends)."""
    return agent.metric_lines(req.chart_metrics)


def card_lines(req: OrchestrateRequest) -> str:
    return agent.card_lines(req.cards)


def checked_choices(plan: Plan, req: OrchestrateRequest) -> Plan:
    """Guardrail on the plan: only charts Open Care offers, in a type that metric has, and only
    the cards it offers."""
    metrics = {m.metric: m for m in req.chart_metrics}
    charts = []
    for c in plan.charts:
        m = metrics.get(c.metric)
        if m is None:
            continue
        if m.types and c.type not in m.types:
            c.type = m.types[0]
        if c not in charts:
            charts.append(c)
    plan.charts = charts
    kinds = {k.split(":")[0] for k in req.cards}
    plan.cards = list(dict.fromkeys(c for c in plan.cards if c.strip("[] ").split(":")[0] in kinds))
    return plan


async def make_plan(req: OrchestrateRequest) -> Plan:
    settings = get_settings()
    values = {**base_values(req), "skills": catalog(req.tools),
              "max_tasks": str(settings.buddy_orch_max_tasks),
              "chart_metrics": metric_lines(req), "cards": card_lines(req)}
    messages: list[BaseMessage] = [
        SystemMessage(content=fill(PLANNER_PROMPT, values)),
        *history(req),
        HumanMessage(content=req.question),
    ]
    plan = await invoke_structured("reader", Plan, messages)
    known = usable(req.tools)
    tasks: list[Task] = []
    for t in plan.tasks:
        if t.skill in known and len(tasks) < settings.buddy_orch_max_tasks:
            tasks.append(t)
    ids = {t.id for t in tasks}
    for t in tasks:
        t.depends_on = [d for d in t.depends_on if d in ids and d != t.id]
    plan.tasks = tasks
    if not tasks and plan.scope not in ("chit_chat",):
        return fallback_plan(req)
    return checked_choices(plan, req)


# --- workers ------------------------------------------------------------------------------------


Emit = Callable[[str, str, str], None]  # (step id, state, text)


async def run_worker(
    task: Task,
    skill: Skill,
    req: OrchestrateRequest,
    runner: ToolRunner,
    earlier: list[Findings],
    usage: Usage,
    emit: Emit | None = None,
    invoke: Callable[..., Awaitable[AIMessage]] | None = None,
) -> tuple[Findings, list[dict[str, Any]]]:
    """One sub-task: the worker calls its skill's tools until it reports. Returns its findings
    (facts whose labels a tool really returned) and the evidence it gathered."""
    settings = get_settings()
    if not skill.tools:
        return await _general(task, skill, req, usage), []
    names = tools_for(skill, req.tools)
    tool_classes = [TOOLS[n] for n in names] + [Report]
    by_class = {TOOLS[n].__name__: n for n in names}
    earlier_text = ""
    if earlier:
        facts = [f for e in earlier for f in e.facts]
        earlier_text = "\nFOUND BY EARLIER SUB-TASKS:\n" + json.dumps(facts, ensure_ascii=False)
    values = {
        **base_values(req),
        "skill": skill.name,
        "goal": task.goal,
        "resident": f" (resident: {task.resident})" if task.resident else "",
        "instructions": skill.instructions,
        "earlier": earlier_text,
    }
    messages: list[BaseMessage] = [
        SystemMessage(content=fill(WORKER_PROMPT, values)),
        HumanMessage(content=task.goal),
    ]
    evidence: list[dict[str, Any]] = []
    report: Report | None = None
    for step in range(settings.buddy_orch_worker_steps):
        last = step == settings.buddy_orch_worker_steps - 1
        call_model = invoke or invoke_with_tools
        reply = await call_model("reader", messages, tool_classes, force=REPORT if last else None)
        add_usage(usage, reply)
        messages.append(reply)
        calls = list(reply.tool_calls)
        runs = [c for c in calls if c["name"] in by_class][: settings.buddy_orch_calls_per_step]
        # A look-up already made for this question (or past the document limit) is answered
        # from the first one and not shown again as a step.
        fresh = getattr(runner, "fresh", None)
        new = [
            fresh(by_class[c["name"]], dict(c.get("args") or {})) if fresh else True
            for c in runs
        ]
        results = await asyncio.gather(*(
            runner.run(by_class[c["name"]], dict(c.get("args") or {})) for c in runs
        ))
        answered: set[str] = set()
        for i, (call, result) in enumerate(zip(runs, results, strict=True)):
            name = by_class[call["name"]]
            if emit and new[i]:
                emit(f"{task.id}-{step}-{i}", "done" if result.get("ok") else "failed",
                     _did(name, call.get("args") or {}, result))
            entries = flatten([{"name": name, "args": call.get("args"), "result": result}],
                              settings.buddy_agent_item_chars)
            if estimate_tokens(entries) > settings.buddy_agent_chunk_tokens:
                entries = await read_down(task.goal, entries)
            evidence.extend(entries)  # repeats too: this worker's facts cite them (run dedupes)
            messages.append(ToolMessage(content=json.dumps(entries, ensure_ascii=False,
                                                           default=str),
                                        tool_call_id=call["id"]))
            answered.add(call["id"])
        for call in calls:
            if call["name"] == REPORT:
                report = Report.model_validate(call.get("args") or {})
            if call["id"] not in answered and call["name"] != REPORT:
                messages.append(ToolMessage(content='{"skipped": "too many calls at once"}',
                                            tool_call_id=call["id"]))
        if report is not None:
            break
    known = {label for e in evidence for label in labels(e)}
    facts = []
    for f in (report.facts if report else []):
        refs = [r for r in f.refs if r in known]
        if refs:
            facts.append({"refs": refs, "fact": f.fact, "task": task.id})
    gaps = list(report.gaps) if report else ["The agent did not finish this part in time."]
    return Findings(facts=facts, gaps=gaps), evidence


async def _general(task: Task, skill: Skill, req: OrchestrateRequest, _usage: Usage) -> Findings:
    messages: list[BaseMessage] = [
        SystemMessage(content=(
            "You are a knowledgeable assistant for care home staff in the UK. "
            + skill.instructions
        )),
        HumanMessage(content=f"Question: {req.question}\n\nYour part: {task.goal}"),
    ]
    answer = await invoke_structured("primary", GeneralAnswer, messages)
    text = answer.text if answer.confident else answer.text + "\n(Not certain - check locally.)"
    return Findings(general=text)


_WHAT = {
    "find_residents": "Found the residents",
    "resident_profile": "Read the profile",
    "notes": "Read the notes",
    "notes_summary": "Counted the notes",
    "chart_entries": "Read the chart entries",
    "chart_summary": "Worked out the chart figures",
    "assessments": "Read the latest assessments",
    "assessment_history": "Read the assessment history",
    "care_plans": "Read the care plans",
    "tasks_and_traffic_lights": "Read today's tasks and traffic lights",
    "home_documents": "Searched the home's documents",
    "my_development": "Read your figures",
    "how_to": "Found the Open Care guide",
    "get_stats": "Worked out the figures",
    "find_staff": "Looked up the staff member",
    "team_figures": "Worked out the team's figures",
}


def _did(name: str, args: dict[str, Any], result: dict[str, Any]) -> str:
    what = _WHAT.get(name, name.replace("_", " ").capitalize())
    who = args.get("resident")
    text = f"{what}{' for ' + str(who) if who else ''}"
    if not result.get("ok"):
        return f"{text}: {str(result.get('error', 'failed'))[:80]}"
    items = result.get("items")
    return f"{text} - {len(items):,} found" if isinstance(items, list) else text


# --- writer -------------------------------------------------------------------------------------


def writer_messages(
    req: OrchestrateRequest,
    plan: Plan,
    evidence: list[dict[str, Any]],
    findings: list[Findings],
) -> list[BaseMessage]:
    facts = [f for x in findings for f in x.facts]
    gaps = [g for x in findings for g in x.gaps]
    general = "\n\n".join(x.general for x in findings if x.general) or "(none)"
    payload: dict[str, Any] = {"records": evidence, "facts_found": facts, "gaps": gaps}
    charts = "; ".join(
        f"{c.type} {c.metric}" + (f" for {c.resident}" if c.resident else "") for c in plan.charts
    ) or "none"
    values = {
        **base_values(req),
        "understanding": plan.understanding,
        "scope": plan.scope,
        "outline": plan.answer_outline or "a short direct answer",
        "chart_metrics": metric_lines(req),
        "cards": card_lines(req),
        "planned_charts": charts,
        "planned_cards": ", ".join(f"[[{c.strip('[] ')}]]" for c in plan.cards) or "none",
        "open_care_guide": prompt_files.load("open_care_guide.md"),
        "general": general,
        "evidence": json.dumps(payload, ensure_ascii=False, default=str),
    }
    return [
        SystemMessage(content=fill(WRITER_PROMPT, values)),
        *history(req),
        HumanMessage(content=req.question),
    ]


async def invoke_writer_once(messages: list[BaseMessage]) -> BaseMessage:
    """Buddy's model, not streamed (the repair pass)."""
    from careplan_ai.buddy import service as buddy_service

    return await buddy_service.get_buddy_model().ainvoke(messages)


def repair_messages(
    messages: list[BaseMessage], draft: str, unsupported: list[str]
) -> list[BaseMessage]:
    return [
        *messages,
        AIMessage(content=draft),
        HumanMessage(content=(
            "These values in your answer are not in the EVIDENCE, the question or the general "
            f"information: {', '.join(unsupported)}. Rewrite the whole answer with each one "
            "corrected from the EVIDENCE, or removed if the EVIDENCE does not give it. Keep "
            "everything else, the format and the labels."
        )),
    ]
