"""One question, end to end, as Server-Sent Events for Java to relay to the chat.

Events: `step` {id, state, text} - what the agents are doing (shown live); `token` {t} - the
answer as it is written; `done` {answer_markdown, ...} - the final, checked answer (the chat
shows this one: it may differ from the streamed text when the guardrails corrected it);
`error` {error} - when it could not be answered. A comment line keeps the connection open while
the agents work.
"""

import asyncio
import json
import time
from collections.abc import AsyncIterator
from typing import Any

from careplan_ai.buddy.agent import estimate_tokens, labels, read_down
from careplan_ai.buddy.orchestrator import agents, guardrails
from careplan_ai.buddy.orchestrator.schemas import Findings, OrchestrateRequest, Plan, Task
from careplan_ai.buddy.orchestrator.skills import usable
from careplan_ai.buddy.orchestrator.tools import OpenCareTools, ToolRunner
from careplan_ai.buddy.service import _text
from careplan_ai.buddy.streaming import AI_UNAVAILABLE, gated_tokens, sse
from careplan_ai.core.config import get_settings
from careplan_ai.core.logging import get_logger

logger = get_logger(__name__)

_KEEPALIVE = ": working\n\n"
_DONE = object()

SKILL_WORDS = {
    "resident_overview": "Looking at the resident's records",
    "observations": "Reading the observation charts",
    "assessments": "Reading the assessments",
    "care_plans": "Reading the care plans",
    "notes": "Reading the notes",
    "tasks_today": "Checking today's tasks",
    "my_development": "Working out your figures",
    "home_policies": "Searching the home's procedures",
    "portal_how_to": "Finding the Open Care guide",
    "care_situation": "Checking the records for this situation",
    "general_knowledge": "Answering from general knowledge",
    "statistics": "Working out the figures",
    "staff_statistics": "Working out the staff figures",
}


def _step(step_id: str, state: str, text: str) -> str:
    return sse("step", {"id": step_id, "state": state, "text": text})


def waves(tasks: list[Task]) -> list[list[Task]]:
    """Tasks in the order they can run: each wave's tasks run at the same time; a task runs
    after the tasks it depends on. A dependency cycle is broken by running the rest together."""
    left = list(tasks)
    done: set[str] = set()
    out: list[list[Task]] = []
    while left:
        ready = [t for t in left if all(d in done for d in t.depends_on)] or list(left)
        out.append(ready)
        done.update(t.id for t in ready)
        left = [t for t in left if t.id not in done]
    return out


async def gather(
    req: OrchestrateRequest,
    plan: Plan,
    runner: ToolRunner,
    usage: agents.Usage,
    queue: "asyncio.Queue[Any]",
) -> tuple[list[dict[str, Any]], list[Findings]]:
    """Runs the plan's sub-tasks - in parallel, wave by wave - and returns all the evidence and
    findings. A failed sub-task becomes a gap, never the end of the answer."""
    settings = get_settings()
    skills = usable(req.tools)
    gate = asyncio.Semaphore(settings.buddy_orch_parallel)
    evidence: list[dict[str, Any]] = []
    findings: dict[str, Findings] = {}

    def emit(step_id: str, state: str, text: str) -> None:
        queue.put_nowait(_step(step_id, state, text))

    async def one(task: Task) -> None:
        skill = skills[task.skill]
        word = SKILL_WORDS.get(skill.name, skill.name.replace("_", " ").capitalize())
        who = f" - {task.resident}" if task.resident else ""
        emit(task.id, "running", f"{word}{who}")
        earlier = [findings[d] for d in task.depends_on if d in findings]
        async with gate:
            try:
                found, gathered = await agents.run_worker(task, skill, req, runner, earlier,
                                                          usage, emit)
            except Exception as exc:  # noqa: BLE001 - one part failing never ends the answer
                logger.warning("buddy_orch_worker_failed", request_id=req.request_id,
                               skill=skill.name, error=type(exc).__name__)
                found, gathered = Findings(gaps=[f"Could not finish: {task.goal}"]), []
        findings[task.id] = found
        evidence.extend(gathered)
        emit(task.id, "done", f"{word}{who}: {_summary(found)}")

    for wave in waves(plan.tasks):
        await asyncio.gather(*(one(t) for t in wave))
    return evidence, [findings[t.id] for t in plan.tasks if t.id in findings]


def _summary(found: Findings) -> str:
    if found.general:
        return "done"
    n = len(found.facts)
    return f"{n} fact{'s' if n != 1 else ''} found" if n or not found.gaps else "nothing found"


def _dedupe(evidence: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    out = []
    for e in evidence:
        key = json.dumps(e, sort_keys=True, default=str)
        if key not in seen:
            seen.add(key)
            out.append(e)
    return out


async def orchestrate(req: OrchestrateRequest, runner: ToolRunner) -> AsyncIterator[str]:
    """The whole question as SSE text."""
    settings = get_settings()
    started = time.monotonic()
    usage: agents.Usage = {}
    queue: asyncio.Queue[Any] = asyncio.Queue()
    req.question = guardrails.clean_question(req.question)

    async def work() -> tuple[Plan, list[dict[str, Any]], list[Findings]]:
        queue.put_nowait(_step("plan", "running", "Understanding the question"))
        try:
            plan = await asyncio.wait_for(agents.make_plan(req), timeout=40)
        except Exception as exc:  # noqa: BLE001 - plan failed: a simple plan instead
            logger.warning("buddy_orch_plan_failed", request_id=req.request_id,
                           error=type(exc).__name__)
            plan = agents.fallback_plan(req)
        n = len(plan.tasks)
        queue.put_nowait(_step("plan", "done", f"Planned {n} part{'s' if n != 1 else ''}: "
                               + (plan.understanding[:120] or req.question[:120])))
        evidence, findings = await gather(req, plan, runner, usage, queue)
        return plan, evidence, findings

    job = asyncio.ensure_future(asyncio.wait_for(work(), settings.buddy_orch_gather_seconds))
    while True:
        getter = asyncio.ensure_future(queue.get())
        finished, _ = await asyncio.wait({getter, job}, timeout=10,
                                         return_when=asyncio.FIRST_COMPLETED)
        if getter in finished:
            yield getter.result()
            continue
        getter.cancel()
        if job in finished:
            while not queue.empty():
                yield queue.get_nowait()
            break
        yield _KEEPALIVE
    try:
        plan, evidence, findings = job.result()
    except Exception as exc:  # noqa: BLE001
        logger.warning("buddy_orch_gather_failed", request_id=req.request_id,
                       error=type(exc).__name__)
        yield sse("error", AI_UNAVAILABLE)
        return

    evidence = _dedupe(evidence)
    if estimate_tokens(evidence) > settings.buddy_agent_evidence_tokens:
        yield _step("compact", "running", "Putting together what was found")
        evidence = await read_down(req.question, evidence)
        yield _step("compact", "done", "Put together what was found")

    yield _step("write", "running", "Writing the answer")
    messages = agents.writer_messages(req, plan, evidence, findings)
    full: list[str] = []
    write_usage: dict[str, int] = {}
    # stream_tokens measures its limit from `started`: give the writer its own window.
    window_start = (
        time.monotonic() + settings.buddy_orch_write_seconds - settings.buddy_timeout_seconds
    )
    try:
        async for text in gated_tokens(messages, req.request_id, window_start, write_usage, full):
            yield sse("token", {"t": text})
    except Exception as exc:  # noqa: BLE001
        logger.warning("buddy_orch_write_failed", request_id=req.request_id,
                       error=type(exc).__name__, streamed=bool(full))
        yield sse("error", AI_UNAVAILABLE)
        return
    for key, value in write_usage.items():
        usage[key] = usage.get(key, 0) + value

    draft = "".join(full).strip()
    known = {label for e in evidence for label in labels(e)}
    general = "\n".join(f.general for f in findings if f.general)
    evidence_text = json.dumps(evidence, ensure_ascii=False, default=str)
    sources_text = evidence_text + req.question + general
    on_screen = str(req.resident_on_screen.get("id")) if req.resident_on_screen else None

    def tokens_checked(text: str) -> tuple[str, list[str]]:
        return guardrails.check_tokens(text, req.chart_metrics, req.cards, evidence_text, on_screen)

    draft, dropped_tokens = tokens_checked(draft)
    checked = guardrails.check_answer(draft, known, sources_text)
    repaired = False
    if checked.needs_repair:
        yield _step("check", "running", "Checking every value against the records")
        try:
            fixed = await asyncio.wait_for(
                agents.invoke_writer_once(
                    agents.repair_messages(messages, draft, checked.unsupported)
                ),
                timeout=settings.buddy_orch_write_seconds,
            )
            fixed_text, more = tokens_checked(_text(fixed))
            dropped_tokens += more
            again = guardrails.check_answer(fixed_text, known, sources_text)
            agents.add_usage(usage, fixed)
            checked, repaired = again, True
        except Exception as exc:  # noqa: BLE001 - keep the checked draft
            logger.warning("buddy_orch_repair_failed", request_id=req.request_id,
                           error=type(exc).__name__)
        yield _step("check", "done", "Checked every value against the records")
    answer = checked.markdown
    care_line_dropped = False
    if not guardrails.care_line_allowed(plan.scope, [t.skill for t in plan.tasks]):
        answer, care_line_dropped = guardrails.drop_care_line(
            answer, settings.buddy_orch_care_only_phrase
        )
    yield _step("write", "done", "Wrote the answer")
    yield sse("done", {
        "answer_markdown": answer,
        "scope": plan.scope,
        "plan": [t.model_dump() for t in plan.tasks],
        "tools_called": getattr(runner, "calls", []),
        "charts": [c.model_dump() for c in plan.charts],
        "guard": {"dropped_labels": checked.dropped_labels, "redacted": checked.redacted,
                  "dropped_tokens": dropped_tokens,
                  "unsupported": checked.unsupported, "repaired": repaired,
                  "care_line_dropped": care_line_dropped},
        "model": get_settings().buddy_model_id,
        "input_tokens": usage.get("input_tokens", 0),
        "output_tokens": usage.get("output_tokens", 0),
        "latency_ms": int((time.monotonic() - started) * 1000),
    })


def tools_for_request(req: OrchestrateRequest, token: str) -> OpenCareTools:
    return OpenCareTools(req.tool_url, token, req.request_id)
