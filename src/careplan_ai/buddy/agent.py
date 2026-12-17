"""The agentic Open Care Buddy: one step of the loop Java runs (/buddy/agent/step).

Each step:
1. Fold the previous step's tool results into the evidence. Records keep their labels (S1 ...).
   Context engineering, not prompt stuffing: when the new records are large they are read in
   parallel chunks by a fast reader model that keeps only the records that help, each as one
   fact with its label; when all the evidence grows past its budget it is read down the same way.
2. Plan (fast model, tool calling): break the question into parts and ask for the tools that
   answer them, several at once - or say the evidence is enough.
3. Answer (Buddy's model) from the evidence only, citing every fact with its label. Java turns
   the labels into the answer's sources and drops any label no tool returned.

Nothing from the records is logged: only the request id, step, tool names, counts and timings.
"""

import asyncio
import json
import time
from collections.abc import AsyncIterator, Callable
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from careplan_ai.agents.base.llm import invoke_structured, invoke_with_tools, model_for_role
from careplan_ai.buddy import companions, prompt_files, self_check
from careplan_ai.buddy.agent_schemas import (
    ARG_NAMES,
    READY,
    TOOL_BY_CLASS,
    TOOLS,
    AgentCall,
    AgentStepRequest,
    AgentStepResponse,
    ReadyToAnswer,
    Relevant,
)
from careplan_ai.buddy.orchestrator import guardrails, skills
from careplan_ai.buddy.prompt import recent_history, split_answer
from careplan_ai.buddy.service import BuddyAiUnavailable, _invoke, _text
from careplan_ai.buddy.streaming import gated_tokens, sse, unavailable
from careplan_ai.core.config import get_settings
from careplan_ai.core.logging import get_logger

logger = get_logger(__name__)

PLAN_PROMPT = "agent_plan_prompt.md"
ANSWER_PROMPT = "agent_answer_prompt.md"
READER_PROMPT = "agent_reader_prompt.md"

# The fields that say which record a fact comes from, kept when a record is read down to a fact.
# resident_id too (17/12/2026): without it a fact read from a resident's records lost who it was
# about, and no chart could be added for them.
_IDENTIFYING = (
    "ref", "resident_id", "resident", "when", "date", "type", "chart", "name", "pathway", "title",
)
# Progress words per tool, for the line the chat shows while Buddy works.
_PROGRESS = {
    "find_residents": "residents",
    "resident_profile": "profile",
    "notes": "notes",
    "chart_entries": "charts",
    "assessments": "assessments",
    "care_plans": "care plans",
    "tasks_and_traffic_lights": "tasks",
    "home_documents": "home documents",
    "my_development": "your records",
    "chart_summary": "chart figures",
    "notes_summary": "note counts",
    "assessment_history": "assessment history",
    "how_to": "Open Care guides",
    "get_stats": "figures",
    "find_staff": "staff",
}


def estimate_tokens(value: Any) -> int:
    return len(json.dumps(value, ensure_ascii=False, default=str)) // 4


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=1, default=str) if value else "(none)"


def _fill(name: str, values: dict[str, str]) -> str:
    """A prompt file with ${...} filled in one pass (record text is never a placeholder)."""
    template = prompt_files.load(name)
    return prompt_files.PLACEHOLDER.sub(lambda m: values.get(m.group(1), m.group(0)), template)


def _base_values(request: AgentStepRequest) -> dict[str, str]:
    day, _, clock = request.now.partition(" ")
    return {
        "user_name": request.user.first_name,
        "role": request.user.role,
        "home": request.user.home,
        "today": day,
        "now": clock,
        "year": day[-4:],
        "screen": request.screen or "Open Care",
        "question": request.question,
    }


def _history(request: AgentStepRequest) -> list[BaseMessage]:
    return [
        HumanMessage(content=t.text) if t.role == "user" else AIMessage(content=t.text)
        for t in recent_history(request.history)
    ]


# --- 1. evidence ---------------------------------------------------------------------------------


def _trim(item: Any, chars: int) -> Any:
    """Long text cut at every level - inside lists and nested records too, not just the top."""
    if isinstance(item, str):
        return item[:chars].rstrip() + " …" if len(item) > chars else item
    if isinstance(item, dict):
        return {key: _trim(value, chars) for key, value in item.items()}
    if isinstance(item, list):
        return [_trim(value, chars) for value in item]
    return item


def cap_record(item: dict[str, Any], tokens: int) -> dict[str, Any]:
    """One record no bigger than `tokens`: its identifying fields kept, the rest cut to its start.
    17/12/2026: one resident record of ~318,000 tokens went to the reader whole, over the model's
    272,000 limit; every read of it was refused and the question failed after minutes of retries."""
    if estimate_tokens(item) <= tokens:
        return item
    kept = {k: item[k] for k in _IDENTIFYING if k in item}
    rest = {k: v for k, v in item.items() if k not in kept}
    room = max(200, tokens * 4 - len(json.dumps(kept, ensure_ascii=False, default=str)))
    text = json.dumps(rest, ensure_ascii=False, default=str)
    logger.info("buddy_agent_record_cut", ref=item.get("ref"), tokens=estimate_tokens(item))
    return {
        **kept,
        "content": text[:room].rstrip() + " …",
        "cut": "record too long, only the start is shown",
    }


def flatten(new_results: list[dict[str, Any]], item_chars: int) -> list[dict[str, Any]]:
    """Tool results -> evidence entries: each record as it came (long text cut), and a line for
    an error, nothing found or records not returned - so the planner knows what was tried."""
    out: list[dict[str, Any]] = []
    for r in new_results:
        name, args = r.get("name"), r.get("args") or {}
        result = r.get("result") or {}
        if not result.get("ok", False):
            out.append({"tool": name, "args": args, "error": result.get("error", "failed")})
            continue
        items = result.get("items") or []
        if not items:
            out.append({"tool": name, "args": args, "found": 0, "note": result.get("note")})
            continue
        record_tokens = get_settings().buddy_agent_record_tokens
        out.extend(cap_record(_trim(dict(item), item_chars), record_tokens)
                   for item in items if isinstance(item, dict))
        if result.get("more_not_returned"):
            more = result["more_not_returned"]
            out.append({"tool": name, "args": args, "more_not_returned": more})
    return out


def _chunks(entries: list[dict[str, Any]], tokens: int) -> list[list[dict[str, Any]]]:
    chunks: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    size = 0
    for entry in entries:
        n = estimate_tokens(entry)
        if current and size + n > tokens:
            chunks.append(current)
            current, size = [], 0
        current.append(entry)
        size += n
    if current:
        chunks.append(current)
    return chunks


Progress = Callable[[str], None] | None

# Levels of combining at most, after the first read (each about halves what is kept).
_MAX_COMBINE_LEVELS = 4


def labels(entry: dict[str, Any]) -> list[str]:
    """A record's label, or the labels of a fact read from several records."""
    refs = entry.get("refs")
    if isinstance(refs, list):
        return [str(r) for r in refs]
    return [str(entry["ref"])] if entry.get("ref") else []


async def _read_chunks(
    question: str,
    chunks: list[list[dict[str, Any]]],
    instruction: str,
    on_progress: Progress,
    doing: str,
    failed: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Each chunk read in parallel by the fast reader model into facts with the labels they come
    from. A label the reader didn't get is dropped; a chunk whose read fails is kept whole - put in
    `failed` when given (so it is not read again), otherwise returned with the facts."""
    settings = get_settings()
    gate = asyncio.Semaphore(settings.buddy_agent_reader_concurrency)
    done = 0
    unread = failed if failed is not None else []

    async def read(chunk: list[dict[str, Any]]) -> list[dict[str, Any]]:
        nonlocal done
        messages: list[BaseMessage] = [
            SystemMessage(
                content=_fill(READER_PROMPT, {"question": question, "records": _json(chunk)})
            ),
            HumanMessage(content=instruction),
        ]
        async with gate:
            try:
                picked = await invoke_structured("reader", Relevant, messages)
            except Exception:  # noqa: BLE001 - a failed read keeps its records
                logger.warning("buddy_agent_read_failed", records=len(chunk))
                unread.extend(chunk)
                return []
            finally:
                done += 1
                if on_progress and len(chunks) > 1:
                    on_progress(f"{doing}, part {done} of {len(chunks)}")
        by_label = {r: e for e in chunk for r in labels(e)}
        out: list[dict[str, Any]] = []
        for fact in picked.facts:
            refs = [r for r in fact.refs if r in by_label]
            if not refs:
                continue
            entry: dict[str, Any] = {"refs": refs, "fact": fact.fact}
            if len(refs) == 1:
                source = by_label[refs[0]]
                entry.update({k: source[k] for k in _IDENTIFYING if k in source and k != "ref"})
            out.append(entry)
        return out

    results = await asyncio.gather(*(read(c) for c in chunks))
    facts = [e for result in results for e in result]
    return facts if failed is not None else facts + unread


async def read_down(
    question: str, entries: list[dict[str, Any]], on_progress: Progress = None
) -> list[dict[str, Any]]:
    """Context engineering for any number of records - nothing is cut off:
    map - every record is read, in parallel chunks in time order, into the facts that help answer,
    each with the labels it comes from;
    reduce - while those facts are still more than the evidence budget, they are combined again,
    level by level, keeping every label.
    Lines without a label (errors, nothing found, coverage) are kept as they are."""
    settings = get_settings()
    labelled = [cap_record(e, settings.buddy_agent_record_tokens) for e in entries if labels(e)]
    others = [e for e in entries if not labels(e)]
    if not labelled:
        return entries
    # Records a read failed on are kept as they are and not read again at each combining level.
    unread: list[dict[str, Any]] = []
    facts = await _read_chunks(
        question,
        _chunks(labelled, settings.buddy_agent_chunk_tokens),
        "Pick the records that help answer the question.",
        on_progress,
        f"Reading {len(labelled):,} records",
        unread,
    )
    level = 0
    while (
        estimate_tokens(facts) > settings.buddy_agent_evidence_tokens
        and level < _MAX_COMBINE_LEVELS
        and len(facts) > 1
    ):
        level += 1
        facts = await _read_chunks(
            question,
            _chunks(facts, settings.buddy_agent_chunk_tokens),
            "Combine these facts into fewer, keeping every detail that matters and every label.",
            on_progress,
            "Putting together what was found",
            unread,
        )
    return others + facts + unread


async def fold(request: AgentStepRequest, on_progress: Progress = None) -> list[dict[str, Any]]:
    settings = get_settings()
    new = flatten(request.new_results, settings.buddy_agent_item_chars)
    if estimate_tokens(new) > settings.buddy_agent_chunk_tokens:
        new = await read_down(request.question, new, on_progress)
    evidence = list(request.evidence) + new
    if estimate_tokens(evidence) > settings.buddy_agent_evidence_tokens:
        evidence = await read_down(request.question, evidence, on_progress)
    return evidence


# --- 2. plan -------------------------------------------------------------------------------------


def progress_line(calls: list[AgentCall]) -> str:
    """ "Reading Agnes McPhail's notes and charts" - for the chat while Buddy works."""
    words: list[str] = []
    for call in calls:
        word = _PROGRESS.get(call.name, call.name)
        if word not in words:
            words.append(word)
    whose = {str(c.args.get("resident")) for c in calls if c.args.get("resident")}
    owner = f"{next(iter(whose))}'s " if len(whose) == 1 else ""
    listed = words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]
    return f"Reading {owner}{listed}" if words else ""


def _call_key(name: Any, args: Any) -> str:
    """A tool call as one comparable value: its name and arguments, key order ignored."""
    return json.dumps([name, args or {}], sort_keys=True, ensure_ascii=False, default=str)


async def plan(request: AgentStepRequest, evidence: list[dict[str, Any]]) -> list[AgentCall]:
    """The tool calls for this step; none when the evidence is enough."""
    settings = get_settings()
    offered = [TOOLS[name] for name in request.tools if name in TOOLS] or list(TOOLS.values())
    values = {
        **_base_values(request),
        "calls_made": _json(request.calls_made),
        "evidence": _json(evidence),
        "skills": skills.guidance(request.tools or list(TOOLS)),
    }
    messages: list[BaseMessage] = [
        SystemMessage(content=_fill(PLAN_PROMPT, values)),
        *_history(request),
        HumanMessage(content=request.question),
    ]
    ai = await invoke_with_tools("reader", messages, [*offered, ReadyToAnswer])
    calls: list[AgentCall] = []
    # Rule 7 of the plan prompt, kept in code: a call already made with the same arguments returns
    # the same records, so it is never made again (09/12/2026: "Who needs my attention?" read every
    # resident's tasks four times). With nothing new to read, the next step answers.
    made = {_call_key(c.get("name"), c.get("args")) for c in request.calls_made}
    for i, tool_call in enumerate(ai.tool_calls):
        if tool_call["name"] == READY:
            continue
        name = TOOL_BY_CLASS.get(tool_call["name"])
        if name is None:
            continue
        raw = tool_call.get("args") or {}
        args = {ARG_NAMES.get(k, k): v for k, v in raw.items() if v is not None}
        key = _call_key(name, args)
        if key in made:
            continue
        made.add(key)
        call_id = tool_call.get("id") or f"c{request.step}-{i}"
        calls.append(AgentCall(id=call_id, name=name, args=args))
    return calls[: settings.buddy_agent_max_calls]


# --- 3. answer -----------------------------------------------------------------------------------


def metric_lines(metrics: list[Any]) -> str:
    """CHART METRICS as the AI sees them (the list Java sends)."""
    return "\n".join(
        f"- {m.metric} ({m.label or m.metric}; {m.scope}): {', '.join(m.types)}" for m in metrics
    ) or "(none - no charts)"


def card_lines(cards: dict[str, str]) -> str:
    return "; ".join(f"[[{k}]] = {v}" for k, v in cards.items()) or "(none)"


def checked_tokens(request: AgentStepRequest, text: str, evidence: list[dict[str, Any]]) -> str:
    """Guardrail: only charts and cards Open Care offers, for ids the tools really returned - after
    the boxes and charts an answer about one resident always shows when the evidence has them."""
    if get_settings().buddy_agent_companions:
        try:
            text = companions.with_companions(text, request.chart_metrics, request.cards, evidence)
        except Exception as exc:  # never lose the answer over an extra box
            logger.warning("buddy_agent_companions_failed", request_id=request.request_id,
                           error_type=type(exc).__name__)
    checked, dropped = guardrails.check_tokens(text, request.chart_metrics, request.cards,
                                               _json(evidence))
    if dropped:
        logger.info("buddy_agent_tokens_dropped", request_id=request.request_id, dropped=dropped)
    return checked


def answer_messages(request: AgentStepRequest, evidence: list[dict[str, Any]]) -> list[BaseMessage]:
    values = {
        **_base_values(request),
        "evidence": _json(evidence),
        "open_care_guide": prompt_files.load(prompt_files.OPEN_CARE_GUIDE),
        "chart_metrics": metric_lines(request.chart_metrics),
        "cards": card_lines(request.cards),
    }
    return [
        SystemMessage(content=_fill(ANSWER_PROMPT, values)),
        *_history(request),
        HumanMessage(content=request.question),
    ]


async def write_answer(
    request: AgentStepRequest, evidence: list[dict[str, Any]], started: float
) -> AIMessage:
    """The answer, within what is left of the step's time (CAREPLAN_AI_BUDDY_TIMEOUT_SECONDS from
    the step's start), so a step that read records first still ends before Java stops waiting."""
    result = await _invoke(answer_messages(request, evidence), request.request_id, started)
    return result if isinstance(result, AIMessage) else AIMessage(content=_text(result))


def _usage(message: AIMessage) -> tuple[int, int]:
    usage = getattr(message, "usage_metadata", None) or {}
    return int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0))


async def step(request: AgentStepRequest) -> AgentStepResponse:
    settings = get_settings()
    started = time.monotonic()
    try:
        evidence = await asyncio.wait_for(fold(request), timeout=settings.buddy_agent_step_seconds)
        calls: list[AgentCall] = []
        if not request.must_answer:
            left = settings.buddy_agent_step_seconds - (time.monotonic() - started)
            calls = await asyncio.wait_for(plan(request, evidence), timeout=max(left, 1.0))
        if calls:
            logger.info(
                "buddy_agent_tools",
                request_id=request.request_id,
                step=request.step,
                tools=[c.name for c in calls],
                evidence=len(evidence),
            )
            return AgentStepResponse(
                action="tools",
                calls=calls,
                progress=progress_line(calls),
                evidence=evidence,
                model=model_for_role("reader")[1],
                latency_ms=int((time.monotonic() - started) * 1000),
            )
        message = await write_answer(request, evidence, started)
    except Exception as exc:
        logger.error(
            "buddy_agent_step_failed",
            request_id=request.request_id,
            step=request.step,
            error_type=type(exc).__name__,
        )
        raise BuddyAiUnavailable(str(exc)) from exc
    text, _ = split_answer(_text(message))
    text = await self_check.checked(text, request.request_id)
    text = checked_tokens(request, text, evidence)
    tokens_in, tokens_out = _usage(message)
    logger.info(
        "buddy_agent_answer",
        request_id=request.request_id,
        step=request.step,
        evidence=len(evidence),
        input_tokens=tokens_in,
        output_tokens=tokens_out,
    )
    return AgentStepResponse(
        action="answer",
        evidence=evidence,
        answer_markdown=text,
        model=settings.buddy_model_id or "",
        input_tokens=tokens_in,
        output_tokens=tokens_out,
        latency_ms=int((time.monotonic() - started) * 1000),
    )


# The line shown while the answer is being written, before its first words arrive.
WRITING = "Writing the answer"


async def step_events(request: AgentStepRequest) -> AsyncIterator[str]:
    """/buddy/agent/step/stream: a planning step sends one `tools` event (as /buddy/agent/step);
    an answer step sends `progress`, then the answer token by token as it is written (labels
    such as [S3] included - Java numbers them), then `done` with the evidence and token counts."""
    settings = get_settings()
    started = time.monotonic()
    # Streamed, the records may take longer to read: progress keeps the connection open.
    budget = (
        settings.buddy_agent_stream_step_seconds
        if request.streamed
        else settings.buddy_agent_step_seconds
    )
    lines: asyncio.Queue[str] = asyncio.Queue()
    reading = asyncio.ensure_future(
        asyncio.wait_for(fold(request, lines.put_nowait), timeout=budget)
    )
    try:
        while True:
            # Whichever comes first: a progress line, the end of reading, or 10 s of quiet.
            getter = asyncio.ensure_future(lines.get())
            finished, _ = await asyncio.wait(
                {getter, reading}, timeout=10, return_when=asyncio.FIRST_COMPLETED
            )
            if getter in finished:
                yield sse("progress", {"text": getter.result()})
                continue
            getter.cancel()
            if reading in finished:
                break
            yield ": reading\n\n"  # a comment: keeps the connection open, shows nothing
        while not lines.empty():
            yield sse("progress", {"text": lines.get_nowait()})
        evidence = reading.result()
        calls: list[AgentCall] = []
        if not request.must_answer:
            calls = await asyncio.wait_for(
                plan(request, evidence), timeout=settings.buddy_agent_step_seconds
            )
    except Exception as exc:  # noqa: BLE001 - the step fails as ai_unavailable
        reading.cancel()
        logger.error(
            "buddy_agent_step_failed",
            request_id=request.request_id,
            step=request.step,
            error_type=type(exc).__name__,
        )
        yield sse("error", unavailable(exc))
        return
    if calls:
        logger.info(
            "buddy_agent_tools",
            request_id=request.request_id,
            step=request.step,
            tools=[c.name for c in calls],
            evidence=len(evidence),
        )
        response = AgentStepResponse(
            action="tools",
            calls=calls,
            progress=progress_line(calls),
            evidence=evidence,
            model=model_for_role("reader")[1],
            latency_ms=int((time.monotonic() - started) * 1000),
        )
        yield sse("tools", response.model_dump())
        return
    yield sse("progress", {"text": WRITING})
    usage: dict[str, int] = {}
    full: list[str] = []
    # The answer's own time (CAREPLAN_AI_BUDDY_TIMEOUT_SECONDS) from when it starts, however long
    # the records took to read.
    writing = time.monotonic()
    try:
        async for text in gated_tokens(
            answer_messages(request, evidence), request.request_id, writing, usage, full
        ):
            yield sse("token", {"t": text})
    except Exception as exc:  # noqa: BLE001 - part way: the answer so far is not used
        logger.error(
            "buddy_agent_stream_failed",
            request_id=request.request_id,
            step=request.step,
            error_type=type(exc).__name__,
        )
        yield sse("error", unavailable(exc))
        return
    text, _ = split_answer("".join(full))
    text = await self_check.checked(text, request.request_id)
    text = checked_tokens(request, text, evidence)
    done = AgentStepResponse(
        action="answer",
        evidence=evidence,
        answer_markdown=text,
        model=settings.buddy_model_id or "",
        input_tokens=usage.get("input_tokens", 0),
        output_tokens=usage.get("output_tokens", 0),
        latency_ms=int((time.monotonic() - started) * 1000),
    )
    logger.info(
        "buddy_agent_answer_streamed",
        request_id=request.request_id,
        step=request.step,
        evidence=len(evidence),
        output_tokens=done.output_tokens,
    )
    yield sse("done", done.model_dump())
