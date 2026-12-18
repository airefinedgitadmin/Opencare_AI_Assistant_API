"""Open Care Buddy chat endpoint (OPENCARE-102).

Internal only: called by the Java backend with the shared X-Api-Key, never by the browser.
"""

from typing import Annotated, Any

from fastapi import APIRouter, Depends, File, Form, Header, Request, UploadFile, status
from fastapi.responses import JSONResponse, StreamingResponse

from careplan_ai.api.dependencies import require_api_key
from careplan_ai.buddy import agent, handover, kb, streaming, wellbeing
from careplan_ai.buddy.agent_schemas import AgentStepRequest, AgentStepResponse
from careplan_ai.buddy.kb import KbIndexResult
from careplan_ai.buddy.orchestrator import memory, run
from careplan_ai.buddy.orchestrator.schemas import OrchestrateRequest
from careplan_ai.buddy.schemas import BuddyChatRequest, BuddyChatResponse
from careplan_ai.buddy.service import BuddyAiUnavailable, answer
from careplan_ai.core.config import get_settings
from careplan_ai.core.rate_limit import generation_limit_value, limiter

router = APIRouter(prefix="/buddy", tags=["buddy"])

AI_UNAVAILABLE = {"error": "ai_unavailable"}

# Streamed answers: no caching, and no buffering in a proxy on the way, so each token goes on.
STREAM_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}


@router.post("/chat/stream", responses={200: {"content": {"text/event-stream": {}}}})
@limiter.limit(generation_limit_value)
async def buddy_chat_stream(
    request: Request,
    payload: BuddyChatRequest,
    _: None = Depends(require_api_key),
) -> StreamingResponse:
    """/buddy/chat, streamed: `token` events as the model writes, then `done` (as /buddy/chat's
    reply) or `error` {"error": "ai_unavailable"}."""
    return StreamingResponse(
        streaming.chat_events(payload), media_type="text/event-stream", headers=STREAM_HEADERS
    )


@router.post("/agent/step/stream", responses={200: {"content": {"text/event-stream": {}}}})
@limiter.limit(generation_limit_value)
async def buddy_agent_step_stream(
    request: Request,
    payload: AgentStepRequest,
    _: None = Depends(require_api_key),
) -> StreamingResponse:
    """/buddy/agent/step, streamed: `tools` for a planning step; for the answer `progress`, the
    answer token by token, then `done`; or `error`."""
    return StreamingResponse(
        agent.step_events(payload), media_type="text/event-stream", headers=STREAM_HEADERS
    )


@router.post("/orchestrate/stream", responses={200: {"content": {"text/event-stream": {}}}})
@limiter.limit(generation_limit_value)
async def buddy_orchestrate_stream(
    request: Request,
    payload: OrchestrateRequest,
    _: None = Depends(require_api_key),
    x_opencare_authorization: str = Header(alias="X-Opencare-Authorization", min_length=1),
) -> StreamingResponse:
    """The orchestrated Buddy: plan, parallel agents calling Open Care's tools with the user's
    token, the written answer and the guardrails - as `step`, `token`, `done` / `error` events."""
    runner = run.tools_for_request(payload, x_opencare_authorization)
    return StreamingResponse(
        run.orchestrate(payload, runner), media_type="text/event-stream", headers=STREAM_HEADERS
    )


@router.post("/memory/extract")
@limiter.limit(generation_limit_value)
async def buddy_memory_extract(
    request: Request,
    payload: memory.MemoryRequest,
    _: None = Depends(require_api_key),
) -> dict[str, Any]:
    """Buddy's memory agent, after an answer: the chat's new session memory and what to remember
    or forget about the user - checked here (kinds, length, no identifiers) and again by Java."""
    try:
        return await memory.extract(payload)
    except Exception:  # noqa: BLE001 - memory is never worth an error to the user
        return {}


@router.post(
    "/agent/step",
    response_model=AgentStepResponse,
    status_code=status.HTTP_200_OK,
    responses={502: {"description": "A model call failed or the step ran out of time"}},
)
@limiter.limit(generation_limit_value)
async def buddy_agent_step(
    request: Request,
    payload: AgentStepRequest,
    _: None = Depends(require_api_key),
) -> AgentStepResponse | JSONResponse:
    """The agentic Buddy: one step of the loop Java runs - ask for tool calls, or answer from
    the evidence. Java runs the tools as the signed-in user; this service never reads Open Care."""
    try:
        return await agent.step(payload)
    except BuddyAiUnavailable:
        return JSONResponse(status_code=status.HTTP_502_BAD_GATEWAY, content=AI_UNAVAILABLE)


@router.post(
    "/chat",
    response_model=BuddyChatResponse,
    status_code=status.HTTP_200_OK,
    responses={502: {"description": "The model failed or took over 30 s"}},
)
@limiter.limit(generation_limit_value)
async def buddy_chat(
    request: Request,
    payload: BuddyChatRequest,
    _: None = Depends(require_api_key),
) -> BuddyChatResponse | JSONResponse:
    try:
        return await answer(payload)
    except BuddyAiUnavailable:
        # Java shows "Open Care Buddy can't answer right now. Please try again."
        return JSONResponse(status_code=status.HTTP_502_BAD_GATEWAY, content=AI_UNAVAILABLE)


@router.post(
    "/kb/index",
    response_model=KbIndexResult,
    responses={
        413: {"description": "File over the size limit"},
        422: {"description": "No readable text in the file"},
        502: {"description": "The model failed or its suggestion wasn't valid"},
    },
)
@limiter.limit(generation_limit_value)
async def buddy_kb_index(
    request: Request,
    file: Annotated[UploadFile, File()],
    _: Annotated[None, Depends(require_api_key)],
    home_name: Annotated[str, Form()] = "",
    emergency_ids: Annotated[str, Form()] = "",
) -> KbIndexResult | JSONResponse:
    """OPENCARE-109: suggested title, summary, tags, type and main points for a home document.
    Nothing is stored here; Java shows the suggestion for the manager to check and save."""
    settings = get_settings()
    data = await file.read(settings.buddy_kb_max_bytes + 1)
    if len(data) > settings.buddy_kb_max_bytes:
        return JSONResponse(status_code=413, content={"error": "too_large"})
    ids = [
        e.strip() for e in emergency_ids.split(",") if e.strip()
    ] or settings.buddy_kb_emergency_ids
    try:
        return await kb.index(file.filename or "document", data, ids)
    except kb.NoReadableText:
        # Java opens the form empty: "Couldn't read this file. Please fill in the details."
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, content={"error": "no_text"}
        )
    except kb.KbIndexFailed:
        return JSONResponse(status_code=status.HTTP_502_BAD_GATEWAY, content=AI_UNAVAILABLE)


@router.post(
    "/handover/draft",
    response_model=handover.DraftResponse,
    responses={503: {"description": "The model failed or took too long"}},
)
@limiter.limit(generation_limit_value)
async def buddy_handover_draft(
    request: Request,
    payload: handover.DraftRequest,
    _: None = Depends(require_api_key),
) -> handover.DraftResponse | JSONResponse:
    """OPENCARE-137: a handover note drafted from one resident's records for one shift - every line
    citing its records, checked here. Nothing is saved; a named person reviews and adds it."""
    try:
        return await handover.draft(payload)
    except handover.HandoverAiUnavailable:
        # Java: "Open Care Buddy is not available right now. You can write the note yourself."
        return JSONResponse(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, content=AI_UNAVAILABLE)


@router.post(
    "/handover/improve",
    response_model=handover.ImproveResponse,
    responses={503: {"description": "The model failed or took too long"}},
)
@limiter.limit(generation_limit_value)
async def buddy_handover_improve(
    request: Request,
    payload: handover.ImproveRequest,
    _: None = Depends(require_api_key),
) -> handover.ImproveResponse | JSONResponse:
    """OPENCARE-137: a handover note's wording tidied - same lines, same order, same facts; a line
    whose numbers, times or dates would change comes back as it was."""
    try:
        return await handover.improve(payload)
    except handover.HandoverAiUnavailable:
        return JSONResponse(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, content=AI_UNAVAILABLE)


@router.post(
    "/wellbeing/summary",
    response_model=wellbeing.SummaryResponse,
    responses={503: {"description": "The model failed or took too long"}},
)
@limiter.limit(generation_limit_value)
async def buddy_wellbeing_summary(
    request: Request,
    payload: wellbeing.SummaryRequest,
    _: None = Depends(require_api_key),
) -> wellbeing.SummaryResponse | JSONResponse:
    """OPENCARE-144: the wording of a resident's well-being summary, figures as placeholders that
    Java fills from the records, and the significant notes as key events. Nothing is saved here."""
    try:
        return await wellbeing.summarise(payload)
    except wellbeing.WellbeingAiUnavailable:
        # Java falls back to its own default wording for each fact.
        return JSONResponse(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, content=AI_UNAVAILABLE)
