"""Open Care Buddy answers streamed token by token (Server-Sent Events) to Java.

Events: `token` {"t": text} as the model writes; `progress` {"text": ...} while the agent works;
`done` with the answer's details (as the non-streamed reply) at the end; `error`
{"error": "ai_unavailable"} when the model fails or runs out of time part way.

The "Sources:" and "Next:" lines are never streamed: a line that starts like one is held back
until it is clear what it is, and dropped if it is one - the same lines split_answer removes.
"""

import asyncio
import json
import re
import time
from collections.abc import AsyncIterator
from typing import Any

import openai
from langchain_core.messages import BaseMessage

from careplan_ai.buddy import service as buddy_service
from careplan_ai.buddy.service import _retry_after_seconds, _text
from careplan_ai.core.config import get_settings
from careplan_ai.core.logging import get_logger

logger = get_logger(__name__)

# The starts of the lines never streamed; a line that may still become one is held back.
_MARKERS = ("sources", "next", "[source")
_DROPPED = re.compile(r"^\s*\**\s*(?:sources?\b|next\b|\[source:)", re.IGNORECASE)


def _may_become_dropped(line: str) -> bool:
    start = line.lstrip(" \t*").lower()
    return any(marker.startswith(start) for marker in _MARKERS)


def sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


class LineGate:
    """Passes streamed text on at once, except a line that starts like "Sources:" / "Next:",
    which is held until it is clear, and dropped if it is one."""

    def __init__(self) -> None:
        self.line = ""  # the current (unfinished) line
        self.sent_of_line = 0  # how much of it has been passed on

    def _decided(self) -> bool | None:
        """True = a dropped line, False = ordinary text, None = can't tell yet."""
        if _DROPPED.match(self.line):
            return True
        if _may_become_dropped(self.line):
            return None
        return False

    def feed(self, text: str) -> str:
        out: list[str] = []
        for ch in text:
            if ch == "\n":
                verdict = self._decided()
                if verdict is not True:
                    out.append(self.line[self.sent_of_line :] + "\n")
                self.line, self.sent_of_line = "", 0
                continue
            self.line += ch
            if self.sent_of_line or self._decided() is False:
                out.append(self.line[self.sent_of_line :])
                self.sent_of_line = len(self.line)
        return "".join(out)

    def finish(self) -> str:
        """The rest of the last line, unless it is a dropped one."""
        rest = "" if self._decided() is True else self.line[self.sent_of_line :]
        self.line, self.sent_of_line = "", 0
        return rest


async def stream_tokens(
    messages: list[BaseMessage], request_id: str, started: float, usage: dict[str, int]
) -> AsyncIterator[str]:
    """The model's text as it is written, within CAREPLAN_AI_BUDDY_TIMEOUT_SECONDS from `started`.
    A 429 before the first token is retried as the single call does; after it, a failure ends
    the stream (the caller sends `error`). Token counts go into `usage` at the end."""
    settings = get_settings()
    attempts = settings.buddy_rate_limit_retries + 1
    for attempt in range(attempts):
        first = True
        try:
            model = buddy_service.get_buddy_model()
            stream = model.astream(messages, stream_usage=True).__aiter__()
            while True:
                remaining = settings.buddy_timeout_seconds - (time.monotonic() - started)
                try:
                    chunk = await asyncio.wait_for(stream.__anext__(), timeout=max(remaining, 0.1))
                except StopAsyncIteration:
                    return
                meta = getattr(chunk, "usage_metadata", None)
                if meta:
                    usage["input_tokens"] = int(meta.get("input_tokens", 0))
                    usage["output_tokens"] = int(meta.get("output_tokens", 0))
                text = _text(chunk)
                if text:
                    first = False
                    yield text
        except openai.RateLimitError as exc:
            wait = min(_retry_after_seconds(exc) or 1.0, settings.buddy_rate_limit_max_wait_seconds)
            left = settings.buddy_timeout_seconds - (time.monotonic() - started)
            if not first or attempt + 1 >= attempts or left - wait < 5.0:
                raise
            logger.warning("buddy_stream_rate_limited", request_id=request_id, attempt=attempt + 1)
            await asyncio.sleep(wait)


AI_UNAVAILABLE = {"error": "ai_unavailable"}


def unavailable(exc: BaseException) -> dict[str, str]:
    """The error event with the kind of failure (e.g. TimeoutError), so the caller's log says why.
    Only the exception's class name - never its message, which could quote records."""
    return {**AI_UNAVAILABLE, "reason": type(exc).__name__}


async def gated_tokens(
    messages: list[BaseMessage],
    request_id: str,
    started: float,
    usage: dict[str, int],
    full: list[str],
) -> AsyncIterator[str]:
    """Streamed text with the Sources / Next lines held back; `full` gets everything written."""
    gate = LineGate()
    async for text in stream_tokens(messages, request_id, started, usage):
        full.append(text)
        out = gate.feed(text)
        if out:
            yield out
    rest = gate.finish()
    if rest:
        yield rest


async def chat_events(request: Any) -> AsyncIterator[str]:
    """/buddy/chat/stream: the single-call answer, token by token, then `done` as /buddy/chat."""
    from careplan_ai.buddy.prompt import split_answer
    from careplan_ai.buddy.schemas import BuddyChatResponse
    from careplan_ai.buddy.service import build_messages

    settings = get_settings()
    started = time.monotonic()
    usage: dict[str, int] = {}
    full: list[str] = []
    try:
        async for text in gated_tokens(
            build_messages(request), request.request_id, started, usage, full
        ):
            yield sse("token", {"t": text})
    except Exception as exc:  # noqa: BLE001 - any failure part way reads as ai_unavailable
        logger.error(
            "buddy_chat_stream_failed",
            request_id=request.request_id,
            error_type=type(exc).__name__,
        )
        yield sse("error", unavailable(exc))
        return
    answer, sources = split_answer("".join(full))
    done = BuddyChatResponse(
        answer_markdown=answer,
        sources=sources,
        model=settings.buddy_model_id or "",
        input_tokens=usage.get("input_tokens", 0),
        output_tokens=usage.get("output_tokens", 0),
        latency_ms=int((time.monotonic() - started) * 1000),
    )
    logger.info(
        "buddy_chat_streamed",
        request_id=request.request_id,
        input_tokens=done.input_tokens,
        output_tokens=done.output_tokens,
        latency_ms=done.latency_ms,
    )
    yield sse("done", done.model_dump())
