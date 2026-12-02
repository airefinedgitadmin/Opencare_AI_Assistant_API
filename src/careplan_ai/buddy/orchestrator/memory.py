"""Buddy's memory: what the agents are told, and the memory agent that updates it.

- Session memory: one chat's state after the last answer (residents, topic, period, a short
  summary of what was found) - so a follow-up ("and her weight?", "same for last month") is
  understood. Kept by Open Care with the chat.
- Long-term memory: what to remember about the user across chats - preferences, work context,
  corrections. Never resident clinical facts (those come fresh from the records each time),
  identifiers or other staff members' details.

Memory is context for understanding the question and shaping the answer. It is never evidence:
facts about residents always come from the tools.
"""

from typing import Any, Literal

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from careplan_ai.agents.base.llm import invoke_structured
from careplan_ai.buddy.orchestrator import guardrails
from careplan_ai.buddy.schemas import BuddyUser

MEMORY_PROMPT = "orch_memory_prompt.md"
KINDS = ("preference", "work_context", "correction")
TEXT_MAX = 300
SUMMARY_MAX = 600


class LongTermMemory(BaseModel):
    id: int | None = None
    kind: str = "preference"
    text: str = ""


class Memory(BaseModel):
    """What Open Care sends with a question."""

    session: dict[str, Any] | None = None
    long_term: list[LongTermMemory] = Field(default_factory=list)


class SessionState(BaseModel):
    residents: list[str] = Field(default_factory=list, description="Residents being discussed")
    topic: str = Field(default="", description="What the chat is about, a few words")
    period: str = Field(default="", description="The period in question, as dates, if any")
    summary: str = Field(
        default="",
        description="One or two lines: what was asked and found, for the next question",
    )


class NewMemory(BaseModel):
    kind: Literal["preference", "work_context", "correction"]
    text: str = Field(description="One short sentence about the user, in the third person")


class MemoryUpdate(BaseModel):
    """The chat's new session state, and what to remember or forget about the user."""

    session: SessionState = Field(default_factory=SessionState)
    remember: list[NewMemory] = Field(default_factory=list)
    forget: list[int] = Field(
        default_factory=list, description="Ids of remembered things to forget"
    )


class MemoryRequest(BaseModel):
    request_id: str = Field(min_length=1)
    user: BuddyUser
    now: str = ""
    question: str = Field(min_length=1, max_length=4000)
    answer: str = Field(max_length=20000)
    session: dict[str, Any] | None = None
    long_term: list[LongTermMemory] = Field(default_factory=list)


def as_text(memory: Memory | None) -> str:
    """Memory for the agents' prompts (empty when there is none)."""
    if memory is None:
        return ""
    parts: list[str] = []
    s = memory.session or {}
    keys = ("residents", "topic", "period", "summary")
    chat = [f"{k}: {v}" for k, v in s.items() if k in keys and v]
    if chat:
        parts.append("THIS CHAT SO FAR (session memory): " + "; ".join(str(c) for c in chat))
    if memory.long_term:
        lines = "\n".join(f"- ({m.kind}) {m.text}" for m in memory.long_term if m.text)
        parts.append("WHAT YOU REMEMBER ABOUT THIS USER (long-term memory):\n" + lines)
    if not parts:
        return ""
    return (
        "\n\nMEMORY - context for understanding the question and shaping the answer, never "
        "evidence about residents:\n" + "\n".join(parts)
    )


def _clean(text: str, limit: int) -> str:
    out = " ".join((text or "").split())[:limit]
    return guardrails.check_answer(out, set(), out).markdown


def checked(update: MemoryUpdate, known_ids: set[int]) -> dict[str, Any]:
    """What Open Care is sent: only allowed kinds, short texts with no identifiers, and only ids
    the user really has to forget."""
    session = update.session.model_dump()
    session["summary"] = _clean(session.get("summary", ""), SUMMARY_MAX)
    remember = []
    for m in update.remember:
        text = " ".join(m.text.split())
        if m.kind not in KINDS or not text or len(text) > TEXT_MAX:
            continue
        if guardrails.check_answer(text, set(), text).redacted:
            continue  # an identifier: never remembered
        remember.append({"kind": m.kind, "text": text})
    forget = [i for i in update.forget if i in known_ids]
    return {"session": session, "remember": remember, "forget": forget}


async def extract(req: MemoryRequest) -> dict[str, Any]:
    from careplan_ai.buddy.orchestrator.agents import fill

    day, _, clock = req.now.partition(" ")
    remembered = "\n".join(f"- id {m.id} ({m.kind}): {m.text}" for m in req.long_term) or "(none)"
    values = {
        "user_name": req.user.first_name,
        "role": req.user.role,
        "home": req.user.home,
        "today": day,
        "now": clock,
        "session": str(req.session or "(none)"),
        "remembered": remembered,
    }
    messages: list[BaseMessage] = [
        SystemMessage(content=fill(MEMORY_PROMPT, values)),
        HumanMessage(content=f"QUESTION:\n{req.question}\n\nANSWER:\n{req.answer}"),
    ]
    update = await invoke_structured("reader", MemoryUpdate, messages)
    return checked(update, {m.id for m in req.long_term if m.id is not None})
