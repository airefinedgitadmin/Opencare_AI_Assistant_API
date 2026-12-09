"""A last look at the answer's layout before it is sent - only when it needs one.

Prototype check 09/12/2026: the AI sometimes broke the answer rules it was given - bullet lists of
items instead of a table, "No notes found" rows, a range of labels ("[S1-S29]"), a card's token
inside a sentence. problems() finds these from the text alone (general layout faults, not
questions). Only then the model is asked to fix the layout, keeping every fact; its version is
kept only when it adds no number, date or label the draft didn't have, and is not much shorter.
Any failure keeps the draft. Switch: CAREPLAN_AI_BUDDY_AGENT_SELF_CHECK=false.
"""

import asyncio
import re

from langchain_core.messages import HumanMessage, SystemMessage

from careplan_ai.buddy import prompt_files
from careplan_ai.buddy.service import _invoke, _text
from careplan_ai.core.config import get_settings
from careplan_ai.core.logging import get_logger

logger = get_logger(__name__)

# A bullet listing an item ("- Abhi Wagh: overdue ...", "- Assessments: 0 total"); plain points
# (a refresher's key points, features that help) are not items and stay as bullets.
_BULLET = re.compile(r"^\s*[-*•]\s+(?:\*\*)?[^:\n]{1,40}(?:\*\*)?:\s+\S", re.MULTILINE)
_EMPTY_ROW = re.compile(
    r"^\|.*\b(no|nothing)\b[^|]*\b(found|recorded|entries|records)\b.*\|\s*$|^\|.*\|\s*-\s*\|\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_RANGE = re.compile(r"\[S\d+\s*[-–]\s*S?\d+\]")
_TOKEN = re.compile(r"\[\[[a-z]+(?::[^\]\n]+)?\]\]")
_FACTS = re.compile(r"\d+(?:[./:]\d+)*|\[S\d+(?:,\s*S\d+)*\]")

FIX_PROMPT = "self_check_prompt.md"


def problems(text: str) -> list[str]:
    found = []
    if len(_BULLET.findall(text)) >= 3:
        found.append("bullets")
    if _EMPTY_ROW.search(text):
        found.append("empty_rows")
    if _RANGE.search(text):
        found.append("label_range")
    # A line with a card or chart token and words beside it (a token belongs on its own line).
    if any(
        _TOKEN.search(line) and re.search(r"[A-Za-z]", _TOKEN.sub("", line))
        for line in text.splitlines()
    ):
        found.append("token_in_sentence")
    return found


def _facts(text: str) -> set[str]:
    out: set[str] = set()
    for f in _FACTS.findall(text):
        out.update(re.findall(r"S\d+", f) if f.startswith("[S") else [f])
    return out


def acceptable(draft: str, fixed: str) -> bool:
    """The fixed answer says nothing new and loses little: no new number, date or label, every
    token kept, and at least 60% of the draft's length."""
    tokens = set(re.findall(r"\[\[[^\]]+\]\]", draft))
    return (
        bool(fixed.strip())
        and _facts(fixed) <= _facts(draft)
        and tokens <= set(re.findall(r"\[\[[^\]]+\]\]", fixed))
        and len(fixed) >= 0.6 * len(draft)
    )


async def checked(text: str, request_id: str) -> str:
    settings = get_settings()
    found = problems(text) if settings.buddy_agent_self_check else []
    if not found:
        return text
    started = asyncio.get_event_loop().time()
    try:
        message = await asyncio.wait_for(
            _invoke(
                [SystemMessage(content=prompt_files.load(FIX_PROMPT)), HumanMessage(content=text)],
                request_id,
                asyncio.get_event_loop().time(),
            ),
            timeout=settings.buddy_agent_self_check_seconds,
        )
        fixed = _text(message).strip()
    except Exception as exc:  # noqa: BLE001 - any failure keeps the draft
        logger.warning(
            "buddy_self_check_failed", request_id=request_id, error_type=type(exc).__name__
        )
        return text
    kept = acceptable(text, fixed)
    logger.info(
        "buddy_self_check",
        request_id=request_id,
        problems=found,
        kept_fix=kept,
        seconds=round(asyncio.get_event_loop().time() - started, 2),
    )
    return fixed if kept else text
