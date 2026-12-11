"""AI assisted handover notes (OPENCARE-137): draft, redraft and improve.

Open Care (Java) decides which records are sent - one resident, one shift, no names or identifiers
- and saves nothing without a named person reviewing it. Here the model writes the lines and then
deterministic checks, not only the prompt, decide what goes back:

- draft / redraft: a line must cite at least one record id from the request (else it is dropped);
  a quote must be an exact part of the cited record's text (else the quote is dropped, the id
  kept); a number, time or date in a line must appear in a cited record (else the line is
  dropped); lines are ordered safety, clinical, plans, family, other by the records' category
  (stable within a category); nothing left means no_changes.
- improve: wording only - same count and order, the same source ids; a line whose numbers, times
  or dates change, or that comes back empty, is returned unchanged.
"""

import asyncio
import re
from collections import Counter
from typing import Literal, TypeVar

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field, field_validator

from careplan_ai.agents.base.llm import invoke_structured
from careplan_ai.buddy import prompt_files
from careplan_ai.core.config import get_settings
from careplan_ai.core.logging import get_logger

logger = get_logger(__name__)
T = TypeVar("T", bound=BaseModel)

DRAFT_PROMPT = "handover_draft_prompt.md"
IMPROVE_PROMPT = "handover_improve_prompt.md"

CATEGORIES = ("safety", "clinical", "plans", "family", "other")
# Open actions carried over from the last handover are plans and follow ups (spec section 7).
PREVIOUS_HANDOVER_CATEGORY = "plans"
LINE_MAX = 500

_BULLET = re.compile(r"^\s*(?:[•\-*·]|\d+[.)])\s*")
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}\b)")
_DIGITS = re.compile(r"\d+")


class HandoverAiUnavailable(Exception):
    """The model failed or took too long; the router answers 503 ai_unavailable."""


# ---- Request and response (the contract with Java) ----


class Shift(BaseModel):
    name: str = ""
    date: str = ""
    start: str = ""
    end: str = ""


class HandoverRecord(BaseModel):
    id: str = Field(min_length=1)
    type: str = ""
    category: str = "other"
    local_time: str = ""
    local_date: str = ""
    text: str = ""

    @field_validator("category", mode="before")
    @classmethod
    def _known_category(cls, value: object) -> str:
        text = str(value or "").strip().lower()
        return text if text in CATEGORIES else "other"


class PreviousHandover(BaseModel):
    id: str = Field(min_length=1)
    text: str = ""


class DraftRequest(BaseModel):
    request_id: str = ""
    kind: Literal["draft", "redraft"] = "draft"
    shift: Shift = Field(default_factory=Shift)
    records: list[HandoverRecord] = Field(default_factory=list)
    previous_handover: PreviousHandover | None = None


class Source(BaseModel):
    id: str
    quote: str | None = None


class DraftLine(BaseModel):
    text: str
    sources: list[Source]


class DraftResponse(BaseModel):
    no_changes: bool
    lines: list[DraftLine]


class ImproveLine(BaseModel):
    text: str = ""
    source_ids: list[str] = Field(default_factory=list)


class ImproveRequest(BaseModel):
    request_id: str = ""
    lines: list[ImproveLine] = Field(default_factory=list)


class ImproveResponse(BaseModel):
    lines: list[ImproveLine]


# ---- What the model returns ----


class ModelSource(BaseModel):
    id: str = Field(description="The id of a record above, exactly as given, e.g. note:123")
    quote: str = Field(
        default="", description="The words used, copied exactly from that record's text"
    )


class ModelLine(BaseModel):
    text: str = Field(description="One short plain sentence for the next shift")
    sources: list[ModelSource] = Field(default_factory=list)


class ModelDraft(BaseModel):
    """The handover lines, most important first. No lines when nothing changed."""

    lines: list[ModelLine] = Field(default_factory=list)


class ModelImprovedLine(BaseModel):
    index: int = Field(description="The line's number as given")
    text: str = Field(description="The same line with better wording")


class ModelImproved(BaseModel):
    """Every line, in the same order, with the wording improved and the facts unchanged."""

    lines: list[ModelImprovedLine] = Field(default_factory=list)


# ---- Deterministic checks ----


def digit_tokens(text: str) -> Counter[int]:
    """The numbers in a text (values, times, dates), as numbers: "1,100" is 1100, "09" is 9."""
    return Counter(int(d) for d in _DIGITS.findall(_THOUSANDS.sub("", text or "")))


def clean_line(text: str) -> str:
    return " ".join(_BULLET.sub("", text or "", count=1).split())[:LINE_MAX]


def _sources_by_id(req: DraftRequest) -> dict[str, tuple[str, str, str]]:
    """Each citable id: (category, text, the extra words a line may take its numbers from)."""
    found = {
        r.id: (r.category, r.text, f"{r.local_time} {r.local_date}") for r in req.records
    }
    if req.previous_handover is not None:
        found.setdefault(
            req.previous_handover.id,
            (PREVIOUS_HANDOVER_CATEGORY, req.previous_handover.text, ""),
        )
    return found


def check_draft(req: DraftRequest, draft: ModelDraft) -> DraftResponse:
    citable = _sources_by_id(req)
    rank = {c: i for i, c in enumerate(CATEGORIES)}
    kept: list[tuple[int, int, DraftLine]] = []
    for n, line in enumerate(draft.lines):
        text = clean_line(line.text)
        if not text:
            continue
        sources: list[Source] = []
        for s in line.sources:
            sid = s.id.strip()
            if sid not in citable or any(x.id == sid for x in sources):
                continue  # an id the model made up, or the same record twice
            quote = (s.quote or "").strip()
            exact = bool(quote) and quote in citable[sid][1]
            sources.append(Source(id=sid, quote=quote if exact else None))
        if not sources:
            continue  # every line must come from a record
        grounded = Counter[int]()
        for s in sources:
            _, record_text, extra = citable[s.id]
            grounded |= digit_tokens(f"{record_text} {extra}")
        if any(n_ not in grounded for n_ in digit_tokens(text)):
            continue  # a number, time or date no cited record has
        best = min(rank[citable[s.id][0]] for s in sources)
        kept.append((best, n, DraftLine(text=text, sources=sources)))
    kept.sort(key=lambda k: (k[0], k[1]))
    lines = [k[2] for k in kept]
    return DraftResponse(no_changes=not lines, lines=lines)


def check_improved(req: ImproveRequest, improved: ModelImproved) -> ImproveResponse:
    by_index = {}
    for m in improved.lines:
        by_index.setdefault(m.index, m.text)
    out = []
    for n, original in enumerate(req.lines, start=1):
        text = clean_line(by_index.get(n, ""))
        if not text or digit_tokens(text) != digit_tokens(original.text):
            text = original.text  # wording only: never a changed fact, time or number
        out.append(ImproveLine(text=text, source_ids=list(original.source_ids)))
    return ImproveResponse(lines=out)


# ---- The model calls ----


def _records_text(req: DraftRequest) -> str:
    blocks = []
    for r in req.records:
        when = " ".join(p for p in (r.local_date, r.local_time) if p)
        blocks.append(f"[{r.id}] {r.type} | {r.category} | {when}\n{r.text}")
    return "\n\n".join(blocks) or "(none)"


def _draft_messages(req: DraftRequest) -> list[BaseMessage]:
    s = req.shift
    previous = (
        f"[{req.previous_handover.id}]\n{req.previous_handover.text}"
        if req.previous_handover is not None and req.previous_handover.text.strip()
        else "(none)"
    )
    redraft = (
        "REDRAFT: write a fresh draft from the latest records below.\n\n"
        if req.kind == "redraft"
        else ""
    )
    data = (
        f"{redraft}SHIFT: {s.name} on {s.date}, {s.start} to {s.end}\n\n"
        f"RECORDS THIS SHIFT:\n{_records_text(req)}\n\n"
        f"PREVIOUS HANDOVER NOTE (only for open actions still relevant):\n{previous}"
    )
    return [
        SystemMessage(content=prompt_files.load(DRAFT_PROMPT)),
        HumanMessage(content=data),
    ]


def _improve_messages(req: ImproveRequest) -> list[BaseMessage]:
    numbered = "\n".join(f"{n}. {clean_line(line.text)}" for n, line in enumerate(req.lines, 1))
    return [
        SystemMessage(content=prompt_files.load(IMPROVE_PROMPT)),
        HumanMessage(content=f"LINES:\n{numbered}"),
    ]


async def _call(schema: type[T], messages: list[BaseMessage]) -> T:
    try:
        settings = get_settings()
        return await asyncio.wait_for(
            invoke_structured(
                "primary", schema, messages, timeout=settings.handover_llm_timeout_seconds
            ),
            timeout=settings.handover_timeout_seconds,
        )
    except Exception as exc:  # noqa: BLE001 - any failure: staff write the note themselves
        logger.warning("handover_ai_failed", error=type(exc).__name__)
        raise HandoverAiUnavailable from exc


async def draft(req: DraftRequest) -> DraftResponse:
    has_previous = req.previous_handover is not None and req.previous_handover.text.strip()
    if not req.records and not has_previous:
        return DraftResponse(no_changes=True, lines=[])  # nothing recorded: no guessing
    result: ModelDraft = await _call(ModelDraft, _draft_messages(req))
    checked = check_draft(req, result)
    logger.info(
        "handover_drafted",
        request_id=req.request_id,
        kind=req.kind,
        records=len(req.records),
        lines_suggested=len(result.lines),
        lines_kept=len(checked.lines),
    )
    return checked


async def improve(req: ImproveRequest) -> ImproveResponse:
    if not any(line.text.strip() for line in req.lines):
        return ImproveResponse(lines=list(req.lines))
    result: ModelImproved = await _call(ModelImproved, _improve_messages(req))
    checked = check_improved(req, result)
    logger.info(
        "handover_improved",
        request_id=req.request_id,
        lines=len(req.lines),
        changed=sum(a.text != b.text for a, b in zip(req.lines, checked.lines, strict=True)),
    )
    return checked
