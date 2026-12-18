"""AI assisted Well-being Summary (OPENCARE-144): /buddy/wellbeing/summary.

Open Care (Java) works out every figure from the stored records and sends them as facts: an area,
whether it got worse, better or stayed the same, and the figures as named values. The model only
writes the wording, with the figures as {placeholders} that Java fills from the database, and picks
significant notes as key events. Deterministic checks, not only the prompt, decide what goes back:

- a line must name a fact sent (else dropped), at most one line per fact (the first);
- a line may use only that fact's placeholders, and no digit, number word or stray brace may be
  left once they are removed (else dropped) - the model never writes, rounds or invents a figure;
- a line may not hold a link, an e-mail address or advice, nor say the opposite of its fact's
  direction (e.g. "improved" on a worse fact), and is at most wellbeing_line_max_chars long;
- a source must be a record sent (else dropped); a quote is kept only when it is an exact part of
  that record's text and at least wellbeing_quote_min_chars long;
- events must be records sent, labels short and without digits or number words, at most ten, no
  repeats;
- lines are ordered worse, better, same (stable), capped at wellbeing_max_lines. Too few lines are
  left for Java to make up from the facts' own wording, so Java knows which wording is the model's.
"""

import asyncio
import re
from typing import Literal

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from careplan_ai.agents.base.llm import invoke_structured
from careplan_ai.buddy import prompt_files
from careplan_ai.buddy.handover import clean_line
from careplan_ai.core.config import get_settings
from careplan_ai.core.logging import get_logger

logger = get_logger(__name__)

SUMMARY_PROMPT = "wellbeing_summary_prompt.md"
DIRECTIONS = ("worse", "better", "same")
EVENT_LABEL_MAX = 80
EVENTS_MAX = 10
FACTS_MAX = 100
RECORDS_MAX = 1000
RECORD_TEXT_MAX = 8000

_PLACEHOLDER = re.compile(r"\{([A-Za-z0-9_]+)\}")
_DIGIT = re.compile(r"\d")


class WellbeingAiUnavailable(Exception):
    """The model failed or took too long; the router answers 503 ai_unavailable."""


# ---- Request and response (the contract with Java) ----


class Period(BaseModel):
    label: str = ""
    from_: str = Field(default="", alias="from")
    to: str = ""
    compare_from: str = ""
    compare_to: str = ""

    model_config = {"populate_by_name": True}


class Fact(BaseModel):
    key: str = Field(min_length=1)
    area: str = ""
    direction: Literal["worse", "better", "same"] = "same"
    values: dict[str, str] = Field(default_factory=dict)
    default_text: str = ""


class WellbeingRecord(BaseModel):
    id: str = Field(min_length=1)
    type: str = ""
    local_date: str = ""
    local_time: str = ""
    text: str = Field(default="", max_length=RECORD_TEXT_MAX)


class SummaryRequest(BaseModel):
    request_id: str = ""
    period: Period = Field(default_factory=Period)
    facts: list[Fact] = Field(default_factory=list, max_length=FACTS_MAX)
    records: list[WellbeingRecord] = Field(default_factory=list, max_length=RECORDS_MAX)


class Source(BaseModel):
    id: str
    quote: str | None = None


class SummaryLine(BaseModel):
    fact_key: str
    text: str
    sources: list[Source] = Field(default_factory=list)


class Event(BaseModel):
    id: str
    label: str


class SummaryResponse(BaseModel):
    lines: list[SummaryLine]
    events: list[Event]


# ---- What the model returns ----


class ModelSource(BaseModel):
    id: str = Field(description="The id of a record above, exactly as given, e.g. note:123")
    quote: str = Field(
        default="", description="The words used, copied exactly from that record's text"
    )


class ModelLine(BaseModel):
    fact_key: str = Field(description="The key of the fact this line is about, exactly as given")
    text: str = Field(
        description="One short supportive sentence, figures only as that fact's {placeholders}"
    )
    sources: list[ModelSource] = Field(default_factory=list)


class ModelEvent(BaseModel):
    id: str = Field(description="The id of a significant record above, exactly as given")
    label: str = Field(description="What happened, a few plain words, no numbers or dates")


class ModelSummary(BaseModel):
    """The summary lines, one per fact chosen, and the significant records as key events."""

    lines: list[ModelLine] = Field(default_factory=list)
    events: list[ModelEvent] = Field(default_factory=list)


# ---- Deterministic checks ----


def placeholders_ok(text: str, allowed: set[str]) -> bool:
    """Only the fact's own placeholders; no digit, number word or stray brace once they are out."""
    names = _PLACEHOLDER.findall(text)
    if any(n not in allowed for n in names):
        return False
    rest = _PLACEHOLDER.sub("", text)
    return not (_DIGIT.search(rest) or "{" in rest or "}" in rest or _number_word(rest))


def _pattern(regex: str) -> re.Pattern[str]:
    return re.compile(regex, re.IGNORECASE)


def _number_word(text: str) -> bool:
    return bool(_pattern(get_settings().wellbeing_number_words).search(text))


def wording_ok(text: str, direction: str) -> bool:
    """No link, e-mail or advice; no wording that says the opposite of the fact's direction."""
    settings = get_settings()
    if len(text) > settings.wellbeing_line_max_chars:
        return False
    if _pattern(settings.wellbeing_banned_words).search(text):
        return False
    says_better = bool(_pattern(settings.wellbeing_better_words).search(text))
    says_worse = bool(_pattern(settings.wellbeing_worse_words).search(text))
    if direction == "worse":
        return not says_better
    if direction == "better":
        return not says_worse
    return not (says_better or says_worse)


def _sources(line: ModelLine, records: dict[str, str]) -> list[Source]:
    out: list[Source] = []
    for s in line.sources:
        sid = s.id.strip()
        if sid not in records or any(x.id == sid for x in out):
            continue
        quote = (s.quote or "").strip()
        exact = len(quote) >= get_settings().wellbeing_quote_min_chars and quote in records[sid]
        out.append(Source(id=sid, quote=quote if exact else None))
    return out


def _events(model: ModelSummary, records: dict[str, str]) -> list[Event]:
    out: list[Event] = []
    for e in model.events:
        eid = e.id.strip()
        label = " ".join((e.label or "").split())
        if (
            eid not in records
            or any(x.id == eid for x in out)
            or not label
            or len(label) > EVENT_LABEL_MAX
            or _DIGIT.search(label)
            or _number_word(label)
        ):
            continue
        out.append(Event(id=eid, label=label))
        if len(out) == EVENTS_MAX:
            break
    return out


def check_summary(req: SummaryRequest, model: ModelSummary) -> SummaryResponse:
    settings = get_settings()
    facts = {f.key: f for f in req.facts}
    records = {r.id: r.text for r in req.records}
    kept: dict[str, SummaryLine] = {}
    for line in model.lines:
        key = line.fact_key.strip()
        fact = facts.get(key)
        if fact is None or key in kept:
            continue
        text = clean_line(line.text)
        if (
            not text
            or not placeholders_ok(text, set(fact.values))
            or not wording_ok(text, fact.direction)
        ):
            continue
        kept[key] = SummaryLine(fact_key=key, text=text, sources=_sources(line, records))
    rank = {d: i for i, d in enumerate(DIRECTIONS)}
    lines = sorted(kept.values(), key=lambda x: rank[facts[x.fact_key].direction])
    return SummaryResponse(
        lines=lines[: settings.wellbeing_max_lines], events=_events(model, records)
    )


# ---- The model call ----


def _messages(req: SummaryRequest) -> list[BaseMessage]:
    p = req.period
    facts = "\n".join(
        f"- key: {f.key} | area: {f.area} | {f.direction} | placeholders: "
        + (", ".join("{" + n + "}" for n in f.values) or "(none)")
        + f"\n  meaning: {f.default_text}"
        for f in req.facts
    )
    records = "\n\n".join(
        f"[{r.id}] {r.type} | {' '.join(x for x in (r.local_date, r.local_time) if x)}\n{r.text}"
        for r in req.records
    ) or "(none)"
    data = (
        f"PERIOD: {p.label} ({p.from_} to {p.to}), compared with {p.compare_from} to "
        f"{p.compare_to}\n\nFACTS:\n{facts}\n\nRECORDS:\n{records}"
    )
    return [
        SystemMessage(content=prompt_files.load(SUMMARY_PROMPT)),
        HumanMessage(content=data),
    ]


async def _call(messages: list[BaseMessage]) -> ModelSummary:
    try:
        settings = get_settings()
        return await asyncio.wait_for(
            invoke_structured(
                "primary", ModelSummary, messages, timeout=settings.wellbeing_llm_timeout_seconds
            ),
            timeout=settings.wellbeing_timeout_seconds,
        )
    except Exception as exc:  # noqa: BLE001 - any failure: Java uses its own default wording
        logger.warning("wellbeing_ai_failed", error=type(exc).__name__)
        raise WellbeingAiUnavailable from exc


async def summarise(req: SummaryRequest) -> SummaryResponse:
    if not req.facts:
        return SummaryResponse(lines=[], events=[])
    result = await _call(_messages(req))
    checked = check_summary(req, result)
    logger.info(
        "wellbeing_summarised",
        request_id=req.request_id,
        facts=len(req.facts),
        records=len(req.records),
        lines_suggested=len(result.lines),
        lines_kept=len(checked.lines),
        events_kept=len(checked.events),
    )
    return checked
