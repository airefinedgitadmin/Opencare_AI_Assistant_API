"""The boxes and charts an answer about one resident always shows when the data has them.

Prototype check 09/12/2026: the AI often left out the MUST and allergy boxes and the charts the
prototype shows with an eating, health or observations answer. This adds them from what the answer
itself covers and what the evidence holds - never from the question's words:

- the answer is about exactly one resident (named in it, or in its tokens, or the only resident the
  evidence holds when it names none), and is not a task,
  attention or how-to answer (those have their own cards);
- [[allergy:<id>]] when the answer speaks of allergies or diet and the evidence holds that
  resident's Diet and Fluid Notification; [[must:<id>]] when it speaks of MUST, malnutrition or
  weight and the evidence holds their MUST - both at the top, as the prototype;
- [[chart:line:<metric>:<id>]] for each chart metric the answer mentions that the evidence holds at
  least 2 readings of - below the answer.

Who needs attention (09/12/2026): the AI sometimes wrote rule 9d's Resident | Why table - and a
second one for green residents - without the [[attention]] card, so the chat showed tables with no
dropdowns. When the answer has that table (2 or more residents, each with a cell starting "Overdue:"
or "Due:"), is about no single resident and has no card of its own, [[attention]] is added; the chat
then shows the card alone. When the evidence names the red and amber residents, the table must
cover at least half of them: a narrower list ("which residents have an overdue MUST?") is the
AI's own answer and stays as written. Open Care drops the card when it has no attention data,
and the AI's table stays - nothing goes missing.

Only cards and metrics Open Care offers; Open Care still draws each from its own records and drops
any it can't (fewer than 2 points, no MUST), so nothing is shown that the records don't hold.
"""

import json
import re
from typing import Any

_TOKEN = re.compile(r"\[\[([^\]\n]+)\]\]")
_TITLES = {"mr", "mrs", "ms", "miss", "dr", "mx"}
_SEVERAL = ("today", "attention", "howto", "dev", "team")
_MUST_WORDS = re.compile(r"\bMUST\b|malnutrition|\bweight\b", re.IGNORECASE)
_DIET_WORDS = re.compile(r"allerg|\bdiet\b", re.IGNORECASE)


_WHY_CELL = re.compile(r"^[^A-Za-z0-9]{0,4}(Overdue|Due)\s*:", re.IGNORECASE)


def attention_rows(text: str) -> int:
    """How many different residents (first cells) the answer's table rows give as overdue or due."""
    firsts: set[str] = set()
    for line in text.splitlines():
        row = line.strip()
        if not row.startswith("|"):
            continue
        cells = [c.strip() for c in row.strip("|").split("|")]
        if len(cells) >= 2 and cells[0] and any(_WHY_CELL.match(c) for c in cells[1:]):
            firsts.add(cells[0].lower())
    return len(firsts)


_NEEDS = re.compile(r"\b(overdue|due|red|amber)\b", re.IGNORECASE)


def needing_attention(evidence: list[dict[str, Any]]) -> int:
    """How many different residents the evidence shows as red or amber (overdue or due)."""
    names: set[str] = set()
    for item in evidence:
        name = item.get("name") or item.get("resident")
        if not name:
            continue
        light = str(item.get("traffic_light", "")).lower()
        if light in ("red", "amber") or (not light and _NEEDS.search(str(item.get("fact", "")))):
            names.add(str(name).lower())
    return len(names)


def _text_of(item: dict[str, Any]) -> str:
    return json.dumps(item, ensure_ascii=False, default=str)


def _residents(evidence: list[dict[str, Any]]) -> dict[str, str]:
    """Resident id -> name, from the evidence items that carry both."""
    out: dict[str, str] = {}
    for item in evidence:
        rid, name = item.get("resident_id"), item.get("name") or item.get("resident")
        if rid and name and str(rid).isdigit():
            out[str(rid)] = str(name)
    return out


def _named(name: str, text: str) -> bool:
    words = [w for w in re.findall(r"[A-Za-z'-]+", name) if w.lower() not in _TITLES]
    return any(re.search(rf"\b{re.escape(w)}\b", text) for w in words[:1]) if words else False


def subject(text: str, evidence: list[dict[str, Any]]) -> tuple[str, str] | None:
    """The one resident the answer is about (id, name), or None."""
    residents = _residents(evidence)
    ids = {p.split(":")[-1] for p in _TOKEN.findall(text) if p.split(":")[-1].isdigit()}
    ids |= {rid for rid, name in residents.items() if _named(name, text)}
    if not ids and len(residents) == 1:
        # 17/12/2026: "Show Agnes's latest observations" was answered "The latest entries are from
        # 27/11/2026." with a table - no name, so no chart. When every record is one resident's, the
        # answer is about them.
        ids = set(residents)
    if len(ids) != 1:
        return None
    rid = next(iter(ids))
    return rid, residents.get(rid, "")


def _about(item: dict[str, Any], rid: str, name: str) -> bool:
    return str(item.get("resident_id", "")) == rid or (bool(name) and item.get("resident") == name)


def _keyword(label: str) -> str:
    return re.sub(r"\s*\(.*\)\s*$", "", label or "").strip()


def with_companions(
    text: str, metrics: list[Any], cards: dict[str, str], evidence: list[dict[str, Any]]
) -> str:
    kinds = {p.split(":")[0] for p in _TOKEN.findall(text)}
    if (
        "attention" in cards
        and not kinds & set(_SEVERAL)
        and attention_rows(text) >= 2
        and attention_rows(text) * 2 >= needing_attention(evidence)
        and subject(text, evidence) is None
    ):
        return text.rstrip() + "\n\n[[attention]]"
    if kinds & set(_SEVERAL):
        return text
    who = subject(text, evidence)
    if who is None:
        return text
    rid, name = who
    mine = [_text_of(i) for i in evidence if _about(i, rid, name)]
    present = set(_TOKEN.findall(text))
    top: list[str] = []
    if (
        "allergy:<id>" in cards
        and f"allergy:{rid}" not in present
        and _DIET_WORDS.search(text)
        and any("Diet and Fluid Notification" in t for t in mine)
    ):
        top.append(f"[[allergy:{rid}]]")
    if (
        "must:<id>" in cards
        and f"must:{rid}" not in present
        and _MUST_WORDS.search(text)
        and any(re.search(r"\bMUST\b", t) for t in mine)
    ):
        top.append(f"[[must:{rid}]]")
    charted = {(p.split(":")[-2], p.split(":")[-1]) for p in present if p.startswith("chart:")}
    bottom: list[str] = []
    for m in metrics:
        if getattr(m, "scope", "resident") != "resident" or (m.metric, rid) in charted:
            continue
        word = _keyword(m.label or "")
        if not word or not re.search(rf"\b{re.escape(word)}\b", text, re.IGNORECASE):
            continue
        reading = re.compile(rf"{re.escape(word)}[^:\"]{{0,30}}:\s*\d", re.IGNORECASE)
        if sum(len(reading.findall(t)) for t in mine) >= 2:
            kind = "line" if "line" in (m.types or ["line"]) else m.types[0]
            bottom.append(f"[[chart:{kind}:{m.metric}:{rid}]]")
    if not top and not bottom:
        return text
    parts = ["\n".join(top), text.strip(), "\n".join(bottom)]
    return "\n\n".join(p for p in parts if p)
