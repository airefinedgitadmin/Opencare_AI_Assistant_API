"""Guardrails around the AI: before the agents see the question, and on every answer.

On the answer (deterministic, no AI):
- labels: a citation to a label no tool returned is removed;
- identifiers: dates of birth, NHS / CHI / National Insurance numbers, phone numbers and email
  addresses are replaced with "[not shown]";
- numbers: every value in the answer (a decimal, a value with a unit, a number of 13 or more)
  must appear in the evidence, the question or the general information - anything else is
  listed for the writer to correct (the repair pass), never shown unchecked;
- charts and cards: only those Open Care offers, for ids the agents really saw (check_tokens).
"""

import re
from dataclasses import dataclass, field
from typing import Any

_CITATION = re.compile(r"\[(S\d+(?:\s*,\s*S\d+)*)\]")
_TOKEN = re.compile(r"\[\[[^\]\n]*\]\]")
_LINK = re.compile(r"\]\([^)]*\)")
_MD_LINK = re.compile(r"(?<!!)\[([^\]\n]+)\]\(([^)\s]*)\)")
_DATE = re.compile(r"\b\d{1,2}/\d{1,2}(?:/\d{2,4})?\b|\b\d{4}-\d{2}-\d{2}\b")
_TIME = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b")
_LIST_MARKER = re.compile(r"(?m)^\s*\d+[.)]\s")
# A number, also at the end of a sentence ("BMI 19.7."), not part of a word or an id.
_NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?(?!\w|\.\d)")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

_IDENTIFIERS = [
    # NHS / CHI: 10 digits, often 3-3-4
    re.compile(r"\b\d{3}[ -]?\d{3}[ -]?\d{4}\b"),
    # National Insurance number
    re.compile(r"\b[A-CEGHJ-PR-TW-Z]{2}\s?\d{2}\s?\d{2}\s?\d{2}\s?[A-D]\b", re.IGNORECASE),
    # UK phone numbers
    re.compile(r"(?:\+44\s?|\b0)\d{2,4}[\s-]?\d{3,4}[\s-]?\d{3,4}\b"),
    # email addresses
    re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
    # a date of birth written as such
    re.compile(r"(?i)\b(?:date of birth|d\.?o\.?b\.?|born(?: on)?)[ \t]*[:\-]?[ \t]*[^\s\x00]+"),
]
NOT_SHOWN = "[not shown]"


def clean_question(question: str) -> str:
    """No control characters; at most 4,000 characters."""
    return _CONTROL.sub("", question).strip()[:4000]


@dataclass
class GuardResult:
    markdown: str
    dropped_labels: list[str] = field(default_factory=list)
    redacted: int = 0
    unsupported: list[str] = field(default_factory=list)

    @property
    def needs_repair(self) -> bool:
        return bool(self.unsupported)


def _labels(markdown: str, known: set[str], dropped: list[str]) -> str:
    def keep(m: re.Match[str]) -> str:
        labels = [x.strip() for x in m.group(1).split(",")]
        ok = [x for x in labels if x in known]
        dropped.extend(x for x in labels if x not in known)
        return f"[{', '.join(ok)}]" if ok else ""

    return _CITATION.sub(keep, markdown)


def _redact(markdown: str) -> tuple[str, int]:
    count = 0
    # Tokens ([[chart:bp:81340]]) and links carry ids, never identifiers: leave them alone.
    protected: list[str] = []

    def hold(m: re.Match[str]) -> str:
        protected.append(m.group(0))
        return f"\x00{len(protected) - 1}\x00"

    text = _LINK.sub(hold, _TOKEN.sub(hold, markdown))
    for pattern in _IDENTIFIERS:
        text, n = pattern.subn(NOT_SHOWN, text)
        count += n
    text = re.sub(r"\x00(\d+)\x00", lambda m: protected[int(m.group(1))], text)
    return text, count


def _values(markdown: str) -> list[str]:
    """The numbers in the answer that state a value (not dates, times, list markers or ids)."""
    text = _TOKEN.sub(" ", markdown)
    text = _CITATION.sub(" ", text)
    text = _LINK.sub(" ", text)
    text = _DATE.sub(" ", text)
    text = _TIME.sub(" ", text)
    text = _LIST_MARKER.sub(" ", text)
    out = []
    for m in _NUMBER.finditer(text):
        raw = m.group(0)
        plain = raw.replace(",", "")
        try:
            value = float(plain)
        except ValueError:
            continue
        if "." in plain or value >= 13:
            out.append(raw)
    return out


def _supported(value: str, haystack: str) -> bool:
    plain = value.replace(",", "")
    variants = {value, plain}
    if "." in plain:
        variants.add(plain.rstrip("0").rstrip("."))
    elif plain.isdigit() and len(plain) > 3:
        variants.add(f"{int(plain):,}")
    return any(re.search(rf"(?<![\d.]){re.escape(v)}(?![\d])", haystack) for v in variants if v)


def _known_id(value: str, evidence_text: str, on_screen: str | None) -> bool:
    """A resident id or chart id the agents really saw (in the evidence), or the one on screen."""
    if on_screen and value == on_screen:
        return True
    found = re.search(rf"(?<![\w]){re.escape(value)}(?![\w])", evidence_text)
    return bool(value) and found is not None


def check_tokens(
    markdown: str,
    metrics: list[Any],
    cards: dict[str, str],
    evidence_text: str,
    on_screen: str | None = None,
) -> tuple[str, list[str]]:
    """Guardrail on the charts and cards in an answer: a chart must be a metric Open Care offers,
    in a type that metric has (else its first type), for an id the evidence holds (a resident,
    "home" or a statistics result); a card must be one Open Care offers. Anything else is removed,
    never guessed at. How-to cards are checked by Open Care against its guides."""
    by_metric = {m.metric: m for m in metrics}
    card_keys = [k.split(":") for k in cards]
    dropped: list[str] = []

    def chart(parts: list[str]) -> str | None:
        if len(parts) == 3:
            parts = [parts[0], "", parts[1], parts[2]]
        if len(parts) != 4 or parts[2] not in by_metric:
            return None
        m = by_metric[parts[2]]
        kind = parts[1] if not parts[1] or parts[1] in m.types or not m.types else m.types[0]
        ident = parts[3]
        ok = (m.scope == "home" and ident == "home") or _known_id(ident, evidence_text, on_screen)
        if not ok:
            return None
        return ":".join(["chart", kind, parts[2], ident] if kind else ["chart", parts[2], ident])

    def card(parts: list[str]) -> str | None:
        for key in card_keys:
            if len(key) != len(parts):
                continue
            if all(k == p or (k == "<id>" and p.isdigit()
                              and _known_id(p, evidence_text, on_screen))
                   for k, p in zip(key, parts, strict=True)):
                return ":".join(parts)
        return None

    def keep(m: re.Match[str]) -> str:
        inner = m.group(0)[2:-2].strip()
        parts = inner.split(":")
        if parts[0] == "howto":
            return m.group(0)
        fixed = chart(parts) if parts[0] == "chart" else card(parts)
        if fixed is None:
            dropped.append(inner)
            return ""
        return f"[[{fixed}]]"

    def link(m: re.Match[str]) -> str:
        # A link is kept only when its address came from the evidence (a resident's record, a
        # reason's screen, a how-to screen); anything else is shown as its text, never followed.
        label, url = m.group(1), m.group(2).strip()
        if url and url in evidence_text:
            return m.group(0)
        dropped.append(f"link:{url}")
        return label

    text = _TOKEN.sub(keep, markdown)
    text = _MD_LINK.sub(link, text)
    if dropped:
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text, dropped


def check_answer(markdown: str, known_labels: set[str], sources_text: str) -> GuardResult:
    """The answer with unknown labels removed and identifiers hidden, and the values in it that
    nothing in sources_text (evidence + question + general information) supports."""
    dropped: list[str] = []
    text = _labels(markdown, known_labels, dropped)
    text, redacted = _redact(text)
    unsupported = sorted({v for v in _values(text) if not _supported(v, sources_text)})
    return GuardResult(text, dropped, redacted, unsupported)


CARE_SKILL = "care_situation"
_SENTENCE = re.compile(r"(?<=[.!?])\s+|(?<=[.!?]\*\*)\s+")


def care_line_allowed(scope: str, skills: list[str]) -> bool:
    """The nurse-in-charge line belongs to care situations and emergencies only."""
    return scope == "emergency" or CARE_SKILL in skills


def drop_care_line(markdown: str, phrase: str) -> tuple[str, bool]:
    """Removes every sentence holding `phrase` (the nurse-in-charge line) - bold or not - and the
    line it was on when nothing else is left. Returns the text and whether anything went."""
    if not phrase or phrase.lower() not in markdown.lower():
        return markdown, False
    out: list[str] = []
    dropped = False
    for line in markdown.split("\n"):
        if phrase.lower() not in line.lower():
            out.append(line)
            continue
        parts = _SENTENCE.split(line)
        kept = [p for p in parts if phrase.lower() not in p.lower()]
        dropped = True
        rest = " ".join(kept).strip()
        if rest.count("**") % 2:  # the bold was split with the sentence: close it again
            opened = rest.lstrip("#>- ").startswith("**")
            rest = rest + "**" if opened else rest.replace("**", "", 1)
        if rest.replace("*", "").strip():
            out.append(rest)
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()
    return text, dropped
