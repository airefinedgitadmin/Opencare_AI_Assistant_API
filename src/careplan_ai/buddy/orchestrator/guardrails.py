"""Guardrails around the AI: before the agents see the question, and on every answer.

On the answer (deterministic, no AI):
- labels: a citation to a label no tool returned is removed;
- identifiers: dates of birth, NHS / CHI / National Insurance numbers, phone numbers and email
  addresses are replaced with "[not shown]";
- numbers: every value in the answer (a decimal, a value with a unit, a number of 13 or more)
  must appear in the evidence, the question or the general information - anything else is
  listed for the writer to correct (the repair pass), never shown unchecked.
"""

import re
from dataclasses import dataclass, field

_CITATION = re.compile(r"\[(S\d+(?:\s*,\s*S\d+)*)\]")
_TOKEN = re.compile(r"\[\[[^\]\n]*\]\]")
_LINK = re.compile(r"\]\([^)]*\)")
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


def check_answer(markdown: str, known_labels: set[str], sources_text: str) -> GuardResult:
    """The answer with unknown labels removed and identifiers hidden, and the values in it that
    nothing in sources_text (evidence + question + general information) supports."""
    dropped: list[str] = []
    text = _labels(markdown, known_labels, dropped)
    text, redacted = _redact(text)
    unsupported = sorted({v for v in _values(text) if not _supported(v, sources_text)})
    return GuardResult(text, dropped, redacted, unsupported)
