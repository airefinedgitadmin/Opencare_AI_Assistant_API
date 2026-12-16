"""OPENCARE-141 (Dan, 15/12): a care plan is a plan, not advice.

Actions are direct instructions in the present or future ("Staff clean Agnes's denture every
morning and every night.", "Staff will ..."), never advice ("should", "could", "may", "consider",
"try to" ...), and every action says how often or when. Outcomes never use those words either.

The check runs after each draft: a line that fails is sent back to the care plan agent with the
other code checks; if it still fails once the revisions are used up, staff see it with a warning
(WORDING_WARNING_PREFIX) so they edit it before adding.
"""

import re
from functools import lru_cache

from pydantic import ValidationError

from careplan_ai.core.config import Settings, get_settings

# The UI shows every warning starting with this, even where other checks are hidden.
WORDING_WARNING_PREFIX = "Edit before adding:"
NO_FREQUENCY_WARNING = f"{WORDING_WARNING_PREFIX} no frequency - say how often or when."


def advice_warning(words: list[str]) -> str:
    return f"{WORDING_WARNING_PREFIX} reads as advice ({', '.join(words)}) - say what staff do."


@lru_cache(maxsize=8)
def _advice_pattern(words: tuple[str, ...]) -> re.Pattern[str] | None:
    if not words:
        return None
    # A whole word or phrase: "can" is not "can't", "cannot" or "scan"; "try to" is a phrase.
    parts = sorted((r"\s+".join(map(re.escape, w.split())) for w in words), key=len, reverse=True)
    return re.compile(rf"(?<![\w'’-])(?:{'|'.join(parts)})(?![\w'’-])", re.IGNORECASE)


def _setting(name: str) -> object:
    """careplan_banned_words / careplan_require_frequency from settings - or, where settings
    can't be loaded (pure code run on its own, e.g. a unit test), their declared defaults."""
    try:
        return getattr(get_settings(), name)
    except ValidationError:
        info = Settings.model_fields[name]
        return info.default_factory() if info.default_factory else info.default  # type: ignore[call-arg]


def banned_words() -> list[str]:
    words = _setting("careplan_banned_words") or []
    return [str(w).strip().lower() for w in words if str(w).strip()]  # type: ignore[union-attr]


def _banned() -> tuple[str, ...]:
    return tuple(banned_words())


# "May" the month (12 May, May 2026) is not advice.
_MONTH_MAY = re.compile(r"\d\s*$")
_MONTH_MAY_AFTER = re.compile(r"^\s*\d")


def advice_words(text: str) -> list[str]:
    """The banned words in `text`, lower case, in order, each once."""
    pattern = _advice_pattern(_banned())
    if pattern is None or not text:
        return []
    found: list[str] = []
    for m in pattern.finditer(text):
        word = re.sub(r"\s+", " ", m.group(0).lower())
        if word == "may" and m.group(0)[0] == "M" and (
            _MONTH_MAY.search(text[:m.start()]) or _MONTH_MAY_AFTER.search(text[m.end():])
        ):
            continue
        if word not in found:
            found.append(word)
    return found


# "Staff should offer ..." -> "Staff offer ...": with a plural subject the plain verb is already
# the direct instruction, so the advice word can simply go. "should be" becomes "are".
_PLURAL_SUBJECT = r"(staff|carers|care\s+staff|nurses|the\s+care\s+team)"
_MODAL = r"(?:should|could|would|might|may|can)"
_SUBJECT_MODAL_BE = re.compile(
    rf"\b{_PLURAL_SUBJECT}\s+{_MODAL}\s+(?:also\s+)?be\b", re.IGNORECASE
)
_SUBJECT_MODAL = re.compile(
    rf"\b{_PLURAL_SUBJECT}\s+{_MODAL}\s+(?=(?:also\s+)?[a-z])", re.IGNORECASE
)


def directive(text: str) -> str:
    """Takes the advice word out of "Staff should <verb>" - the only rewrite that is always safe.
    Anything else ("Agnes may need ...", "consider ...") is left for the agent or for staff."""
    banned = set(_banned())
    if not text or not ({"should", "could", "would", "might", "may", "can"} & banned):
        return text
    text = _SUBJECT_MODAL_BE.sub(lambda m: f"{m.group(1)} are", text)
    return _SUBJECT_MODAL.sub(lambda m: f"{m.group(1)} ", text)


# How often or when: a frequency, a routine time, a trigger or a time of day.
_FREQUENCY = re.compile(
    r"""\b(?:
        every|each|daily|weekly|fortnightly|monthly|yearly|annually|hourly|nightly
        |twice|once|(?:one|two|three|four|five|six|\d+)\s+times|times\s+a
        |a\s+(?:day|week|month|year)|per\s+(?:day|week|month|hour|shift|night)
        |mornings?|evenings?|afternoons?|nights?|overnight|bedtime|on\s+waking
        |breakfast|lunch|supper|dinner|mealtimes?|meal\s+times|at\s+meals?|with\s+meals?
        |always|at\s+all\s+times|throughout|during|while|whilst
        |when|whenever|if|after|before|until|as\s+soon\s+as|immediately|straight\s+away
        |monday|tuesday|wednesday|thursday|friday|saturday|sunday
        |\d{1,2}(?::\d{2})?\s*(?:am|pm)|\d{1,2}:\d{2}
    )\b""",
    re.IGNORECASE | re.VERBOSE,
)


def has_frequency(text: str) -> bool:
    return bool(text and _FREQUENCY.search(text))


def wording_warnings(text: str, *, action: bool) -> list[str]:
    """Warnings for one line: advice words (actions and outcomes) and, for an action, no
    frequency. Empty when the line reads as a plan."""
    warnings: list[str] = []
    words = advice_words(text)
    if words:
        warnings.append(advice_warning(words))
    if action and _setting("careplan_require_frequency") and not has_frequency(text):
        warnings.append(NO_FREQUENCY_WARNING)
    return warnings


def wording_feedback(kind: str, text: str, warnings: list[str]) -> list[str]:
    """What the care plan agent is told to fix for one line (one entry per warning)."""
    feedback: list[str] = []
    for warning in warnings:
        if warning == NO_FREQUENCY_WARNING:
            feedback.append(
                f"{kind} \"{text[:80]}\" doesn't say how often or when. Add the frequency or "
                "time the records give; if they give none, use the frequency in this pathway's "
                "care standard (K items). Never leave it out."
            )
        else:
            words = ", ".join(advice_words(text)) or "advice words"
            feedback.append(
                f"{kind} \"{text[:80]}\" reads as advice ({words}). Write it as a plan: a "
                "direct instruction in the present or future (\"Staff help Agnes ...\", "
                "\"Staff will ...\"), never " + ", ".join(_banned()) + "."
            )
    return feedback


def is_wording_warning(warning: str) -> bool:
    return warning.startswith(WORDING_WARNING_PREFIX)


def evidence_warnings(warnings: list[str]) -> list[str]:
    """The warnings about evidence (they set confidence); wording warnings don't - the line is
    still grounded, staff only need to reword it."""
    return [w for w in warnings if not is_wording_warning(w)]
