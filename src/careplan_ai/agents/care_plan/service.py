"""Care plan agent session operations - the deck's flow, one function per step.

start      evidence pack in -> drafted, checked suggestion cards out
decide     staff Add / Dismiss (or Undo) one action or outcome
redraft    reword ONE card from the same evidence; nothing else changes
finalize   after the backend saves the care plan: store the per-statement trace
"""

import time
import uuid

from careplan_ai.agents.care_plan import llm
from careplan_ai.agents.care_plan.evidence import (
    build_evidence,
    unanswered_questions,
)
from careplan_ai.agents.care_plan.graph import run_draft
from careplan_ai.agents.care_plan.plan_wording import (
    advice_words,
    directive,
    evidence_warnings,
    is_wording_warning,
    wording_warnings,
)
from careplan_ai.agents.care_plan.prompts import outcome_wording
from careplan_ai.agents.care_plan.read import NOT_RELEVANT
from careplan_ai.agents.care_plan.schemas import (
    ActionCard,
    CardOrigin,
    CardStatus,
    CarePlanSession,
    CarePlanTrace,
    EvidenceItem,
    GenerationInfo,
    ScreenedRecord,
    SessionStatus,
    SessionView,
    SourceType,
    Suggestion,
    TraceStatement,
    VerdictOut,
    outcomes_to_write,
)
from careplan_ai.agents.care_plan.standards import choking_not_recorded, unsupported_thickening
from careplan_ai.agents.care_plan.validation import (
    UNSUPPORTED_NAME_WARNING,
    UNSUPPORTED_NUMBER_WARNING,
    borrowed_terms,
    confidence_for,
    describes_recording,
    detail_warnings,
    repeats_outcome,
    stems,
)
from careplan_ai.agents.care_plan.verify import (
    NOT_VERIFIED_WARNING,
    REJECT,
    overstated_warning,
)
from careplan_ai.api.schemas.agent import DecisionRequest, StartSessionRequest, SubjectOut
from careplan_ai.core.config import get_settings
from careplan_ai.core.exceptions import (
    InvalidRequestError,
    SessionNotFoundError,
    SessionStateError,
)
from careplan_ai.core.logging import get_logger
from careplan_ai.library.service import mark_ai_assisted
from careplan_ai.memory.store import get_session_store, utcnow

logger = get_logger(__name__)

REDRAFT_REJECTED_WARNING = (
    "Redraft discarded: the new wording wasn't confirmed by its sources."
)


def _normalise(text: str) -> str:
    return " ".join(text.split()).casefold()


MAX_UNANSWERED_LISTED = 15


def _notices(
    request: StartSessionRequest, evidence: list[EvidenceItem], *, drafted: bool,
    ignored: int = 0,
) -> list[str]:
    """What staff need to know about the records behind the suggestions."""
    pathway = request.pathway or "this assessment"
    notices: list[str] = []
    answered = any(e.source_type == SourceType.ASSESSMENT for e in evidence)
    if not drafted:
        notices.append(
            "There are no records to suggest care plan actions from yet."
        )
    if not answered:
        notices.append(
            f"{pathway} has no answers yet - complete it first: suggestions are built "
            "from its answers."
        )
    if ignored:
        notices.append(
            f"Placeholder text (e.g. \"test\") left out of {ignored} "
            f"record{'' if ignored == 1 else 's'}."
        )
    unanswered = unanswered_questions(request)
    if unanswered:
        listed = "; ".join(unanswered[:MAX_UNANSWERED_LISTED])
        more = len(unanswered) - MAX_UNANSWERED_LISTED
        notices.append(
            f"Not answered in {pathway}: {listed}" + (f"; and {more} more." if more > 0 else ".")
        )
    return notices


def coverage_notice(
    evidence: list[EvidenceItem], screened: list[ScreenedRecord], omitted: list[str]
) -> str:
    """How much of the resident's record Open Care Buddy read - every draft says so.
    OPENCARE-141: staff see "Open Care Buddy", not "AI"; and care standard steps are not the
    resident's records, so they are not counted."""
    total = sum(1 for e in evidence if e.source_type != SourceType.CARE_STANDARD)
    if omitted:
        return (
            f"Open Care Buddy could not read {len(omitted)} of {total} records - check them "
            "yourself before saving."
        )
    not_relevant = sum(1 for s in screened if s.kind == NOT_RELEVANT)
    read = "the one record" if total == 1 else f"all {total} records"
    return f"Open Care Buddy read {read}." + (
        f" {not_relevant} of them have nothing for this pathway." if not_relevant else ""
    )


def _seconds_since(started: float) -> float:
    return round(time.perf_counter() - started, 3)


async def start_session(request: StartSessionRequest) -> SessionView:
    # OPENCARE-141: every step of a draft is timed and logged ("care_plan_draft_timings"), so the
    # slowest one can be found. The records themselves are loaded from the database by the Java
    # service before this call (it logs that time); here they are turned into evidence.
    started = time.perf_counter()
    dropped: set[str] = set()
    evidence = build_evidence(request, dropped)
    evidence_seconds = _seconds_since(started)
    if not evidence and not unanswered_questions(request) and not dropped:
        raise InvalidRequestError(
            "No evidence to draft from - send the assessment, a previous care plan or a note"
        )
    now = utcnow()

    if not evidence:
        # Only unanswered questions: nothing to draft from, so tell staff which
        # questions to answer instead of calling a model.
        session = CarePlanSession(
            session_id=str(uuid.uuid4()),
            assessment_template_user_id=request.assessment_template_user_id,
            assessment_template_id=request.assessment_template_id,
            pathway=request.pathway,
            organisation_id=request.organisation_id,
            resident_name=request.resident_name,
            created_at=now,
            updated_at=now,
            evidence=[],
            notices=_notices(request, evidence, drafted=False, ignored=len(dropped)),
            generation=GenerationInfo(model_id="none"),
        )
        await get_session_store().save_session(session)
        logger.info("care_plan_session_not_drafted", session_id=session.session_id)
        return SessionView.of(session)

    draft_started = time.perf_counter()
    outcome = await run_draft(
        resident_name=request.resident_name,
        pathway=request.pathway,
        organisation_id=request.organisation_id,
        evidence=evidence,
    )
    draft_seconds = _seconds_since(draft_started)
    result = outcome.result
    session = CarePlanSession(
        session_id=str(uuid.uuid4()),
        assessment_template_user_id=request.assessment_template_user_id,
        assessment_template_id=request.assessment_template_id,
        pathway=request.pathway,
        organisation_id=request.organisation_id,
        resident_name=request.resident_name,
        created_at=now,
        updated_at=now,
        evidence=evidence,
        screened=outcome.screened,
        omitted=outcome.omitted,
        notices=_notices(request, evidence, drafted=True, ignored=len(dropped))
        + [coverage_notice(evidence, outcome.screened, outcome.omitted)]
        + [f"Not carried forward from an earlier care plan (paperwork, not care): \"{text}\""
           for text in result.not_carried]
        + [f"Not carried forward from an earlier care plan (describes the resident, not care): "
           f"\"{text}\"" for text in result.not_actions]
        + result.not_covered
        + [n for n in [choking_not_recorded(evidence, pathway=request.pathway,
                                            resident_name=request.resident_name)] if n],
        risks=result.risks,
        patterns=outcome.patterns,
        not_used=result.not_used,
        cards=result.cards,
        style_examples=outcome.examples,
        generation=GenerationInfo(
            model_id=outcome.model_id,
            fallback_used=outcome.fallback_used,
            invalid_reference_count=result.invalid_reference_count,
            backfilled_count=result.backfilled_count,
            copied_count=result.copied_count,
            example_ids=[e.id for e in outcome.examples],
            revisions=outcome.revisions,
            searches=outcome.searches,
            rejected_count=outcome.rejected,
            verifier_ran=outcome.verifier_ran,
            reader_calls=outcome.reader_calls,
            reader_seconds=outcome.reader_seconds,
        ),
    )
    await get_session_store().save_session(session)
    logger.info(
        "care_plan_draft_timings",
        session_id=session.session_id,
        pathway=request.pathway,
        evidence_items=len(evidence),
        build_evidence_seconds=evidence_seconds,
        **{f"{step}_seconds": seconds for step, seconds in outcome.timings.items()},
        draft_seconds=draft_seconds,
        total_seconds=_seconds_since(started),
    )
    logger.info(
        "care_plan_session_started",
        session_id=session.session_id,
        assessment_template_user_id=session.assessment_template_user_id,
        evidence_items=len(evidence),
        screened=len(session.screened),
        reader_calls=outcome.reader_calls,
        reader_seconds=outcome.reader_seconds,
        omitted=len(session.omitted),
        revisions=outcome.revisions,
        rejected=outcome.rejected,
        verifier_ran=outcome.verifier_ran,
        examples=len(outcome.examples),
        cards=len(session.cards),
        model_id=outcome.model_id,
        fallback_used=outcome.fallback_used,
    )
    return SessionView.of(session)


def _check_evidence(evidence: StartSessionRequest | None, assessment_template_user_id: int) -> None:
    if evidence is None:
        # Agent memory holds no record text: without the evidence pack, every
        # record shows as changed (agents/care_plan/stored.py).
        logger.warning("care_plan_evidence_not_sent")
    elif evidence.assessment_template_user_id != assessment_template_user_id:
        raise InvalidRequestError("The evidence sent is for a different assessment")


async def _load(session_id: str, evidence: StartSessionRequest | None) -> CarePlanSession:
    store = get_session_store()
    subject = await store.session_subject(session_id)
    if subject is None:
        raise SessionNotFoundError("Session not found or expired")
    _check_evidence(evidence, subject[0])
    session = await store.get_session(session_id, evidence)
    if session is None:
        raise SessionNotFoundError("Session not found or expired")
    return session


async def _load_open(session_id: str, evidence: StartSessionRequest | None) -> CarePlanSession:
    session = await _load(session_id, evidence)
    if session.status != SessionStatus.OPEN:
        raise SessionStateError("Session is already finalized")
    return session


async def session_subject(session_id: str) -> SubjectOut:
    """Whose evidence the backend must send with this session's calls."""
    subject = await get_session_store().session_subject(session_id)
    if subject is None:
        raise SessionNotFoundError("Session not found or expired")
    return SubjectOut(assessment_template_user_id=subject[0], evidence_as_of=subject[1])


async def trace_subject(care_plan_id: int) -> SubjectOut:
    subject = await get_session_store().trace_subject(care_plan_id)
    if subject is None:
        raise SessionNotFoundError("No AI trace for this care plan")
    return SubjectOut(assessment_template_user_id=subject[0], evidence_as_of=subject[1])


def _card(session: CarePlanSession, card_id: str) -> ActionCard:
    card = next((c for c in session.cards if c.id == card_id), None)
    if card is None:
        raise SessionNotFoundError(f"Card {card_id} not found in this session")
    return card


async def get_session(session_id: str, evidence: StartSessionRequest | None = None) -> SessionView:
    return SessionView.of(await _load(session_id, evidence))


def _apply_text(target: Suggestion, text: str | None) -> None:
    if text is None or not text.strip():
        return
    target.text = text.strip()
    target.edited = _normalise(target.text) != _normalise(target.original_text)


async def decide(session_id: str, card_id: str, request: DecisionRequest) -> SessionView:
    session = await _load_open(session_id, request.evidence)
    card = _card(session, card_id)

    if request.target == "action":
        if request.decision == "add":
            _apply_text(card, request.text)
            card.status = CardStatus.ADDED
            if card.outcome is not None and card.outcome.status == CardStatus.NOT_APPLICABLE:
                card.outcome.status = CardStatus.PENDING
        elif request.decision == "dismiss":
            card.status = CardStatus.DISMISSED
            # Deck slide 13: a dismissed action gets no outcome.
            if card.outcome is not None:
                card.outcome.status = CardStatus.NOT_APPLICABLE
        else:  # reset (Undo)
            card.status = CardStatus.PENDING
            if card.outcome is not None:
                card.outcome.status = CardStatus.PENDING
    else:
        outcome = card.outcome
        if outcome is None:
            raise SessionStateError(f"Card {card_id} has no suggested outcome")
        # Deck slide 13: outcomes only appear once their action is added.
        if card.status != CardStatus.ADDED:
            raise SessionStateError("Add the action before deciding its outcome")
        if request.decision == "add":
            _apply_text(outcome, request.text)
            outcome.status = CardStatus.ADDED
        elif request.decision == "dismiss":
            outcome.status = CardStatus.DISMISSED
        else:
            outcome.status = CardStatus.PENDING

    session.updated_at = utcnow()
    await get_session_store().save_session(session)
    return SessionView.of(session)


async def write_outcomes(
    session_id: str, evidence: StartSessionRequest | None = None
) -> SessionView:
    """The outcome step (deck slide 13): outcomes are written only for actions
    staff have added, when staff open the Outcome field - one call for all of
    them, then the same code checks and the verifier agent as everything else.
    A rejected outcome is simply not offered."""
    started = time.perf_counter()
    session = await _load_open(session_id, evidence)
    cards = [c for c in session.cards if c.id in set(outcomes_to_write(session))]
    if not cards:
        return SessionView.of(session)
    # OPENCARE-141: time in the outcome model and the verifier, logged with the total.
    step_seconds = {"write": 0.0, "verify": 0.0}

    by_id = {e.id: e for e in session.evidence}
    # Previous outcomes for this pathway are useful wording for the new goal.
    previous_outcomes = [e for e in session.evidence if e.id.startswith("O")]
    quotes: dict[str, list[EvidenceItem]] = {}
    for card in cards:
        own = [by_id[i] for i in card.evidence_ids if i in by_id]
        quotes[card.id] = own + [e for e in previous_outcomes if e not in own]
    context = [s for s in (session.resident_name, session.pathway) if s]
    # Wording the outcome rules give for this pathway ("weight stays stable by the next review")
    # is the rules' own, not copied from a style example.
    resident_stems = stems(
        [e.text for e in session.evidence] + context + [outcome_wording(session.pathway)]
    )
    example_stems = stems([e.text for e in session.style_examples])

    card_by_id = {c.id: c for c in cards}
    # Outcome (keyed by the action it sits under) -> every action it measures.
    links: dict[str, list[str]] = {}
    # OPENCARE-98: outcomes already offered or kept on other actions of this plan - a later call
    # (for actions added since) must not repeat them ("no further falls" twice).
    earlier = tuple(
        c.outcome.text for c in session.cards
        if c.id not in card_by_id and c.outcome is not None and c.outcome.text
        and c.outcome.status in (CardStatus.PENDING, CardStatus.ADDED)
    )
    # Only the flagged risks the actions being written answer: a risk no added action covers
    # would otherwise be forced into an outcome under an unrelated action.
    answered = {i for c in cards for i in c.evidence_ids}
    risks_for_these = [r for r in session.risks if r.evidence_id in answered]

    async def attempt(
        todo: list[ActionCard], feedback: dict[str, str], taken: set[str],
        taken_texts: tuple[str, ...] = (),
    ) -> tuple[dict[str, Suggestion], dict[str, VerdictOut] | None]:
        """Write -> code checks -> verifier, for these cards. One outcome per need, not per
        action: each sits under the action it measures most directly (`ref`), and an action
        that only supports another outcome gets none. `taken`: outcome texts already kept."""
        write_started = time.perf_counter()
        out = await llm.write_outcomes(
            resident_name=session.resident_name,
            actions=[(c.id, c.text, quotes[c.id]) for c in todo],
            examples=session.style_examples,
            feedback=feedback,
            pathway=session.pathway,
            risks=risks_for_these,
        )
        step_seconds["write"] += time.perf_counter() - write_started
        in_todo = [c.id for c in todo]
        # On a rewrite only the rejected outcomes are replaced; the rest is context.
        leads = set(feedback) or set(in_todo)
        drafts: dict[str, Suggestion] = {}
        seen = set(taken)
        # OPENCARE-98: outcomes already kept, to stop near-repeats and a goal set twice.
        kept_texts = list(taken_texts)
        for o in out.outcomes:
            refs = [r for r in dict.fromkeys(r.strip() for r in [o.ref, *o.also_measures])
                    if r in in_todo]
            lead = next((r for r in refs if r in leads and r not in drafts), None)
            text = " ".join(o.text.split())
            if lead is None or not text or _normalise(text) in seen:
                continue  # no action of this plan to sit under, or said already
            if describes_recording(text) or repeats_outcome(text, kept_texts):
                continue  # a record, not a result; or the same result again
            if unsupported_thickening(text, session.evidence, session.pathway) is not None:
                # Retest 28/11 (Nell): "drinks only thickened fluids" with no record saying so.
                logger.info("care_plan_outcome_unsupported_thickening", session_id=session_id)
                continue
            measured = [card_by_id[r] for r in refs]
            allowed = {e.id for c in measured for e in quotes[c.id]}
            ids = [i for i in dict.fromkeys(o.evidence_ids) if i in allowed]
            ids = ids or card_by_id[lead].evidence_ids
            sources = [by_id[i].text for i in allowed] + [by_id[i].label for i in allowed]
            sources += [c.text for c in measured] + context
            if borrowed_terms(text, source_stems=resident_stems, example_stems=example_stems):
                continue
            warnings = detail_warnings(text, sources)
            seen.add(_normalise(text))
            kept_texts.append(text)
            links[lead] = refs
            # OPENCARE-141: an outcome never reads as advice ("may", "should") - see below.
            drafts[lead] = Suggestion(text=text, original_text=text, evidence_ids=ids,
                                      warnings=warnings + wording_warnings(text, action=False),
                                      confidence=confidence_for(ids, by_id, warnings))
        if not drafts or not get_settings().agent_verify:
            return drafts, None
        verify_started = time.perf_counter()
        try:
            verified = await llm.verify_statements(
                resident_name=session.resident_name,
                statements=[(f"{cid}.outcome", s.text, linked_quotes(cid))
                            for cid, s in drafts.items()],
            )
        except Exception as exc:  # noqa: BLE001 - mark not verified rather than fail
            logger.warning("care_plan_outcome_verifier_failed", error=type(exc).__name__)
            return drafts, None
        finally:
            step_seconds["verify"] += time.perf_counter() - verify_started
        return drafts, {v.ref.strip(): v for v in verified.verdicts}

    def linked_quotes(lead: str) -> list[EvidenceItem]:
        """The quotes of every action the outcome measures (no repeats)."""
        merged: dict[str, EvidenceItem] = {}
        for cid in links.get(lead, [lead]):
            merged.update((e.id, e) for e in quotes[cid])
        return list(merged.values())

    drafts, verdicts = await attempt(cards, {}, {_normalise(t) for t in earlier}, earlier)
    if not drafts:
        # OPENCARE-119: nothing came back (or nothing passed the checks) - tried once more.
        logger.info("care_plan_outcomes_empty_retry", session_id=session_id, actions=len(cards))
        drafts, verdicts = await attempt(cards, {}, {_normalise(t) for t in earlier}, earlier)
    # An outcome the verifier rejects is rewritten once, with its reason.
    retry = {
        c.id: f"{drafts[c.id].text} - {verdicts[f'{c.id}.outcome'].reason}"
        for c in cards
        if verdicts and c.id in drafts and f"{c.id}.outcome" in verdicts
        and verdicts[f"{c.id}.outcome"].verdict in REJECT
    }
    # OPENCARE-141: so is an outcome that reads as advice - rewritten once; if the rewrite still
    # does, it is offered with a warning for staff to edit.
    for c in cards:
        words = advice_words(drafts[c.id].text) if c.id in drafts else []
        if words and c.id not in retry:
            retry[c.id] = (f"{drafts[c.id].text} - reads as advice ({', '.join(words)}); state "
                           "the result, checkable by the review date")
    if retry:
        involved = {cid for lead in retry for cid in links.get(lead, [lead])}
        kept_texts = earlier + tuple(s.text for cid, s in drafts.items() if cid not in retry)
        kept = {_normalise(t) for t in kept_texts}
        again, again_verdicts = await attempt(
            [c for c in cards if c.id in involved], retry, kept, kept_texts
        )
        drafts.update(again)
        if verdicts is not None:
            if again_verdicts is None:  # rewrites couldn't be verified
                for cid in retry:
                    verdicts.pop(f"{cid}.outcome", None)
            else:
                verdicts.update(again_verdicts)

    for card in cards:
        card.outcome_attempted = True
        outcome = drafts.get(card.id)
        if outcome is None:
            continue
        verdict = None if verdicts is None else verdicts.get(f"{card.id}.outcome")
        if verdict is not None and verdict.verdict in REJECT:
            continue  # still unsupported after a rewrite: not offered
        if verdict is None:
            outcome.verification = "not_verified"
            outcome.warnings.append(NOT_VERIFIED_WARNING)
        elif verdict.verdict == "supported":
            outcome.verification = "supported"
        else:
            outcome.verification = "overstated"
            outcome.warnings.append(overstated_warning(verdict.reason.strip()))
        if outcome.warnings:
            outcome.confidence = confidence_for(outcome.evidence_ids, by_id,
                                                evidence_warnings(outcome.warnings))
        card.outcome = outcome

    offered = sum(1 for c in cards if c.outcome is not None)
    if not drafts:
        # OPENCARE-119: still nothing written - the actions stay waiting for outcomes, so staff see
        # "couldn't write outcomes" with Try again (which calls only this step, keeping the
        # actions). An outcome the verifier rejected is a decision, not a failure: not reopened.
        for card in cards:
            card.outcome_attempted = False
    session.updated_at = utcnow()
    await get_session_store().save_session(session)
    logger.info("care_plan_outcomes_written", session_id=session_id, actions=len(cards),
                offered=offered)
    logger.info("care_plan_outcome_timings", session_id=session_id, actions=len(cards),
                write_seconds=round(step_seconds["write"], 3),
                verify_seconds=round(step_seconds["verify"], 3),
                total_seconds=_seconds_since(started))
    return SessionView.of(session)


async def _verify_one(resident_name: str | None, text: str, quotes: list[EvidenceItem]) -> str:
    try:
        out = await llm.verify_statements(
            resident_name=resident_name, statements=[("S1", text, quotes)]
        )
    except Exception as exc:  # noqa: BLE001 - unverifiable wording is simply not accepted
        logger.warning("care_plan_redraft_verifier_failed", error=type(exc).__name__)
        return "not_verified"
    verdict = next((v for v in out.verdicts if v.ref.strip() == "S1"), None)
    return verdict.verdict if verdict is not None else "not_verified"


async def redraft(
    session_id: str, card_id: str, target: str, pack: StartSessionRequest | None = None
) -> SessionView:
    """New wording for one action or outcome, from exactly the same evidence.

    Every other card is untouched. If the new wording introduces a number that
    isn't in the sources, it is discarded and the current wording kept."""
    session = await _load_open(session_id, pack)
    card = _card(session, card_id)
    suggestion: Suggestion
    if target == "outcome":
        if card.outcome is None:
            raise SessionStateError(f"Card {card_id} has no suggested outcome")
        suggestion = card.outcome
    else:
        suggestion = card
    if suggestion.status in (CardStatus.DISMISSED, CardStatus.NOT_APPLICABLE):
        raise SessionStateError("Dismissed suggestions can't be redrafted")

    by_id = {e.id: e for e in session.evidence}
    evidence: list[EvidenceItem] = [by_id[i] for i in suggestion.evidence_ids if i in by_id]
    if target == "outcome":
        # An outcome may restate its action, so the action's evidence counts too.
        evidence += [
            by_id[i] for i in card.evidence_ids if i in by_id and i not in suggestion.evidence_ids
        ]

    new_text = await llm.generate_redraft(
        resident_name=session.resident_name,
        target=target,
        current_text=suggestion.text,
        earlier_wordings=suggestion.wording_history,
        evidence=evidence,
        action_text=card.text if target == "outcome" else None,
        examples=session.style_examples,
    )

    sources = [e.text for e in evidence] + [e.label for e in evidence]
    sources += [suggestion.text] + [s for s in (session.resident_name, session.pathway) if s]
    if target == "outcome":
        sources.append(card.text)
    borrowed = bool(new_text) and borrowed_terms(
        new_text,
        source_stems=stems(sources + [e.text for e in session.evidence]),
        example_stems=stems([e.text for e in session.style_examples]),
    )
    if new_text and target != "outcome":
        new_text = directive(new_text)  # OPENCARE-141: "Staff should <verb>" -> "Staff <verb>"
    rejected = not new_text or bool(borrowed) or bool(detail_warnings(new_text, sources))
    verification = "not_verified"
    if not rejected and get_settings().agent_verify:
        # The verifier agent checks the new wording against the same quotes;
        # only a supported wording replaces the current one.
        verification = await _verify_one(session.resident_name, new_text, evidence)
        rejected = verification != "supported"
    if rejected:
        if REDRAFT_REJECTED_WARNING not in suggestion.warnings:
            suggestion.warnings.append(REDRAFT_REJECTED_WARNING)
        logger.warning("care_plan_redraft_rejected", session_id=session_id, card_id=card_id,
                       verification=verification)
    else:
        suggestion.wording_history.append(suggestion.text)
        suggestion.text = new_text
        suggestion.original_text = new_text
        suggestion.edited = False
        suggestion.warnings = [
            w for w in suggestion.warnings
            if w not in (REDRAFT_REJECTED_WARNING, UNSUPPORTED_NUMBER_WARNING,
                         UNSUPPORTED_NAME_WARNING, NOT_VERIFIED_WARNING)
            and not w.startswith("May say more than its sources do")
            and not is_wording_warning(w)
        ]
        # OPENCARE-141: the new wording is checked again - advice words, and a frequency for an
        # action.
        suggestion.warnings += wording_warnings(new_text, action=target != "outcome")
        suggestion.verification = verification
        if verification != "supported":
            suggestion.warnings.append(NOT_VERIFIED_WARNING)
        suggestion.confidence = confidence_for(suggestion.evidence_ids, by_id,
                                               evidence_warnings(suggestion.warnings))
        if isinstance(suggestion, ActionCard) and suggestion.origin == CardOrigin.SOURCE_TEXT:
            suggestion.origin = CardOrigin.AI

    session.updated_at = utcnow()
    await get_session_store().save_session(session)
    return SessionView.of(session)


async def finalize(
    session_id: str, care_plan_id: int, evidence: StartSessionRequest | None = None
) -> CarePlanTrace:
    """Called after the backend has saved the care plan. Stores, per added
    statement, its final text (encrypted) and references to the evidence behind it."""
    session = await _load_open(session_id, evidence)
    by_id = {e.id: e for e in session.evidence}

    statements: list[TraceStatement] = []
    for card in session.cards:
        if card.status != CardStatus.ADDED:
            continue
        statements.append(
            TraceStatement(
                card_id=card.id,
                field="action",
                text=card.text,
                origin=card.origin,
                edited=card.edited,
                confidence=card.confidence,
                verification=card.verification,
                evidence=[by_id[i] for i in card.evidence_ids if i in by_id],
            )
        )
        if card.outcome is not None and card.outcome.status == CardStatus.ADDED:
            statements.append(
                TraceStatement(
                    card_id=card.id,
                    field="outcome",
                    text=card.outcome.text,
                    origin=card.origin,
                    edited=card.outcome.edited,
                    confidence=card.outcome.confidence,
                    verification=card.outcome.verification,
                    evidence=[by_id[i] for i in card.outcome.evidence_ids if i in by_id],
                )
            )

    not_used_ids = {n.evidence_id for n in session.not_used}
    not_used_ids |= {n.superseded_by for n in session.not_used}
    trace = CarePlanTrace(
        care_plan_id=care_plan_id,
        session_id=session.session_id,
        assessment_template_user_id=session.assessment_template_user_id,
        pathway=session.pathway,
        created_at=utcnow(),
        evidence_as_of=session.created_at,
        model_id=session.generation.model_id,
        statements=statements,
        not_used=session.not_used,
        not_used_evidence=[e for e in session.evidence if e.id in not_used_ids],
        example_ids=session.generation.example_ids,
        omitted_count=len(session.omitted),
        not_relevant_count=sum(1 for s in session.screened if s.kind == NOT_RELEVANT),
    )
    store = get_session_store()
    await store.save_trace(trace)
    await mark_ai_assisted(
        session.organisation_id, care_plan_id, edited=any(s.edited for s in statements)
    )
    session.status = SessionStatus.FINALIZED
    session.care_plan_id = care_plan_id
    session.updated_at = utcnow()
    await store.save_session(session)
    logger.info(
        "care_plan_session_finalized",
        session_id=session_id,
        care_plan_id=care_plan_id,
        statements=len(statements),
    )
    return trace


async def get_trace(
    care_plan_id: int, evidence: StartSessionRequest | None = None
) -> CarePlanTrace:
    store = get_session_store()
    subject = await store.trace_subject(care_plan_id)
    if subject is None:
        raise SessionNotFoundError("No AI trace for this care plan")
    _check_evidence(evidence, subject[0])
    trace = await store.get_trace(care_plan_id, evidence)
    if trace is None:
        raise SessionNotFoundError("No AI trace for this care plan")
    return trace
