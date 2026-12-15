"""The agentic Buddy's /buddy/agent/step contract.

Java runs the loop: it sends the question and what the tools found so far, this service either
asks for more tool calls or answers. Java runs every tool itself, as the signed-in user; this
service never reads Open Care data. Each record a tool returns has a label (S1, S2 ...) and the
answer cites those labels; Java turns them into the answer's sources.
"""

from typing import Any, Literal

from pydantic import BaseModel, Field

from careplan_ai.buddy.schemas import BuddyTurn, BuddyUser, ChartMetric


class AgentStepRequest(BaseModel):
    request_id: str = Field(min_length=1)
    user: BuddyUser
    now: str = Field(pattern=r"^\d{2}/\d{2}/\d{4} \d{2}:\d{2}$")
    screen: str = ""
    question: str = Field(min_length=1)
    history: list[BuddyTurn] = Field(default_factory=list)
    step: int = Field(default=1, ge=1)
    # The last step: answer from the evidence, ask for nothing more.
    must_answer: bool = False
    # Streamed (/buddy/agent/step/stream): progress keeps the connection open, so reading a long
    # period may take longer (CAREPLAN_AI_BUDDY_AGENT_STREAM_STEP_SECONDS).
    streamed: bool = False
    # The tools Java offers (a tool it doesn't list is never asked for).
    tools: list[str] = Field(default_factory=list)
    # What earlier steps kept (compacted here, carried by Java between steps).
    evidence: list[dict[str, Any]] = Field(default_factory=list)
    # The results of the calls asked for in the previous step: {id, name, args, result}.
    new_results: list[dict[str, Any]] = Field(default_factory=list)
    calls_made: list[dict[str, Any]] = Field(default_factory=list)
    # The charts and cards Open Care can draw: the AI chooses from these for the answer.
    chart_metrics: list[ChartMetric] = Field(default_factory=list)
    cards: dict[str, str] = Field(default_factory=dict)


class AgentCall(BaseModel):
    id: str
    name: str
    args: dict[str, Any] = Field(default_factory=dict)


class AgentStepResponse(BaseModel):
    action: Literal["tools", "answer"]
    calls: list[AgentCall] = Field(default_factory=list)
    # A short line for the chat while it works ("Reading Agnes's notes").
    progress: str = ""
    evidence: list[dict[str, Any]] = Field(default_factory=list)
    answer_markdown: str | None = None
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0


# --- the tools the planner may call (Java runs them; names map to Java's) ----------------------
# Dates are dd/MM/yyyy. "resident" is a name or an id from find_residents. Without a resident a
# look-up covers every resident at the home.


class FindResidents(BaseModel):
    """Residents at the home: id, name and status. Use to find who someone is, or everyone."""

    name: str | None = Field(default=None, description="All or part of a name; empty = everyone")
    include_discharged: bool = Field(default=False, description="Also recently discharged")


class ResidentProfile(BaseModel):
    """A resident's profile: GP, next of kin, DNACPR, AWI, likes to be called, admission date,
    critical information."""

    resident: str


class Notes(BaseModel):
    """Notes (Carer, Nursing, Review, Daily, Relative...) newest first, with who wrote them."""

    resident: str | None = Field(default=None, description="Name or id; empty = every resident")
    from_date: str | None = Field(default=None, description="dd/MM/yyyy")
    to_date: str | None = Field(default=None, description="dd/MM/yyyy")
    days: int | None = Field(default=None, description="The last N days, when no dates are given")
    note_type: str | None = Field(default=None, description="e.g. Nursing, Carer, Review")
    contains: str | None = Field(default=None, description="Only notes with this text")
    limit: int | None = None


class ChartEntries(BaseModel):
    """Chart entries (TPR, Fluid, Food, Falls Diary, Positional Change, ABC, Body Map...)."""

    resident: str | None = Field(default=None, description="Name or id; empty = every resident")
    chart: str | None = Field(default=None, description="Part of the chart name, e.g. Falls Diary")
    from_date: str | None = None
    to_date: str | None = None
    days: int | None = None
    contains: str | None = None
    limit: int | None = None


class Assessments(BaseModel):
    """The latest completed assessment per pathway (MUST, Falls, Waterlow, Choking, Diet and
    Fluid Notification...) with score, next review and answers."""

    resident: str | None = Field(default=None, description="Name or id; empty = every resident")
    pathway: str | None = Field(default=None, description="Part of the assessment name")
    with_answers: bool = True
    limit: int | None = None


class CarePlans(BaseModel):
    """A resident's latest care plan per pathway: actions and outcomes."""

    resident: str
    pathway: str | None = None


class TasksAndTrafficLights(BaseModel):
    """Traffic lights (Red/Amber/Green) with the reasons, and what is overdue or due now."""

    resident: str | None = Field(default=None, description="Name or id; empty = every resident")


class HomeDocuments(BaseModel):
    """The home's own procedures and policies (Buddy knowledge) and Best Practice Guidance
    titles that fit a topic."""

    query: str


class MyDevelopment(BaseModel):
    """The signed-in user's own figures for a period: assessments, care plans, chart entries,
    notes, notifications. Never another staff member's or the team's figures."""

    from_date: str | None = None
    to_date: str | None = None


class ChartSummary(BaseModel):
    """Exact figures over EVERY chart entry in a period, worked out by Open Care: per resident,
    chart and day / week / month, the number of entries and each reading's min, max, average,
    first and last. Use for trends and long periods (a month, a year)."""

    resident: str | None = Field(default=None, description="Name or id; empty = every resident")
    chart: str | None = Field(default=None, description="Part of the chart name, e.g. TPR, Fluid")
    from_date: str | None = None
    to_date: str | None = None
    days: int | None = None
    group: str | None = Field(default=None, description="day, week or month; empty = by length")


class NotesSummary(BaseModel):
    """EVERY note in a period counted per resident, type and day / week / month. Use with Notes
    to see how much was written and when, over long periods."""

    resident: str | None = Field(default=None, description="Name or id; empty = every resident")
    from_date: str | None = None
    to_date: str | None = None
    days: int | None = None
    group: str | None = Field(default=None, description="day, week or month; empty = by length")


class AssessmentHistory(BaseModel):
    """EVERY completed assessment in a period (not only the latest), newest first, with scores -
    e.g. each monthly MUST or Waterlow over a year, to show change."""

    resident: str | None = Field(default=None, description="Name or id; empty = every resident")
    pathway: str | None = Field(default=None, description="Part of the assessment name")
    from_date: str | None = None
    to_date: str | None = None
    days: int | None = None
    with_answers: bool = False


class HowTo(BaseModel):
    """How to do something in Open Care ("add a note", "record TPR", "report a fall"): the
    home's how-to guides that fit - steps, click path, the card with screenshots and a direct
    link to the screen (for the resident when one is given)."""

    topic: str | None = Field(default=None, description="What they want to do; empty = list all")
    resident: str | None = Field(default=None, description="Name or id, for a link to their screen")


class StatsFilters(BaseModel):
    user: str = Field(default="me", description="me, any (the whole home), or a staff user_id")
    resident_id: int | None = None
    event_type: str | None = Field(
        default=None,
        description="observation_entry, assessment_completed, care_plan_created, "
        "care_plan_reviewed (a care plan replacing an earlier one) or note_created",
    )
    item_name: str | None = Field(
        default=None, description="Part of the chart, assessment or note type, e.g. Fluid Chart"
    )
    due_status: str | None = Field(
        default=None,
        description="on_time, overdue, not_scheduled or not_tracked; after_due (chart entries "
        "saved after their due time, before overdue - part of on_time) or after_overdue "
        "(= overdue)",
    )
    from_date: str | None = Field(default=None, description="dd/MM/yyyy")
    to_date: str | None = Field(default=None, description="dd/MM/yyyy")


class GetStats(BaseModel):
    """Counts, on-time percentages or a list of what staff recorded (observation entries,
    assessments, care plans, notes), with how each stood against its schedule when it was saved.
    Open Care decides who may see what. The result has a chart_id for a chart."""

    measure: str = Field(default="count", description="count, on_time_pct or list")
    filters: StatsFilters = Field(default_factory=StatsFilters)
    group_by: list[str] = Field(
        default_factory=list,
        description="Up to two of: item_name, event_type, resident, user, due_status, day, week, "
        "month, weekday, hour_band",
    )


class FindStaff(BaseModel):
    """Staff members at the home by name (managers only): user_id, name and role."""

    name: str | None = None


class TeamFigures(BaseModel):
    """Managers only: one row per staff member at the home for a period - name, role, records,
    on time %, after overdue and notes. For "How is the team doing?"."""

    from_date: str | None = Field(default=None, description="dd/MM/yyyy")
    to_date: str | None = Field(default=None, description="dd/MM/yyyy")


class ReadyToAnswer(BaseModel):
    """Call when the evidence answers the question (or nothing more can be found)."""

    reason: str = Field(description="One short line: why the evidence is enough")


TOOLS: dict[str, type[BaseModel]] = {
    "find_residents": FindResidents,
    "resident_profile": ResidentProfile,
    "notes": Notes,
    "chart_entries": ChartEntries,
    "assessments": Assessments,
    "care_plans": CarePlans,
    "tasks_and_traffic_lights": TasksAndTrafficLights,
    "home_documents": HomeDocuments,
    "my_development": MyDevelopment,
    "chart_summary": ChartSummary,
    "notes_summary": NotesSummary,
    "assessment_history": AssessmentHistory,
    "how_to": HowTo,
    "get_stats": GetStats,
    "find_staff": FindStaff,
    "team_figures": TeamFigures,
}
TOOL_BY_CLASS: dict[str, str] = {cls.__name__: name for name, cls in TOOLS.items()}
READY = ReadyToAnswer.__name__

# The planner's argument names that differ from Java's.
ARG_NAMES = {"from_date": "from", "to_date": "to"}


class Relevant(BaseModel):
    """A reader's pick from a chunk of records (or of facts already read): what helps answer, as
    short facts, each with the labels of the records it comes from."""

    class Fact(BaseModel):
        refs: list[str] = Field(description="The labels of the records it comes from, e.g. [S12]")
        fact: str = Field(description="What they say that matters for the question, in one line")

    facts: list[Fact] = Field(default_factory=list)
