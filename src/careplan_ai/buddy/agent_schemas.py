"""The agentic Buddy's /buddy/agent/step contract.

Java runs the loop: it sends the question and what the tools found so far, this service either
asks for more tool calls or answers. Java runs every tool itself, as the signed-in user; this
service never reads Open Care data. Each record a tool returns has a label (S1, S2 ...) and the
answer cites those labels; Java turns them into the answer's sources.
"""

from typing import Any, Literal

from pydantic import BaseModel, Field

from careplan_ai.buddy.schemas import BuddyTurn, BuddyUser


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
    # The tools Java offers (a tool it doesn't list is never asked for).
    tools: list[str] = Field(default_factory=list)
    # What earlier steps kept (compacted here, carried by Java between steps).
    evidence: list[dict[str, Any]] = Field(default_factory=list)
    # The results of the calls asked for in the previous step: {id, name, args, result}.
    new_results: list[dict[str, Any]] = Field(default_factory=list)
    calls_made: list[dict[str, Any]] = Field(default_factory=list)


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
    notes, notifications."""

    from_date: str | None = None
    to_date: str | None = None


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
}
TOOL_BY_CLASS: dict[str, str] = {cls.__name__: name for name, cls in TOOLS.items()}
READY = ReadyToAnswer.__name__

# The planner's argument names that differ from Java's.
ARG_NAMES = {"from_date": "from", "to_date": "to"}


class Relevant(BaseModel):
    """A reader's pick from a chunk of records: the ones that help answer, each as one fact."""

    class Fact(BaseModel):
        ref: str = Field(description="The record's label, e.g. S12")
        fact: str = Field(description="What it says that matters for the question, in one line")

    facts: list[Fact] = Field(default_factory=list)
