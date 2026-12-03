"""The orchestrator's contract with Java, and the planner's and workers' structured outputs."""

from typing import Any, Literal

from pydantic import BaseModel, Field

from careplan_ai.buddy.orchestrator.memory import Memory
from careplan_ai.buddy.schemas import BuddyTurn, BuddyUser


class ChartMetric(BaseModel):
    """A chart Open Care can draw from its records (Java sends the list it supports)."""

    metric: str
    label: str = ""
    # line, area, bar, stacked_bar, pie, doughnut, scatter, heatmap - the ones that suit the data
    types: list[str] = Field(default_factory=list)
    # resident (needs a resident id), home (the whole home) or result (a get_stats result's
    # chart_id)
    scope: Literal["resident", "home", "result"] = "resident"


class OrchestrateRequest(BaseModel):
    request_id: str = Field(min_length=1)
    user: BuddyUser
    now: str = Field(pattern=r"^\d{2}/\d{2}/\d{4} \d{2}:\d{2}$")
    screen: str = ""
    # The resident on screen, when there is one: {"id": 81362, "name": "Agnes McPhail"}
    resident_on_screen: dict[str, Any] | None = None
    question: str = Field(min_length=1, max_length=4000)
    history: list[BuddyTurn] = Field(default_factory=list)
    # The tools Open Care offers this user, and where to call them (POST, with the user's token).
    tools: list[str] = Field(default_factory=list)
    tool_url: str = Field(min_length=1)
    chart_metrics: list[ChartMetric] = Field(default_factory=list)
    # Card tokens Open Care can draw, e.g. {"today": "today's tasks for the home", ...}
    cards: dict[str, str] = Field(default_factory=dict)
    # Buddy's memory: this chat's state and what is remembered about the user (context only).
    memory: Memory | None = None


# --- the planner's plan -------------------------------------------------------------------------


class Task(BaseModel):
    id: str = Field(description="Short id, e.g. t1")
    skill: str = Field(description="One skill name from the catalog")
    goal: str = Field(description="What this sub-task must find, in one or two sentences")
    resident: str | None = Field(default=None, description="The resident's name, if any")
    depends_on: list[str] = Field(
        default_factory=list, description="Ids of tasks whose findings this one needs first"
    )


class ChartChoice(BaseModel):
    metric: str = Field(description="A metric from CHART METRICS")
    type: str = Field(description="One of that metric's types")
    resident: str | None = Field(
        default=None,
        description="The resident's name for a resident chart; none for the home or stats",
    )


class Plan(BaseModel):
    """How to answer the question."""

    understanding: str = Field(description="The question in your own words, one line")
    scope: Literal["open_care", "general", "mixed", "emergency", "chit_chat"] = Field(
        description="open_care: about the home, its residents, records or the portal; general: "
        "outside Open Care; mixed: both; emergency: someone may be in danger now; chit_chat: "
        "greetings and thanks"
    )
    tasks: list[Task] = Field(default_factory=list)
    answer_outline: str = Field(
        default="", description="The answer's shape: what goes first, sections, tables, charts"
    )
    charts: list[ChartChoice] = Field(
        default_factory=list,
        description="The charts that answer the question, from CHART METRICS; none when no "
        "chart helps",
    )
    cards: list[str] = Field(
        default_factory=list,
        description="The CARDS that fit the question, by token (e.g. must:<id>); none when "
        "none fit",
    )


class Findings(BaseModel):
    """What a worker agent reports back."""

    facts: list[dict[str, Any]] = Field(default_factory=list)
    general: str = ""
    gaps: list[str] = Field(default_factory=list)


class Report(BaseModel):
    """Report what you found for your sub-task. Call it once, when you have enough."""

    class Fact(BaseModel):
        refs: list[str] = Field(default_factory=list, description="Labels it comes from, e.g. S4")
        fact: str = Field(description="One fact, with its exact values, dates and times")

    facts: list[Fact] = Field(default_factory=list)
    gaps: list[str] = Field(
        default_factory=list, description="What you looked for and could not find"
    )


class GeneralAnswer(BaseModel):
    """General information for the sub-task (not from Open Care records)."""

    text: str
    confident: bool = True
