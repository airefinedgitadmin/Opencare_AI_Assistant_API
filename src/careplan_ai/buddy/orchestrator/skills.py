"""Skills: what each kind of sub-task is for, its tools and how to go about it.

One Markdown file per skill in careplan_ai/buddy/skills (or CAREPLAN_AI_BUDDY_PROMPT_DIR/skills),
with a header:

    ---
    name: observations
    description: when the planner should use it
    tools: find_residents, chart_entries, chart_summary
    ---
    instructions for the worker agent

A new skill is a new file; no code changes.
"""

from dataclasses import dataclass, field
from functools import lru_cache
from importlib import resources
from pathlib import Path

from careplan_ai.buddy.agent_schemas import TOOLS
from careplan_ai.core.config import get_settings


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    tools: tuple[str, ...] = field(default_factory=tuple)
    instructions: str = ""


def parse(text: str) -> Skill:
    if not text.startswith("---"):
        raise ValueError("A skill file starts with a --- header")
    _, header, body = text.split("---", 2)
    meta: dict[str, str] = {}
    for line in header.strip().splitlines():
        key, _, value = line.partition(":")
        meta[key.strip()] = value.strip()
    if not meta.get("name") or not meta.get("description"):
        raise ValueError("A skill needs a name and a description")
    tools = tuple(t.strip() for t in meta.get("tools", "").split(",") if t.strip())
    unknown = [t for t in tools if t not in TOOLS]
    if unknown:
        raise ValueError(f"Skill {meta['name']}: unknown tools {unknown}")
    return Skill(meta["name"], meta["description"], tools, body.strip())


def _files() -> list[str]:
    folder = get_settings().buddy_prompt_dir
    if folder and (Path(folder) / "skills").is_dir():
        files = sorted((Path(folder) / "skills").glob("*.md"))
        return [p.read_text(encoding="utf-8") for p in files]
    root = resources.files("careplan_ai.buddy").joinpath("skills")
    return [
        f.read_text(encoding="utf-8")
        for f in sorted(root.iterdir(), key=lambda f: f.name)
        if f.name.endswith(".md")
    ]


@lru_cache
def all_skills() -> dict[str, Skill]:
    skills = [parse(text) for text in _files()]
    return {s.name: s for s in skills}


def catalog(offered_tools: list[str]) -> str:
    """The skills the planner may use: each one whose tools Open Care offers (or needs none)."""
    lines = []
    for s in usable(offered_tools).values():
        lines.append(f"- {s.name}: {s.description}")
    return "\n".join(lines)


def guidance(offered_tools: list[str]) -> str:
    """What to look up for each kind of question - every usable skill with how to go about it, for
    a planner that calls the tools itself (the single agent). Same files as the orchestrator's."""
    blocks = []
    for s in usable(offered_tools).values():
        tools = ", ".join(tools_for(s, offered_tools)) or "no tools"
        blocks.append(f"### {s.name} - {s.description}\nTools: {tools}\n{s.instructions}")
    return "\n\n".join(blocks)


def usable(offered_tools: list[str]) -> dict[str, Skill]:
    offered = set(offered_tools)
    return {
        name: s
        for name, s in all_skills().items()
        if not s.tools or any(t in offered for t in s.tools)
    }


def tools_for(skill: Skill, offered_tools: list[str]) -> list[str]:
    offered = set(offered_tools)
    return [t for t in skill.tools if t in offered]
