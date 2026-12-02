"""The browser agent's loop: the model calls browser tools until it calls finish.

Context engineering, so long runs stay small and cheap:
- only the latest two page reads are kept whole; older ones shrink to their URL and title;
- tool results are compact JSON; screenshots are files, sent to the model only with vision on;
- the last step forces finish, so a run always ends with a summary.
"""

import base64
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage

from careplan_ai.browser.tools import FINISH, TOOL_BY_CLASS, TOOLS

PROMPT = """You drive a web browser (Chromium) with tools to do a task in {site}.

How to work:
1. Call read_page to see the page: its buttons, links, tabs and fields each have a ref (e12).
   Act on refs (click e12, fill e7). Refs change when the page changes: read the page again
   after a click that opens or changes something.
2. Break the task into small steps and do them one at a time. You may call several tools in
   one turn when the page will not change between them (e.g. fill three fields).
3. If a tool fails, read the page and try another way (another ref, scroll, wait for text).
   Don't repeat the same failing call.
4. Blocked means the run does not allow it (another site, a Save / Submit / Delete button, a
   password field). Don't try to get round it: leave the form (Exit / Cancel) and carry on.
5. Resident details on screen are hidden from you as [hidden]; never type them anywhere.
6. Use login when you meet a sign-in page; you never see the password.
7. When done, or when it cannot be done, call finish with what you did, what you found and the
   screenshots you saved.
{writes}"""

READ_ONLY = (
    "This run is read-only: open forms and dialogs to look or take screenshots, then leave them "
    "without saving (Exit / Cancel, and 'Yes' to continue without saving)."
)
WRITES = "This run may save records: only save what the task asks for."

Invoke = Callable[..., Awaitable[AIMessage]]


class Session(Protocol):
    async def run(self, name: str, args: dict[str, Any]) -> dict[str, Any]: ...

    async def image(self, path: str) -> bytes: ...


@dataclass
class RunResult:
    summary: str
    success: bool
    steps: int
    screenshots: list[str] = field(default_factory=list)
    log: list[dict[str, Any]] = field(default_factory=list)


def _shrink_old_reads(messages: list[BaseMessage], keep: int = 2) -> None:
    """Keep the latest `keep` read_page results whole; older ones become a one-line note."""
    reads = [
        m for m in messages
        if isinstance(m, ToolMessage) and getattr(m, "name", None) == "read_page"
        and not str(m.content).startswith('{"older_read"')
    ]
    for m in reads[:-keep] if keep else reads:
        try:
            data = json.loads(str(m.content))
        except ValueError:
            continue
        m.content = json.dumps(
            {"older_read": True, "url": data.get("url"), "title": data.get("title")}
        )


async def run_task(
    task: str,
    session: Session,
    *,
    site: str,
    invoke: Invoke,
    allow_writes: bool = False,
    max_steps: int = 40,
    vision: bool = False,
    role: str = "primary",
    on_event: Callable[[dict[str, Any]], None] | None = None,
) -> RunResult:
    """Run one task. `invoke(role, messages, tools, force=...)` is the LLM call
    (agents.base.llm.invoke_with_tools)."""
    tools = list(TOOLS.values())
    messages: list[BaseMessage] = [
        SystemMessage(
            content=PROMPT.format(site=site, writes=WRITES if allow_writes else READ_ONLY)
        ),
        HumanMessage(content=task),
    ]
    log: list[dict[str, Any]] = []
    screenshots: list[str] = []

    def note(event: dict[str, Any]) -> None:
        log.append(event)
        if on_event:
            on_event(event)

    for step in range(1, max_steps + 1):
        _shrink_old_reads(messages)
        last = step == max_steps
        reply = await invoke(role, messages, tools, force=FINISH if last else None)
        messages.append(reply)
        images: list[str] = []
        for call in reply.tool_calls:
            name = TOOL_BY_CLASS.get(call["name"], call["name"])
            args = {k: v for k, v in (call.get("args") or {}).items() if v is not None}
            if name == "finish":
                summary = str(args.get("summary", ""))
                success = bool(args.get("success", True))
                note({"step": step, "tool": name, "args": args})
                return RunResult(summary, success, step, screenshots, log)
            result = await session.run(name, args)
            note({"step": step, "tool": name, "args": args, "result": _brief(result)})
            if name == "screenshot" and result.get("ok"):
                screenshots.append(result["saved"])
                if vision:
                    images.append(result["saved"])
            messages.append(
                ToolMessage(
                    content=json.dumps(result, ensure_ascii=False, default=str),
                    tool_call_id=call["id"],
                    name=name,
                )
            )
        if not reply.tool_calls:
            messages.append(HumanMessage(content="Call a tool (finish when the task is done)."))
        for path in images:
            data = base64.b64encode(await session.image(path)).decode()
            messages.append(
                HumanMessage(
                    content=[
                        {"type": "text", "text": f"The screenshot you saved ({path}):"},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{data}"},
                        },
                    ]
                )
            )
    return RunResult("Stopped: the step limit was reached.", False, max_steps, screenshots, log)


def _brief(result: dict[str, Any]) -> dict[str, Any]:
    """The log keeps a page read's size, not the page."""
    if "elements" in result:
        return {
            "ok": result.get("ok"),
            "url": result.get("url"),
            "elements": len(result.get("elements", [])),
        }
    return result
