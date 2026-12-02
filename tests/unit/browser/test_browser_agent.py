"""The browser agent without a browser: the rules (Guard) and the loop, with a fake model."""

import json
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

from careplan_ai.browser.agent import _shrink_old_reads, run_task
from careplan_ai.browser.guard import Guard, GuardError
from careplan_ai.browser.tools import TOOLS


def test_only_the_allowed_sites_open() -> None:
    guard = Guard(allowed_hosts=["ockw-test.airefined.net"])
    guard.check_url("https://ockw-test.airefined.net/#/service-user")
    guard.check_url("about:blank")
    bad = ("https://ockw.airefined.net/", "https://evil.example/", "file:///C:/x", "javascript:1")
    for url in bad:
        with pytest.raises(GuardError):
            guard.check_url(url)


def test_buttons_that_change_records_are_blocked_unless_writes_are_allowed() -> None:
    guard = Guard(allowed_hosts=["x"])
    for label in ("Save", "Save and Submit", "delete", "Archive", "Upload", "Confirm"):
        with pytest.raises(GuardError):
            guard.check_click(label)
    for label in ("Add Care Plan", "Add", "Exit", "Cancel", "Yes", "Observations", "+ Add New"):
        guard.check_click(label)
    Guard(allowed_hosts=["x"], allow_writes=True).check_click("Save")
    # In a dialog "Add" saves the form (Add Care Plan); "Yes" (leave without saving) is fine.
    with pytest.raises(GuardError):
        guard.check_click("Add", in_dialog=True)
    guard.check_click("Yes", in_dialog=True)
    guard.check_click("Cancel", in_dialog=True)


def test_uploads_only_from_the_given_folder(tmp_path: Path) -> None:
    (tmp_path / "letter.pdf").write_bytes(b"%PDF")
    guard = Guard(allowed_hosts=["x"], files_dir=tmp_path)
    assert guard.check_file("letter.pdf").name == "letter.pdf"
    for name in ("../secret.txt", "missing.pdf"):
        with pytest.raises(GuardError):
            guard.check_file(name)
    with pytest.raises(GuardError):
        Guard(allowed_hosts=["x"]).check_file("letter.pdf")


def test_every_browser_event_is_a_tool() -> None:
    assert set(TOOLS) == {
        "navigate", "login", "read_page", "click", "fill", "select_option", "check", "press_key",
        "hover", "scroll", "upload", "handle_dialogs", "switch_tab", "wait", "go_back",
        "screenshot", "finish",
    }


class FakeSession:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def run(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((name, args))
        if name == "read_page":
            return {"ok": True, "url": "https://t/#/a", "title": "Care Plan",
                    "elements": ['e1 button "Add Care Plan"', 'e2 button "Save"'], "text": "x" * 50}
        if name == "click" and args["target"] == "e2":
            return {"ok": False, "blocked": True, "error": '"Save" changes records'}
        if name == "screenshot":
            return {"ok": True, "saved": f"out/{args['name']}.png"}
        return {"ok": True}

    async def image(self, path: str) -> bytes:
        return b"png"


class FakeModel:
    """Answers each turn with the given tool calls; records what it was sent."""

    def __init__(self, *turns: list[tuple[str, dict[str, Any]]]) -> None:
        self.turns = list(turns)
        self.sent: list[list[BaseMessage]] = []
        self.forced: list[str | None] = []

    async def __call__(self, role: str, messages: list[BaseMessage], tools: list[Any], *,
                       force: str | None = None) -> AIMessage:
        self.sent.append(list(messages))
        self.forced.append(force)
        calls = (
            [("Finish", {"summary": "forced"})] if force or not self.turns
            else self.turns.pop(0)
        )
        return AIMessage(content="", tool_calls=[
            {"name": n, "args": a, "id": f"c{len(self.sent)}{i}"} for i, (n, a) in enumerate(calls)
        ])


async def test_the_agent_reads_acts_is_told_when_blocked_and_finishes() -> None:
    session = FakeSession()
    model = FakeModel(
        [("ReadPage", {})],
        [("Click", {"target": "e1"}), ("Click", {"target": "e2"})],
        [("Screenshot", {"name": "careplan_dialog"})],
        [("Finish", {"summary": "Saved careplan_dialog.png", "success": True})],
    )
    result = await run_task("Screenshot the Add Care Plan dialog", session, site="t",
                            invoke=model)

    assert result.success and result.summary == "Saved careplan_dialog.png"
    assert result.steps == 4
    assert result.screenshots == ["out/careplan_dialog.png"]
    assert [c[0] for c in session.calls] == ["read_page", "click", "click", "screenshot"]
    # The blocked Save came back to the model as a tool result it can act on.
    blocked = [
        m for m in model.sent[2]
        if isinstance(m, ToolMessage) and "blocked" in str(m.content)
    ]
    assert blocked
    assert "read-only" in str(model.sent[0][0].content)


async def test_the_last_step_forces_finish_and_old_page_reads_shrink() -> None:
    session = FakeSession()
    model = FakeModel(*[[("ReadPage", {})] for _ in range(5)])
    result = await run_task("Look around", session, site="t", invoke=model, max_steps=4)

    assert model.forced == [None, None, None, "Finish"]
    assert result.summary == "forced"
    reads = [m for m in model.sent[-1] if isinstance(m, ToolMessage)]
    whole = [m for m in reads if "elements" in str(m.content)]
    assert len(whole) == 2
    assert json.loads(str(reads[0].content)) == {"older_read": True, "url": "https://t/#/a",
                                                  "title": "Care Plan"}


async def test_with_vision_the_model_sees_its_screenshots() -> None:
    model = FakeModel([("Screenshot", {"name": "a"})], [("Finish", {"summary": "ok"})])
    await run_task("Take one", FakeSession(), site="t", invoke=model, vision=True)
    last = model.sent[-1][-1]
    assert isinstance(last.content, list)
    assert last.content[1]["image_url"]["url"].startswith("data:image/png;base64,")


def test_shrinking_keeps_the_latest_reads() -> None:
    msgs: list[BaseMessage] = [
        ToolMessage(content=json.dumps({"url": f"u{i}", "title": "t", "elements": []}),
                    tool_call_id=str(i), name="read_page")
        for i in range(4)
    ]
    _shrink_old_reads(msgs)
    assert ["older_read" in str(m.content) for m in msgs] == [True, True, False, False]
