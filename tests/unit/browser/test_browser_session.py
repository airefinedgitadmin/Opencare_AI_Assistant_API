"""Every browser tool in a real Chromium, on a page of our own. Skipped without Playwright or a
browser (pip install ".[browser]")."""

from pathlib import Path
from urllib.parse import quote

import pytest

pytest.importorskip("playwright")

from careplan_ai.browser.guard import Guard  # noqa: E402
from careplan_ai.browser.session import BrowserSession, SessionOptions  # noqa: E402

PAGE = """<html><head><title>Test form</title></head><body>
<h1>Care Plan</h1>
<span class="textValueTitle">Mrs Agnes McPhail</span>
<button onclick="document.getElementById('dlg').style.display='block'">Add Care Plan</button>
<button onclick="document.title='saved'">Save</button>
<div id="dlg" style="display:none"><label for="act">Action</label><input id="act">
<select id="path"><option>Choose</option><option>Falls Assessment</option></select>
<label><input type="checkbox" id="ok"> Reviewed</label>
<input type="password" id="pw" aria-label="Password">
<input type="file" id="file" aria-label="File"></div>
<div role="dialog"><button onclick="document.title='added'">Add</button></div>
<button onclick="document.title = confirm('Leave?') ? 'left' : 'stayed'">Exit</button>
<div style="height:3000px"></div><p id="end">The end</p>
</body></html>"""


@pytest.fixture
async def session(tmp_path: Path):
    options = SessionOptions(
        start_url="data:text/html," + quote(PAGE),
        guard=Guard(allowed_hosts=["example.org"], files_dir=tmp_path),
        out_dir=tmp_path / "out",
    )
    (tmp_path / "letter.txt").write_text("hello")
    try:
        async with BrowserSession(options) as s:
            yield s
    except Exception as exc:  # no Chrome / Chromium on this machine
        pytest.skip(f"No browser: {exc}")


async def test_every_tool_on_a_real_page(session: BrowserSession, tmp_path: Path) -> None:
    page = await session.run("read_page", {})
    assert page["ok"] and page["title"] == "Test form"
    assert any('button "Add Care Plan"' in e for e in page["elements"])
    # Resident details are hidden from the model.
    assert "Agnes" not in page["text"] and "[hidden]" in page["text"]

    add = next(e.split()[0] for e in page["elements"] if '"Add Care Plan"' in e)
    assert (await session.run("click", {"target": add}))["ok"]
    assert (await session.run("fill", {"target": "Action", "value": "Walk with frame"}))["ok"]
    select = _ref(await session.run("read_page", {}), "select")
    chosen = await session.run("select_option", {"target": select, "option": "Falls Assessment"})
    assert chosen["ok"]
    assert (await session.run("check", {"target": "Reviewed"}))["ok"]
    assert (await session.run("hover", {"target": "Exit"}))["ok"]
    assert (await session.run("press_key", {"key": "Tab"}))["ok"]
    assert (await session.run("upload", {"target": "File", "file_name": "letter.txt"}))["ok"]
    after = await session.run("read_page", {})
    assert any('value="Walk with frame"' in e for e in after["elements"])
    assert any("checked" in e for e in after["elements"])

    # Not allowed: Save, the password field, other sites, files outside the folder.
    save = await session.run("click", {"target": "Save"})
    assert save["blocked"] and (await session.run("read_page", {}))["title"] == "Test form"
    assert (await session.run("fill", {"target": "Password", "value": "x"}))["blocked"]
    assert (await session.run("click", {"target": "Add"}))["blocked"]
    assert (await session.run("navigate", {"url": "https://evil.example/"}))["blocked"]
    assert (await session.run("upload", {"target": "File", "file_name": "../x"}))["blocked"]

    # Browser pop-ups: dismissed unless told to accept.
    await session.run("click", {"target": "Exit"})
    assert (await session.run("read_page", {}))["title"] == "stayed"
    await session.run("handle_dialogs", {"accept": True})
    await session.run("click", {"target": "Exit"})
    assert (await session.run("read_page", {}))["title"] == "left"

    assert (await session.run("scroll", {"direction": "bottom"}))["ok"]
    assert (await session.run("wait", {"text": "The end"}))["ok"]
    shot = await session.run("screenshot", {"name": "care plan/dialog"})
    assert shot["ok"] and Path(shot["saved"]).name == "care_plan_dialog.png"
    assert Path(shot["saved"]).stat().st_size > 1000
    assert (await session.run("switch_tab", {"index": 0}))["ok"]
    assert not (await session.run("switch_tab", {"index": 3}))["ok"]
    assert not (await session.run("click", {"target": "e999"}))["ok"]
    assert not (await session.run("nope", {}))["ok"]


def _ref(page: dict, role: str) -> str:
    return next(e.split()[0] for e in page["elements"] if e.split()[1] == role)
