"""Run the browser agent from the command line.

    pip install ".[browser]"
    set BROWSER_AGENT_USER=... BROWSER_AGENT_PASSWORD=...  (the login; never sent to the AI)
    python -m careplan_ai.browser "Open the test resident ABC XYZ, go to Care Plan, open Add Care
        Plan and take a screenshot of the dialog called careplan_dialog" --headed

The Azure OpenAI settings are the service's own (.env, CAREPLAN_AI_*). Every run writes its
screenshots and a log (run.jsonl) to --out.
"""

import argparse
import asyncio
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

from careplan_ai.browser.agent import RunResult, run_task
from careplan_ai.browser.guard import Guard
from careplan_ai.browser.session import DEFAULT_HIDE, BrowserSession, SessionOptions

DEFAULT_URL = "https://ockw-test.airefined.net/#/sessions/signin"


def _args(argv: list[str] | None) -> argparse.Namespace:
    env = os.environ.get
    p = argparse.ArgumentParser(prog="python -m careplan_ai.browser", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("task", help="What to do, in plain words")
    p.add_argument("--url", default=env("BROWSER_AGENT_START_URL", DEFAULT_URL))
    p.add_argument("--allowed-hosts", default=env("BROWSER_AGENT_ALLOWED_HOSTS"),
                   help="Comma-separated; default: the start URL's host")
    p.add_argument("--out", type=Path, default=None, help="Folder for screenshots and the log")
    p.add_argument("--files-dir", type=Path, default=None, help="Folder the agent may upload from")
    p.add_argument("--headed", action="store_true", help="Show the browser window")
    p.add_argument("--allow-writes", action="store_true",
                   help="Allow Save / Submit / Delete buttons (never on live data)")
    p.add_argument("--max-steps", type=int, default=int(env("BROWSER_AGENT_MAX_STEPS", "40")))
    p.add_argument("--vision", action="store_true", help="Also show the model its screenshots")
    p.add_argument("--hide", default=env("BROWSER_AGENT_HIDE", DEFAULT_HIDE),
                   help="CSS selectors hidden from the model and in screenshots")
    p.add_argument("--channel", default=env("BROWSER_AGENT_CHANNEL", "chrome"),
                   help="chrome / msedge to use an installed browser; '' for Playwright's Chromium")
    p.add_argument("--role", default="primary", choices=["primary", "reader", "fallback"],
                   help="Which configured model drives the browser")
    return p.parse_args(argv)


async def main(argv: list[str] | None = None) -> RunResult:
    a = _args(argv)
    if hasattr(sys.stdout, "reconfigure"):  # Windows consoles: page text in any language
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    from careplan_ai.agents.base.llm import invoke_with_tools

    hosts = (a.allowed_hosts or urlparse(a.url).hostname or "").split(",")
    out = a.out or Path("browser-runs") / datetime.now().strftime("%Y%m%d-%H%M%S")
    options = SessionOptions(
        start_url=a.url,
        guard=Guard(allowed_hosts=hosts, allow_writes=a.allow_writes, files_dir=a.files_dir),
        out_dir=out,
        headed=a.headed,
        channel=a.channel or None,
        hide_selectors=a.hide,
        username=os.environ.get("BROWSER_AGENT_USER"),
        password=os.environ.get("BROWSER_AGENT_PASSWORD"),
    )
    out.mkdir(parents=True, exist_ok=True)
    log = (out / "run.jsonl").open("w", encoding="utf-8")

    def show(event: dict) -> None:
        log.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
        log.flush()
        result = event.get("result") or {}
        status = "" if not result else (" ok" if result.get("ok") else " FAILED: " + str(
            result.get("error", ""))[:120])
        print(f"[{event['step']:>2}] {event['tool']} {json.dumps(event['args'])[:100]}{status}")

    try:
        async with BrowserSession(options) as session:
            result = await run_task(
                a.task, session, site=urlparse(a.url).hostname or a.url, invoke=invoke_with_tools,
                allow_writes=a.allow_writes, max_steps=a.max_steps, vision=a.vision,
                role=a.role, on_event=show,
            )
    finally:
        log.close()
    print("\n" + ("Done: " if result.success else "Not done: ") + result.summary)
    for shot in result.screenshots:
        print("  screenshot:", shot)
    print("  log:", out / "run.jsonl")
    return result


if __name__ == "__main__":
    sys.exit(0 if asyncio.run(main()).success else 1)
