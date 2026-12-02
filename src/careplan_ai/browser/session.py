"""Chromium, driven by Playwright, behind the browser tools.

One BrowserSession per run: the browser, its tabs and the rules (Guard). Each tool is a method
here; run() dispatches a tool call and always returns a JSON-able dict, never raises, so the
model sees what went wrong and can try again.
"""

import asyncio
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from careplan_ai.browser.guard import Guard, GuardError

# The page as the model reads it: the visible things it can act on, each tagged with a ref, and
# the page's text with the hidden selectors blanked. Runs in the page.
_SNAPSHOT_JS = r"""
([max, hide]) => {
  const sel = 'a,button,input,select,textarea,summary,label,[role=button],[role=tab],'
    + '[role=link],[role=menuitem],[role=option],[role=checkbox],[role=radio],'
    + '[role=combobox],[role=switch],[contenteditable=true],mat-option,mat-select,'
    + '.mat-tab-label,.mat-mdc-tab,[onclick]';
  document.querySelectorAll('[data-agent-ref]').forEach(e => e.removeAttribute('data-agent-ref'));
  const hidden = hide ? Array.from(document.querySelectorAll(hide)) : [];
  const isHidden = el => hidden.some(h => h === el || h.contains(el));
  const out = [];
  let n = 0;
  for (const el of document.querySelectorAll(sel)) {
    const r = el.getBoundingClientRect();
    const st = getComputedStyle(el);
    if (r.width < 1 || r.height < 1) continue;
    if (st.visibility === 'hidden' || st.display === 'none') continue;
    if (isHidden(el)) continue;
    if (n >= max) break;
    const ref = 'e' + (++n);
    el.setAttribute('data-agent-ref', ref);
    const tag = el.tagName.toLowerCase();
    const type = (el.getAttribute('type') || '').toLowerCase();
    const role = el.getAttribute('role') || (tag === 'a' ? 'link' : tag);
    let name = '';
    if (tag === 'input' || tag === 'textarea' || tag === 'select') {
      const lab = el.labels && el.labels[0] ? el.labels[0].innerText : '';
      name = lab || el.getAttribute('aria-label') || el.getAttribute('placeholder')
        || el.getAttribute('formcontrolname') || el.getAttribute('name') || '';
    } else {
      name = el.getAttribute('aria-label') || el.innerText || el.getAttribute('title') || '';
    }
    name = String(name).trim().replace(/\s+/g, ' ').slice(0, 80);
    const extra = [];
    if (tag === 'input') extra.push('type=' + (type || 'text'));
    if ((tag === 'input' || tag === 'textarea') && el.value && type !== 'password')
      extra.push('value="' + String(el.value).slice(0, 40) + '"');
    if (el.checked) extra.push('checked');
    if (el.disabled || el.getAttribute('aria-disabled') === 'true') extra.push('disabled');
    if (el.getAttribute('aria-selected') === 'true') extra.push('selected');
    if (tag === 'select') {
      const opts = Array.from(el.options).slice(0, 20).map(o => o.text.trim());
      extra.push('options=' + opts.join('|'));
    }
    out.push((ref + ' ' + role + ' "' + name + '" ' + extra.join(' ')).trim());
  }
  const copy = document.body.cloneNode(true);
  if (hide) copy.querySelectorAll(hide).forEach(e => { e.textContent = '[hidden]'; });
  copy.querySelectorAll('script,style,noscript').forEach(e => e.remove());
  const text = (copy.innerText || copy.textContent || '').replace(/\n\s*\n+/g, '\n').trim();
  return { title: document.title, url: location.href, elements: out, text };
}
"""

_REF = re.compile(r"^e\d+$")
# Open Care's resident header values (name, DOB, next of kin, phone, GP, room...).
DEFAULT_HIDE = ".textValueTitle, .textValue"


@dataclass
class SessionOptions:
    start_url: str
    guard: Guard
    out_dir: Path
    headed: bool = False
    channel: str | None = "chrome"
    hide_selectors: str = DEFAULT_HIDE
    max_elements: int = 150
    max_text_chars: int = 4000
    username: str | None = None
    password: str | None = None
    login_selectors: dict[str, str] = field(
        default_factory=lambda: {
            "username": "#username",
            "password": "input[formcontrolname=pass], input[type=password]",
            "submit": "#signinBtn, button[type=submit]",
        }
    )


class BrowserSession:
    """A Chromium browser for one run. Use as `async with BrowserSession(options) as s:`."""

    def __init__(self, options: SessionOptions) -> None:
        self.options = options
        self.guard = options.guard
        self.screenshots: list[str] = []
        self._accept_dialogs = False
        self._pw: Any = None
        self._browser: Any = None
        self._context: Any = None
        self._page: Any = None

    # --- lifecycle --------------------------------------------------------------------------

    async def __aenter__(self) -> "BrowserSession":
        try:
            from playwright.async_api import async_playwright
        except ImportError as exc:  # pragma: no cover - depends on the extra
            raise RuntimeError(
                'The browser agent needs Playwright: pip install ".[browser]"'
            ) from exc
        self._pw = await async_playwright().start()
        launch: dict[str, Any] = {"headless": not self.options.headed}
        try:
            # The installed Chrome when there is one: nothing extra to download.
            self._browser = await self._pw.chromium.launch(channel=self.options.channel, **launch)
        except Exception:
            # Else Playwright's own Chromium (python -m playwright install chromium).
            self._browser = await self._pw.chromium.launch(**launch)
        self._context = await self._browser.new_context(viewport={"width": 1440, "height": 900})
        self._context.on("page", self._watch)
        self._page = await self._context.new_page()
        self._watch(self._page)
        self.options.out_dir.mkdir(parents=True, exist_ok=True)
        if self.options.start_url:
            self.guard.check_url(self.options.start_url)
            await self._page.goto(self.options.start_url, wait_until="domcontentloaded")
        return self

    async def __aexit__(self, *exc: object) -> None:
        if self._browser is not None:
            await self._browser.close()
        if self._pw is not None:
            await self._pw.stop()

    def _watch(self, page: Any) -> None:
        page.on("dialog", self._dialog)

    async def _dialog(self, dialog: Any) -> None:
        if self._accept_dialogs:
            await dialog.accept()
        else:
            await dialog.dismiss()

    # --- dispatch -------------------------------------------------------------------------

    async def run(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        method = getattr(self, "tool_" + name, None)
        if method is None:
            return {"ok": False, "error": f"Unknown tool {name}"}
        try:
            result: dict[str, Any] = await method(**args)
            return {"ok": True, **result}
        except GuardError as exc:
            return {"ok": False, "blocked": True, "error": str(exc)}
        except TypeError as exc:
            return {"ok": False, "error": f"Wrong arguments for {name}: {exc}"}
        except Exception as exc:  # Playwright timeouts, missing elements...
            return {"ok": False, "error": str(exc).splitlines()[0][:300]}

    # --- helpers --------------------------------------------------------------------------

    async def _locate(self, target: str) -> Any:
        """A ref (e12) from read_page, else the first of: a button / link / tab with that name, a
        field with that label or placeholder, an element with that exact text."""
        target = target.strip()
        page = self._page
        if _REF.match(target):
            el = page.locator(f'[data-agent-ref="{target}"]')
            if await el.count() == 0:
                raise LookupError(f"{target} is not on the page now - read the page again")
            return el.first
        for role in ("button", "link", "tab", "menuitem", "option", "checkbox", "radio"):
            el = page.get_by_role(role, name=target, exact=True)
            if await el.count():
                return el.first
        for el in (
            page.get_by_label(target, exact=True),
            page.get_by_placeholder(target, exact=True),
            page.get_by_text(target, exact=True),
        ):
            if await el.count():
                return el.first
        raise LookupError(f'Nothing called "{target}" on the page - read the page for its refs')

    async def _label(self, locator: Any) -> str:
        label = await locator.evaluate(
            "e => (e.innerText || e.value || e.getAttribute('aria-label') || '').trim()"
        )
        return str(label or "")

    async def _settle(self) -> None:
        try:
            await self._page.wait_for_load_state("networkidle", timeout=5000)
        except Exception:
            pass
        await self._page.wait_for_timeout(300)
        # A click or key that led off the allowed sites is undone.
        try:
            self.guard.check_url(self._page.url)
        except GuardError:
            await self._page.go_back()
            raise

    async def _hide_css(self) -> None:
        if self.options.hide_selectors:
            await self._page.add_style_tag(
                content=self.options.hide_selectors
                + "{color:transparent!important;background:#d9dde3!important;"
                "border-radius:4px;display:inline-block;min-width:90px}"
                " img[src*='profile'],img[src*='avatar']{visibility:hidden!important}"
            )

    # --- tools ----------------------------------------------------------------------------

    async def tool_navigate(self, url: str) -> dict[str, Any]:
        self.guard.check_url(url)
        await self._page.goto(url, wait_until="domcontentloaded")
        await self._settle()
        return {"url": self._page.url}

    async def tool_login(self) -> dict[str, Any]:
        o = self.options
        if not o.username or not o.password:
            raise GuardError("No credentials were given (BROWSER_AGENT_USER / _PASSWORD)")
        s = o.login_selectors
        # Only visible fields: sign-in pages often carry hidden decoy fields against autofill.
        def visible(sel: str) -> Any:
            return self._page.locator(f"{sel} >> visible=true").first

        await visible(s["username"]).fill(o.username, timeout=15000)
        await visible(s["password"]).fill(o.password, timeout=15000)
        before = self._page.url
        await visible(s["submit"]).click(timeout=15000)
        await self._settle()
        await self._page.wait_for_timeout(2000)
        if self._page.url == before:
            # Still on the sign-in page: say what the site said ("Session still active...").
            said = await self._page.evaluate(
                "() => Array.from(document.querySelectorAll("
                "'[role=alert],.mat-snack-bar-container,.toast,.error,.alert,mat-error'))"
                ".map(e => e.innerText.trim()).filter(Boolean).join(' | ')"
            )
            raise RuntimeError("Still on the sign-in page" + (f": {said[:200]}" if said else ""))
        return {"url": self._page.url}

    async def tool_read_page(self) -> dict[str, Any]:
        o = self.options
        snap = await self._page.evaluate(_SNAPSHOT_JS, [o.max_elements, o.hide_selectors])
        text = snap["text"]
        if len(text) > o.max_text_chars:
            text = text[: o.max_text_chars] + " ...(more text below; scroll or read again)"
        tabs = [p.url for p in self._context.pages]
        return {
            "title": snap["title"],
            "url": snap["url"],
            "tabs": tabs,
            "elements": snap["elements"],
            "text": text,
        }

    async def tool_click(self, target: str, double: bool = False, right: bool = False) -> dict:
        el = await self._locate(target)
        in_dialog = await el.evaluate(
            "e => !!e.closest('mat-dialog-container,[role=dialog],[role=alertdialog],.modal')"
        )
        self.guard.check_click(await self._label(el), in_dialog=bool(in_dialog))
        if double:
            await el.dblclick(timeout=10000)
        else:
            await el.click(button="right" if right else "left", timeout=10000)
        await self._settle()
        return {"url": self._page.url}

    async def tool_fill(self, target: str, value: str) -> dict[str, Any]:
        el = await self._locate(target)
        if (await el.get_attribute("type") or "").lower() == "password":
            raise GuardError("Password fields are filled only by login")
        await el.fill(value, timeout=10000)
        return {}

    async def tool_select_option(self, target: str, option: str) -> dict[str, Any]:
        el = await self._locate(target)
        tag = await el.evaluate("e => e.tagName.toLowerCase()")
        if tag == "select":
            await el.select_option(label=option, timeout=10000)
        else:  # mat-select and other custom drop-downs: open, then click the option
            await el.click(timeout=10000)
            await self._page.get_by_role("option", name=option, exact=True).or_(
                self._page.locator("mat-option", has_text=option)
            ).first.click(timeout=10000)
        await self._settle()
        return {}

    async def tool_check(self, target: str, checked: bool = True) -> dict[str, Any]:
        el = await self._locate(target)
        await el.set_checked(checked, timeout=10000, force=True)
        return {}

    async def tool_press_key(self, key: str, target: str | None = None) -> dict[str, Any]:
        if target:
            await (await self._locate(target)).press(key, timeout=10000)
        else:
            await self._page.keyboard.press(key)
        await self._settle()
        return {"url": self._page.url}

    async def tool_hover(self, target: str) -> dict[str, Any]:
        await (await self._locate(target)).hover(timeout=10000)
        await self._page.wait_for_timeout(400)
        return {}

    async def tool_scroll(self, direction: str = "down", target: str | None = None) -> dict:
        if target:
            await (await self._locate(target)).scroll_into_view_if_needed(timeout=10000)
        else:
            js = {
                "down": "window.scrollBy(0, window.innerHeight * 0.8)",
                "up": "window.scrollBy(0, -window.innerHeight * 0.8)",
                "top": "window.scrollTo(0, 0)",
                "bottom": "window.scrollTo(0, document.body.scrollHeight)",
            }.get(direction)
            if js is None:
                raise ValueError("direction is down, up, top or bottom")
            await self._page.evaluate(js)
        await self._page.wait_for_timeout(300)
        return {}

    async def tool_upload(self, target: str, file_name: str) -> dict[str, Any]:
        path = self.guard.check_file(file_name)
        await (await self._locate(target)).set_input_files(str(path), timeout=10000)
        return {"file": path.name}

    async def tool_handle_dialogs(self, accept: bool) -> dict[str, Any]:
        self._accept_dialogs = accept
        return {"accept": accept}

    async def tool_switch_tab(self, index: int) -> dict[str, Any]:
        pages = self._context.pages
        if not 0 <= index < len(pages):
            raise ValueError(f"There are {len(pages)} tabs")
        self._page = pages[index]
        self.guard.check_url(self._page.url)
        await self._page.bring_to_front()
        return {"url": self._page.url}

    async def tool_wait(self, text: str | None = None, seconds: float | None = None) -> dict:
        if text:
            await self._page.get_by_text(text).first.wait_for(timeout=15000)
        else:
            await asyncio.sleep(min(max(seconds or 1, 0), 15))
        return {}

    async def tool_go_back(self) -> dict[str, Any]:
        await self._page.go_back()
        await self._settle()
        return {"url": self._page.url}

    async def tool_screenshot(
        self, name: str, target: str | None = None, full_page: bool = False
    ) -> dict[str, Any]:
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("._") or "screenshot"
        path = self.options.out_dir / f"{safe}.png"
        await self._hide_css()
        await self._page.wait_for_timeout(200)
        if target:
            await (await self._locate(target)).screenshot(path=str(path), timeout=10000)
        else:
            await self._page.screenshot(path=str(path), full_page=full_page)
        self.screenshots.append(str(path))
        return {"saved": str(path)}

    async def image(self, path: str) -> bytes:
        return Path(path).read_bytes()
