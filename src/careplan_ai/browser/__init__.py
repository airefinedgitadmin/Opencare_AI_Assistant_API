"""Browser agent: an LLM that drives Chromium through tool calls (internal tool).

The model never sees pixels unless asked: each page is read as a short list of the visible
buttons, links, tabs and fields, each with a ref (e12), and the model acts on those refs -
click, fill, select, check, hover, press a key, scroll, upload, handle pop-ups, switch tabs,
wait, go back, take a screenshot.

For our own use only (recapturing how-to screenshots, testing Buddy end to end, exploring a
screen): it runs from the command line, against the test site by default, and never presses
Save / Submit / Delete unless told to. Playwright is an optional extra
(pip install ".[browser]"), so the AI service's image does not carry a browser.
"""
