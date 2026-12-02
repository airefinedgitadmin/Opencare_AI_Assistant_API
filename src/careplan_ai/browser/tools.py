"""The browser tools the model can call - one per browser event.

Elements are named by the ref read_page gives them ("e12"); text works too ("Add Care Plan")
when the model knows the label. Every tool returns a short JSON result; a failure comes back as
{"ok": false, "error": ...} so the model can correct itself.
"""

from pydantic import BaseModel, Field


class Navigate(BaseModel):
    """Open a URL (only on the allowed sites)."""

    url: str


class Login(BaseModel):
    """Sign in with the credentials Open Care was started with. The password never reaches you."""


class ReadPage(BaseModel):
    """The page now: title, URL, open tabs, its visible buttons / links / tabs / fields with refs,
    and its text (resident details hidden). Call it after anything that changes the page."""


class Click(BaseModel):
    """Click an element."""

    target: str = Field(description="A ref from read_page (e12), or the element's exact text")
    double: bool = False
    right: bool = False


class Fill(BaseModel):
    """Type into a field, replacing what is there (not password fields)."""

    target: str = Field(description="A ref from read_page, or the field's label / placeholder")
    value: str


class SelectOption(BaseModel):
    """Choose an option in a drop-down (a <select>, or an Angular mat-select: it is opened and
    the option clicked)."""

    target: str
    option: str = Field(description="The option's text")


class Check(BaseModel):
    """Tick or untick a checkbox / choose a radio button."""

    target: str
    checked: bool = True


class PressKey(BaseModel):
    """Press a key or combination, e.g. Enter, Escape, Tab, ArrowDown, Control+A."""

    key: str
    target: str | None = Field(default=None, description="Focus this element first")


class Hover(BaseModel):
    """Move the mouse over an element (shows menus and tooltips)."""

    target: str


class Scroll(BaseModel):
    """Scroll the page (or bring an element into view)."""

    direction: str = Field(default="down", description="down, up, top or bottom")
    target: str | None = Field(default=None, description="Scroll this element into view instead")


class Upload(BaseModel):
    """Attach a file to a file input. Only files in the folder Open Care allows."""

    target: str
    file_name: str


class HandleDialogs(BaseModel):
    """How to answer the browser's own pop-ups (alert / confirm) from now on."""

    accept: bool


class SwitchTab(BaseModel):
    """Work in another browser tab (index from read_page's tabs)."""

    index: int


class Wait(BaseModel):
    """Wait for some text to appear, or for a number of seconds (at most 15)."""

    text: str | None = None
    seconds: float | None = None


class GoBack(BaseModel):
    """The browser's Back button."""


class Screenshot(BaseModel):
    """Save a screenshot (resident details hidden) - the page in view, the whole page, or one
    element."""

    name: str = Field(description="File name without extension, e.g. careplan_dialog")
    target: str | None = Field(default=None, description="Only this element (a ref)")
    full_page: bool = False


class Finish(BaseModel):
    """The task is done, or cannot be done: say what you did and found."""

    summary: str
    success: bool = True


TOOLS: dict[str, type[BaseModel]] = {
    "navigate": Navigate,
    "login": Login,
    "read_page": ReadPage,
    "click": Click,
    "fill": Fill,
    "select_option": SelectOption,
    "check": Check,
    "press_key": PressKey,
    "hover": Hover,
    "scroll": Scroll,
    "upload": Upload,
    "handle_dialogs": HandleDialogs,
    "switch_tab": SwitchTab,
    "wait": Wait,
    "go_back": GoBack,
    "screenshot": Screenshot,
    "finish": Finish,
}
TOOL_BY_CLASS: dict[str, str] = {cls.__name__: name for name, cls in TOOLS.items()}
FINISH = Finish.__name__
