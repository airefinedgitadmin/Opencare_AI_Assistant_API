"""What the browser agent may do: which sites, which buttons, which files."""

import re
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

# Buttons that change records. Blocked unless the run allows writes.
DEFAULT_WRITE_WORDS = (
    r"\b(save|submit|delete|remove|archive|discharge|send|sign|approve|publish|upload|"
    r"create|update|confirm|reset|restore)\b"
)


# In a dialog these finish the form ("Add" in Add Care Plan saves it); on a page "Add" only opens
# one. "Yes" stays allowed: it answers "continue without saving?".
DEFAULT_DIALOG_WRITE_WORDS = r"^\W*(add|ok|done|apply)\W*$"


class GuardError(Exception):
    """An action the run does not allow."""


@dataclass
class Guard:
    allowed_hosts: list[str]
    allow_writes: bool = False
    files_dir: Path | None = None
    write_words: str = DEFAULT_WRITE_WORDS
    dialog_write_words: str = DEFAULT_DIALOG_WRITE_WORDS
    _write: re.Pattern[str] = field(init=False, repr=False)
    _dialog_write: re.Pattern[str] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._write = re.compile(self.write_words, re.IGNORECASE)
        self._dialog_write = re.compile(self.dialog_write_words, re.IGNORECASE)
        self.allowed_hosts = [h.strip().lower() for h in self.allowed_hosts if h.strip()]

    def check_url(self, url: str) -> None:
        parsed = urlparse(url)
        if parsed.scheme in ("about", "data"):
            return
        if parsed.scheme not in ("http", "https"):
            raise GuardError(f"Only http(s) pages may be opened, not {parsed.scheme}:")
        host = (parsed.hostname or "").lower()
        if not any(host == h or host.endswith("." + h) for h in self.allowed_hosts):
            raise GuardError(f"{host} is not an allowed site ({', '.join(self.allowed_hosts)})")

    def check_click(self, label: str, in_dialog: bool = False) -> None:
        """Clicking a button whose label changes records ("Save", "Delete"; "Add" in a dialog)."""
        label = label or ""
        writes = self._write.search(label) or (in_dialog and self._dialog_write.search(label))
        if not self.allow_writes and writes:
            raise GuardError(
                f'"{label.strip()[:60]}" changes records and this run is read-only '
                "(start it with --allow-writes to allow it). Leave the form instead."
            )

    def check_file(self, file_name: str) -> Path:
        if self.files_dir is None:
            raise GuardError("No folder for uploads was given (--files-dir)")
        root = self.files_dir.resolve()
        path = (root / file_name).resolve()
        if root not in path.parents or not path.is_file():
            raise GuardError(f"{file_name} is not a file in {root}")
        return path
