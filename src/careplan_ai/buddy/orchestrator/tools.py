"""Open Care's tools, called with the signed-in user's own token.

Open Care (Java) runs every tool as that user - so it checks every permission, keeps each
record's label (S1, S2 ...) for the whole question and links the sources. This service never
reads Open Care's database. The token is only ever sent to the tool URL Java gave, and is never
logged.
"""

import time
from typing import Any, Protocol

import httpx

from careplan_ai.buddy.agent_schemas import ARG_NAMES
from careplan_ai.core.config import get_settings
from careplan_ai.core.logging import get_logger

logger = get_logger(__name__)


class ToolRunner(Protocol):
    async def run(self, name: str, args: dict[str, Any]) -> dict[str, Any]: ...


def _java_args(value: Any) -> Any:
    """Java's argument names (from_date -> from), empty values left out, at any depth."""
    if isinstance(value, dict):
        return {
            ARG_NAMES.get(k, k): _java_args(v)
            for k, v in value.items()
            if v not in (None, "", [], {})
        }
    if isinstance(value, list):
        return [_java_args(v) for v in value]
    return value


class OpenCareTools:
    """POST {tool_url} {"request_id", "name", "args"} with the user's X-Authorization."""

    def __init__(self, tool_url: str, token: str, request_id: str,
                 client: httpx.AsyncClient | None = None) -> None:
        self.tool_url = tool_url
        self.request_id = request_id
        self._headers = {"X-Authorization": token, "Content-Type": "application/json"}
        self._client = client
        self.calls: list[dict[str, Any]] = []

    async def run(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        java_args = _java_args(args)
        body = {"request_id": self.request_id, "name": name, "args": java_args}
        started = time.monotonic()
        client = self._client or httpx.AsyncClient()
        try:
            response = await client.post(
                self.tool_url, json=body, headers=self._headers,
                timeout=get_settings().buddy_orch_tool_seconds,
            )
            if response.status_code in (401, 403):
                result: dict[str, Any] = {"ok": False, "error": "Not allowed for this user"}
            elif response.status_code >= 400:
                result = {"ok": False, "error": f"Open Care returned {response.status_code}"}
            else:
                result = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            result = {"ok": False, "error": f"Open Care could not be reached: {type(exc).__name__}"}
        finally:
            if self._client is None:
                await client.aclose()
        items = result.get("items") if isinstance(result, dict) else None
        self.calls.append({"name": name, "args": java_args, "ok": bool(result.get("ok")),
                           "records": len(items) if isinstance(items, list) else 0})
        logger.info("buddy_orch_tool", request_id=self.request_id, tool=name,
                    ok=bool(result.get("ok")), ms=int((time.monotonic() - started) * 1000))
        return result
