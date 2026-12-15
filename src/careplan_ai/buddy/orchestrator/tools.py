"""Open Care's tools, called with the signed-in user's own token.

Open Care (Java) runs every tool as that user - so it checks every permission, keeps each
record's label (S1, S2 ...) for the whole question and links the sources. This service never
reads Open Care's database. The token is only ever sent to the tool URL Java gave, and is never
logged.

One question never runs the same look-up twice: a repeat (the same tool and arguments - for the
home's documents the same words in any order) gets the first call's result and is not listed
again in what Buddy did. The home's documents are searched at most
`buddy_orch_document_searches` times per question.
"""

import asyncio
import json
import re
import time
from typing import Any, Protocol

import httpx

from careplan_ai.buddy.agent_schemas import ARG_NAMES
from careplan_ai.core.config import get_settings
from careplan_ai.core.logging import get_logger

logger = get_logger(__name__)

DOCUMENTS = "home_documents"
_WORD = re.compile(r"[a-z0-9']+")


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


def _same(value: Any) -> Any:
    """Arguments as compared for repeats: text trimmed and in lower case, at any depth."""
    if isinstance(value, dict):
        return {k: _same(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_same(v) for v in value]
    if isinstance(value, str):
        return " ".join(value.lower().split())
    return value


def call_key(name: str, java_args: dict[str, Any]) -> str:
    """One look-up's identity. The home's documents: the set of words searched, in any order."""
    args = _same(java_args)
    if name == DOCUMENTS and isinstance(args.get("query"), str):
        args["query"] = " ".join(sorted(set(_WORD.findall(args["query"]))))
    return name + json.dumps(args, sort_keys=True, default=str)


def documents_limit_result() -> dict[str, Any]:
    return {
        "ok": True,
        "items": [],
        "note": "The home's documents were already searched for this question: use what was "
        "found.",
    }


class OpenCareTools:
    """POST {tool_url} {"request_id", "name", "args"} with the user's X-Authorization."""

    def __init__(self, tool_url: str, token: str, request_id: str,
                 client: httpx.AsyncClient | None = None) -> None:
        self.tool_url = tool_url
        self.request_id = request_id
        self._headers = {"X-Authorization": token, "Content-Type": "application/json"}
        self._client = client
        self.calls: list[dict[str, Any]] = []
        self._results: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._documents = 0
        self._announced: set[str] = set()
        self._announced_documents = 0

    def fresh(self, name: str, args: dict[str, Any]) -> bool:
        """True the first time this look-up is asked for (and within the document limit): only
        those are shown as a step. Call once per call, in order, before running them."""
        key = call_key(name, _java_args(args))
        if key in self._announced:
            return False
        if name == DOCUMENTS:
            if self._announced_documents >= get_settings().buddy_orch_document_searches:
                return False
            self._announced_documents += 1
        self._announced.add(key)
        return True

    async def run(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        java_args = _java_args(args)
        key = call_key(name, java_args)
        earlier = self._results.get(key)
        if earlier is not None:
            logger.info("buddy_orch_tool_repeat", request_id=self.request_id, tool=name)
            return await asyncio.shield(earlier)
        if name == DOCUMENTS:
            if self._documents >= get_settings().buddy_orch_document_searches:
                logger.info("buddy_orch_tool_limit", request_id=self.request_id, tool=name)
                return documents_limit_result()
            self._documents += 1
        pending: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self._results[key] = pending
        try:
            result = await self._call(name, java_args)
        except BaseException:
            self._results.pop(key, None)
            pending.cancel()
            raise
        pending.set_result(result)
        if not result.get("ok"):
            self._results.pop(key, None)  # a failed look-up may be tried again
        return result

    async def _call(self, name: str, java_args: dict[str, Any]) -> dict[str, Any]:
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
