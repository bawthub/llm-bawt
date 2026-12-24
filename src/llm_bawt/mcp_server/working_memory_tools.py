"""Trusted-capability MCP tools for working memory (docs/WORKING_MEMORY.md 6.1).

No tool takes a bot or user: identity comes only from the signed turn
capability, and a missing, expired or malformed one is refused, reads included.
Refusals come back as tool errors (``isError``) whose text is
``{"error": code, ...}`` JSON, never as an empty result.
"""
from __future__ import annotations

import asyncio
import json
import logging
from functools import lru_cache
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from llm_bawt.task_turn_context import TaskTurnContextError
from llm_bawt.working_memory.contracts import (
    MAX_BLOCKER,
    MAX_BLOCKERS,
    MAX_CHECKPOINT,
    MAX_NEXT_ACTION,
    MAX_OBJECTIVE,
    WorkingMemoryError,
    coerce_idempotency_key,
)
from llm_bawt.working_memory.service import WorkingMemoryService

from .registry import mcp
from .tool_access import Access
from .task_association import current_task_turn_context
from mcp.types import CallToolResult, TextContent, ToolAnnotations

OpenStatus = Literal["planned", "active", "blocked"]
Status = Literal["planned", "active", "blocked", "done", "cancelled"]
ClearableField = Literal["next_action", "checkpoint", "priority"]
# Caps in the schema so callers see them before they fail (TASK-3353). Published
# only: contracts.py enforces them, so the refusal states the actual length (TASK-3719).
Objective = Annotated[str, Field(json_schema_extra={"maxLength": MAX_OBJECTIVE})]
NextAction = Annotated[str, Field(json_schema_extra={"maxLength": MAX_NEXT_ACTION})]
Checkpoint = Annotated[str, Field(json_schema_extra={"maxLength": MAX_CHECKPOINT})]
Blocker = Annotated[str, Field(json_schema_extra={"maxLength": MAX_BLOCKER})]
Blockers = Annotated[list[Blocker], Field(json_schema_extra={"maxItems": MAX_BLOCKERS})]

logger = logging.getLogger(__name__)


class Ref(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: str
    id: str
    label: str | None = None
    excerpt: str | None = None


@lru_cache(maxsize=1)
def _service() -> WorkingMemoryService:
    from llm_bawt.utils.config import Config
    from llm_bawt.utils.db import get_shared_engine
    return WorkingMemoryService(get_shared_engine(Config()))


def _dump(value: Any) -> str:
    # A string avoids FastMCP's second structured-output copy.
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _refs(refs: list[Ref] | None) -> list[dict[str, Any]] | None:
    return None if refs is None else [ref.model_dump(exclude_none=True) for ref in refs]


def _refused(error: dict[str, Any]) -> CallToolResult:
    """A refusal as a real tool error, so callers and call records see a failure (TASK-3719)."""
    return CallToolResult(content=[TextContent(type="text", text=_dump(error))], is_error=True)


async def _call(operation) -> str | CallToolResult:
    try:
        context = current_task_turn_context()
    except TaskTurnContextError:
        return _refused({"error": "unauthorized", "message": "a trusted turn capability is required"})
    try:
        return _dump(await asyncio.to_thread(operation, _service(), context))
    except WorkingMemoryError as error:
        return _refused(error.as_dict())
    except Exception:
        logger.exception("working memory tool failed")
        return _refused({"error": "unavailable", "message": "working memory unavailable"})


def _without_empty(listing: Any) -> Any:
    """TASK-2249: items leave out null and empty fields; a missing field is null."""
    if isinstance(listing, dict) and isinstance(listing.get("items"), list):
        listing = {**listing, "items": [
            {k: v for k, v in item.items() if v not in (None, "", [], {})} if isinstance(item, dict) else item
            for item in listing["items"]
        ]}
    return listing


@mcp.tool(
    name="working_memory_list",
    access=Access.SELF,
    description=(
        "Read your own working-memory items for the current user from trusted turn identity; "
        "open only unless include_archived."
    ),
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def working_memory_list(include_archived: bool = False, bot_id: str | None = None,
                              item_id: str | None = None) -> str:
    """List working-memory items for this user; open items unless include_archived. Null/empty fields are omitted.
    Prompt lines are summaries: item_id returns that one item with every field (checkpoint, blockers, refs, full next_action).
    bot_id reads another non-private bot's list (read-only); in_prompt says whether its prompt shows each item."""
    def operation(service, context):
        archived = include_archived or bool(item_id)
        if bot_id and bot_id.strip().lower() != context.bot_id.strip().lower():
            listing = service.peer_list(context, bot_id.strip().lower(), include_archived=archived)
        else:
            listing = service.bot_list(context, include_archived=archived)
        if not item_id:
            return listing
        match = [item for item in listing.get("items", []) if str(item.get("id")) == item_id.strip()]
        if not match:
            raise WorkingMemoryError("not_found", f"no working-memory item {item_id}")
        return {"version": listing.get("version"), "item": match[0]}
    return await _call(lambda service, context: _without_empty(operation(service, context)))


@mcp.tool(
    name="working_memory_create",
    access=Access.SELF,
    description=(
        "Add an item (objective ≤160 chars, next_action ≤600). Same idempotency_key replays "
        "a retry; omit it otherwise. Open-item cap 20. initiative_link points at a task."
    ),
)
async def working_memory_create(
    objective: Objective,
    idempotency_key: str | None = None,
    next_action: NextAction | None = None,
    status: OpenStatus = "planned",
    priority: int | None = None,
    refs: list[Ref] | None = None,
    kind: Literal["personal", "initiative_link"] = "personal",
    initiative_task_id: str | None = None,
) -> str:
    """Create one item. Max chars: objective 160, next_action 600. Same idempotency_key replays."""
    fields = {
        "objective": objective, "next_action": next_action, "status": status, "priority": priority,
        "refs": _refs(refs), "kind": kind, "initiative_task_id": initiative_task_id,
    }
    key = coerce_idempotency_key(idempotency_key)
    return await _call(lambda service, context: service.bot_create(context, fields, key))


@mcp.tool(
    name="working_memory_update",
    access=Access.SELF,
    description=(
        "CAS edit: send the revision you read; a stale one errors with the current item, "
        "writes nothing. Omitted fields stay; clear nulls listed fields. done|cancelled "
        "archives. Max chars: objective 160, next_action 600, checkpoint 600."
    ),
)
async def working_memory_update(
    item_id: str,
    expected_revision: int,
    objective: Objective | None = None,
    status: Status | None = None,
    next_action: NextAction | None = None,
    blockers: Blockers | None = None,
    checkpoint: Checkpoint | None = None,
    priority: int | None = None,
    refs: list[Ref] | None = None,
    clear: list[ClearableField] | None = None,
) -> str:
    """CAS-update one item: send the revision you read, not the next one. Omitted fields stay; clear nulls
    fields you don't also set. Max chars: objective 160, next_action 600, checkpoint 600."""
    changes: dict[str, Any] = {
        name: value for name, value in (
            ("objective", objective), ("status", status), ("next_action", next_action),
            ("blockers", blockers), ("checkpoint", checkpoint), ("priority", priority), ("refs", _refs(refs)),
        ) if value is not None
    }
    for name in clear or []:
        changes.setdefault(name, None)  # a field both set and cleared keeps the set value
    return await _call(
        lambda service, context: service.bot_update(context, item_id, expected_revision, changes)
    )
