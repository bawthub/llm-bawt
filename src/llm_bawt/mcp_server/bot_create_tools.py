"""Create a bot, or a role for bots (TASK-4080).

* ``bots_create``: ``POST /v1/bots``, the same writer **New Bot** uses.
* ``bots_role_create``: the role tag, then its instructions.

Both forward the signed turn capability, so the app records the bot that made
the change. What the tools add:

- A new bot runs like its creator (same model and runtime) unless the call
  names another endpoint from that runtime's picker.
- The private tag and the grant managers' roles are refused, as in
  ``bots_profile_patch``; the app refuses grant tags itself.
- A role is always created without capabilities, so no bot can hand itself or
  another bot authority by making a role. A person adds capabilities. This is
  the only MCP module that writes the role catalog
  (``tests/test_grant_write_guard.py``).

An app refusal comes back in its own words, so the bot can say why.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any

from llm_bawt.bot_tags import BehaviorTag
from llm_bawt.task_turn_context import TaskTurnContextError

from .bot_grant_tools import _all_text, _error, _forward
from .bot_profile_api import request_profile
from .bot_profile_tools import BACKEND, ENDPOINT, HARNESS, MODEL, _model_assignment, _protected_roles
from .registry import mcp
from .task_api import path_id
from .task_association import current_task_turn_context
from .tool_access import Access

logger = logging.getLogger(__name__)


def _slug(name: str, joiner: str) -> str:
    return re.sub(r"[^a-z0-9]+", joiner, name.lower()).strip(joiner)


async def _creator_runtime(bot_id: str, endpoint_id: int | None) -> tuple[dict[str, Any], str | None]:
    """The creator's runtime and model, or its runtime on the chosen endpoint."""
    try:
        read = await request_profile("GET", bot_id)
        read.raise_for_status()
        profile = read.json()
    except Exception:
        logger.exception("bots_create: the creator's profile is unreadable")
        return {}, _error("unavailable", "could not read your own profile; nothing was created")
    backend = profile.get(BACKEND)
    runtime = {field: profile.get(field) for field in (BACKEND, MODEL, ENDPOINT, HARNESS, "bot_type")}
    if endpoint_id is not None:
        assignment, refused = await _model_assignment({ENDPOINT: endpoint_id}, {BACKEND: backend})
        if refused is not None:
            return {}, refused
        runtime.update(assignment or {})
    return {field: value for field, value in runtime.items() if value is not None}, None


@mcp.tool(
    name="bots_create",
    access=Access.ACTS_ON_BOT,
    description=(
        "Create a bot the user asked for: name, personality, optional role tags; your own model "
        "unless endpoint_id. Ask first if it's your idea. Errors say why; nothing was saved."
    ),
)
async def bots_create(
    name: str,
    system_prompt: str,
    description: str = "",
    tags: list[str] | None = None,
    slug: str | None = None,
    avatar: str | None = None,
    endpoint_id: int | None = None,
) -> str:
    """Create a new bot in this installation.

    Args:
        name: The name people see.
        system_prompt: Who the bot is and how it works, written to it ("You are ...").
        description: One line on what it is for; shown to people and other bots.
        tags: Role tags it holds. They must exist: ``bots_profile_patch`` without
            ``changes`` lists them, ``bots_role_create`` adds one. The private
            tag and grant tags are refused.
        slug: Its permanent ID; made from the name when left out.
        avatar: One emoji.
        endpoint_id: Another model from your runtime's list (``bots_profile_patch``
            on yourself without ``changes``). Left out, it uses your model.
    """
    try:
        turn = current_task_turn_context()
    except TaskTurnContextError:
        return _error("unauthorized", "a trusted turn capability is required")
    if not _all_text(name, system_prompt):
        return _error("invalid_request", "name and system_prompt are required")
    new_slug = slug.strip().lower() if isinstance(slug, str) and slug.strip() else _slug(name, "-")
    if not new_slug:
        return _error("invalid_request", "give a slug: the name has no letters a-z or digits")
    wanted = sorted({tag.strip() for tag in tags or [] if tag.strip()})
    if BehaviorTag.PRIVATE in wanted:
        return _error("private_tag_locked", "only a person can make a bot private")
    if wanted:
        try:
            locked = sorted(await asyncio.to_thread(_protected_roles) & set(wanted))
        except Exception:
            logger.exception("bots_create: protected roles unreadable")
            return _error("unavailable", "bot tag policy unavailable; nothing was created")
        if locked:
            return _error("tag_locked", f"only a person can give a bot these roles: {locked}", tags=locked)
    runtime, refused = await _creator_runtime(turn.bot_id, endpoint_id)
    if refused is not None:
        return refused
    result = json.loads(await _forward("POST", "/v1/bots", {
        "slug": new_slug, "name": name.strip(), "system_prompt": system_prompt.strip(),
        "description": description.strip(), "tags": wanted,
        "uses_tools": True, "uses_search": True, **runtime,
        **({"avatar": avatar.strip()} if isinstance(avatar, str) and avatar.strip() else {}),
    }, unknown="the outcome is unknown; look for the bot with bots_list_available before trying again"))
    if "error" in result:
        return json.dumps(result, ensure_ascii=False)
    return json.dumps({"created": {field: result.get(field) for field in (
        "slug", "name", "description", "tags", MODEL, BACKEND)}}, ensure_ascii=False)


@mcp.tool(
    name="bots_role_create",
    access=Access.NOT_HISTORY,
    description=(
        "Create a role tag the user asked for: name, what it is for and instructions its bots "
        "follow. No capabilities: a person adds those. Assign with bots_create/bots_profile_patch."
    ),
)
async def bots_role_create(name: str, description: str, instructions: str, slug: str | None = None) -> str:
    """Create a role that bots can hold.

    Args:
        name: The role's name, such as "Researcher".
        description: One line on what bots with this role do.
        instructions: What every bot holding it is told, added to its prompt.
        slug: Its ID (a-z, 0-9, _); made from the name when left out.
    """
    try:
        turn = current_task_turn_context()
    except TaskTurnContextError:
        return _error("unauthorized", "a trusted turn capability is required")
    if not _all_text(name, description, instructions):
        return _error("invalid_request", "name, description and instructions are required")
    tag = slug.strip().lower() if isinstance(slug, str) and slug.strip() else _slug(name, "_")
    unknown = "the outcome is unknown; check the tag catalog before trying again"
    created = json.loads(await _forward("POST", "/v1/bot-tags", {
        "slug": tag, "name": name.strip(), "description": description.strip(), "capabilities": [],
    }, unknown=unknown))
    if "error" in created:
        return json.dumps(created, ensure_ascii=False)
    saved = json.loads(await _forward("PUT", f"/v1/bot-tags/{path_id(tag)}/instructions", {
        "body": instructions.strip(), "updated_by": f"bot:{turn.bot_id}"}, unknown=unknown))
    if "error" in saved:
        return _error("instructions_not_saved", "the role was created, but its instructions were not "
                      f"saved: {saved.get('message')}", role=tag)
    return json.dumps({"created": {"slug": tag, "name": saved.get("name"),
                                   "description": saved.get("description"), "capabilities": []}},
                      ensure_ascii=False)
