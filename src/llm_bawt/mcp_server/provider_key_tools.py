"""``provider_key`` (TASK-4695): a bot changes a provider's API key with a secret it already holds.

A gated tool (``tool_gates``): the call reaches this function only on an admin's
own request in the turn (``providers.key_consent``, adding only) or on their
Approve. It carries the name of a stored secret, never a value; the app reads
the key and saves it the way Settings does.
"""
from __future__ import annotations

from typing import Any, Literal

import httpx
from agent_bridge.shared_tls import shared_tls

from ..bawthub_auth import service_auth
from ..bot_access import BotAccessError
from ..service_urls import app_url
from .approval_interceptor import current_approved_caller_context
from .bot_access_identity import current_turn_id, signed_caller
from .registry import mcp
from .tool_access import Access

# The provider checks the key, then the model list reloads.
TIMEOUT_SECONDS = 50


def bind(arguments: dict[str, Any]) -> dict[str, Any]:
    """The call pinned to the exact key it changes, as the card shows it."""
    from ..providers import key_changes
    from ..utils.config import config
    from ..utils.db import get_shared_engine
    from .tool_gates import GateRefused

    asked = {name: str(arguments.get(name) or "") for name in ("action", "provider", "key_name", "secret", "new_name")}
    engine = get_shared_engine(config)
    if engine is None:
        raise GateRefused("The key store is unavailable")
    try:
        return {**asked, "planned": key_changes.plan(config, engine, **asked)}
    except key_changes.KeyChangeError as error:
        raise GateRefused(str(error)) from None


def prompt(arguments: dict[str, Any]) -> str:
    from ..providers import key_changes

    return key_changes.question(arguments["planned"])


def consent(arguments: dict[str, Any], caller: dict[str, Any]) -> str | None:
    """The admin's own request this call may run on, spent for it; None asks with the card."""
    from ..content_provenance import ContentTurn
    from ..providers import key_consent
    from ..utils.config import config
    from ..utils.db import get_shared_engine

    planned = arguments["planned"]
    # Any other tool may have read something (a page through the shell, an email)
    # that told the bot which key to use, so then a person looks at the card.
    if planned["action"] != "add" or not caller["only_key_steps"]:
        return None
    return key_consent.claim(get_shared_engine(config), ContentTurn(
        caller["bot_id"], caller["user_id"], caller["turn_id"], caller["trigger_message_id"]), planned["provider_id"])


def give_back(request: str) -> None:
    """The add failed, so the same request may try once more."""
    from ..providers import key_consent
    from ..utils.config import config
    from ..utils.db import get_shared_engine

    key_consent.release(get_shared_engine(config), request)


@mcp.tool(
    access=Access.NOT_HISTORY,
    description=(
        "Add, replace, rename or remove a provider's API key (Settings > Models) with a key you already have. "
        "secret: a stored secret's name, never the key; from a vault: command | bawt-secret --share. "
        "An add an admin's message plainly asks for is done at once if you use no other tool first, "
        "else on an Approve card. "
        "No key yet? secret_request with provider."
    ),
)
async def provider_key(
    action: Literal["add", "replace", "rename", "remove"],
    provider: str,
    key_name: str = "",
    secret: str = "",
    new_name: str = "",
    planned: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Change a provider's API key.

    provider: e.g. anthropic, openai, tavily. key_name: which key, or the new
    key's name. new_name: for rename. planned: filled in by the server.
    """
    try:
        caller = signed_caller()
    except BotAccessError:
        caller = None
    if caller is None or not planned:
        return {"status": "denied", "error": "This change needs the user's request or approval"}
    approved = current_approved_caller_context()
    turn_id = approved.turn_id if approved else current_turn_id(caller.bot_id, caller.user_id)
    async with httpx.AsyncClient(verify=shared_tls(), timeout=TIMEOUT_SECONDS, auth=service_auth()) as client:
        reply = await client.post(app_url() + "/v1/internal/provider-keys", json={
            "action": action, "provider": provider, "key_name": key_name, "secret": secret, "new_name": new_name,
            "planned": planned, "bot_id": caller.bot_id, "user_id": caller.user_id, "turn_id": turn_id or ""})
    if reply.is_success:
        return reply.json()
    try:
        detail = reply.json()["detail"]
    except (ValueError, KeyError, TypeError):
        detail = None
    return {"status": "failed", "error": detail if isinstance(detail, str) else "The key could not be changed"}
