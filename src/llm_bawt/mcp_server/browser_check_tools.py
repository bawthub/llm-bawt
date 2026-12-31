"""Short-lived BawtHub browser sessions for bot UI checks (TASK-1659).

With BawtHub sign-in sessions on, a bot's Playwright browser lands on the
sign-in page. Bot bridges hold no service token, so this tool asks BawtHub's
internal port for a sign-in link to its reserved, non-admin "browser-check"
account on the calling bot's behalf. The bot id comes from the trusted turn
capability, never from a tool argument, so every session is attributed.

The link works once, within a few minutes, and gives the browser that opens it
a one-hour session as cookies. Only the link is returned: a tool result goes to
the bot's model provider, and a session cookie must not (TASK-5023).

Configuration (deployment env, not source):
- ``BAWTHUB_BROWSER_CHECK_INTERNAL_URL``: the BawtHub internal API base whose
  deployment has sign-in on (the frontend's INTERNAL_PORT).
- ``BAWTHUB_BROWSER_CHECK_ORIGIN``: the origin the browser signs in at.
"""

from __future__ import annotations

import os
from typing import Any
from urllib.parse import urlsplit

import httpx
from agent_bridge.shared_tls import shared_tls

from ..bawthub_auth import service_auth
from .registry import mcp
from .tool_access import Access
from .task_association import current_task_turn_context

_LINK_PATH = "/internal/auth/browser-check-link"

# TASK-1794: with sign-in sessions off there is nothing to mint, and the UI
# needs no session. A 401 then means "no user selected", not "sign in".
_SESSIONS_OFF = (
    "no browser-check session is needed: sign-in sessions are off on this "
    "deployment. Open the UI directly (a 401 code=user_required means no user "
    "is selected, not a login); for curl, send the user-subject cookie or header."
)
# A 404 is ambiguous: the route 404s when sessions are off, but so does a
# wrong BAWTHUB_BROWSER_CHECK_INTERNAL_URL. Say both (review cmvv1vj1w).
_MINT_NOT_FOUND = (
    "BawtHub has no browser-check route here: either sign-in sessions are off "
    "(then " + _SESSIONS_OFF + ") or BAWTHUB_BROWSER_CHECK_INTERNAL_URL does "
    "not point at the frontend's internal port."
)
# TASK-2523: unconfigured says nothing about whether sign-in is on, so don't
# claim sessions are off (an installed sign-in tenant has this tool unset).
_NOT_CONFIGURED = (
    "browser checks are not set up on this deployment, so no session can be "
    "minted. If its UI opens without sign-in, use it directly (a 401 "
    "code=user_required means no user is selected, not a login). If it asks "
    "you to sign in, you have no login there: never ask anyone for a password; "
    "use inspect_bawthub_tasks if it is available and the owner has authorized "
    "Bot inspection."
)


def _config() -> tuple[str, str] | None:
    base = os.getenv("BAWTHUB_BROWSER_CHECK_INTERNAL_URL", "").strip().rstrip("/")
    origin = os.getenv("BAWTHUB_BROWSER_CHECK_ORIGIN", "").strip().rstrip("/")
    if not base or not origin:
        return None
    return base, origin


def _host(origin: str) -> str | None:
    parts = urlsplit(origin)
    return parts.hostname if parts.scheme in ("http", "https") else None


@mcp.tool(
    name="browser_check_session",
    access=Access.NOT_HISTORY,
    description=(
        "1h non-admin BawtHub sign-in for your UI checks: open signInUrl in the test "
        "browser. Works once, within 5 min. Never print cookies."
    ),
)
async def browser_check_session() -> dict[str, Any]:
    """A one-use link that signs a test browser in for 1h as a non-admin account."""
    config = _config()
    if config is None:
        return {"error": _NOT_CONFIGURED}
    base, origin = config
    if not _host(origin):
        return {"error": "BAWTHUB_BROWSER_CHECK_ORIGIN is not an http(s) origin"}
    try:
        bot_id = current_task_turn_context().bot_id
    except Exception:
        return {"error": "a browser-check session needs a trusted bot turn"}
    if not bot_id:
        return {"error": "a browser-check session needs a trusted bot turn"}
    try:
        async with httpx.AsyncClient(verify=shared_tls(), base_url=base, timeout=10.0, auth=service_auth()) as client:
            response = await client.post(_LINK_PATH, headers={"X-Agent-Bot-Id": bot_id})
            response.raise_for_status()
            link = response.json()
    except httpx.HTTPStatusError as error:
        if error.response.status_code == 404:
            # The route answers 404 whenever sessions are off.
            return {"error": _MINT_NOT_FOUND, "status": 404}
        try:
            payload = error.response.json()
        except Exception:
            payload = None
        message = payload.get("error") if isinstance(payload, dict) else None
        return {"error": str(message or error), "status": error.response.status_code}
    except httpx.HTTPError as error:
        return {"error": f"BawtHub is unreachable: {type(error).__name__}"}
    return {
        "signInUrl": f"{origin}{link['path']}",
        "linkExpiresAt": link.get("linkExpiresAt"),
        "origin": origin,
        "entityId": link.get("entityId"),
        "use": (
            "Open signInUrl once, first: page.goto(signInUrl), or "
            "context.request.get(signInUrl) in a script. That browser context is "
            "then signed in for 1h."
        ),
    }
