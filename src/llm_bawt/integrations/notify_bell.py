"""Bell history for phone pushes (TASK-2002).

A push that reached Home Assistant (``sent`` or ``partial:*``) is also
recorded as one BawtHub notification-center entry, so the bell is the push
history. Recording is best-effort: the push already happened, so a BawtHub
failure never changes the push result. The internal route upserts on the
push id, so a retry can't add a second entry. A reminder (TASK-4087) is
recorded first, with result ``reminder``, and pushed only if it stays unread.
Logs carry the push id and an HTTP status or error type, never the pushed text.
"""
from __future__ import annotations

import logging
import os
from urllib.parse import urlsplit, urlunsplit

import httpx
from agent_bridge.shared_tls import shared_tls

logger = logging.getLogger(__name__)

BELL_PATH = "/internal/notifications/push"
HISTORY_PATH = "/internal/notifications"
_TIMEOUT = httpx.Timeout(5.0)


def bell_base_url() -> str:
    return (os.getenv("BAWTHUB_NOTIFICATIONS_INTERNAL_URL")
            or os.getenv("BAWTHUB_TASK_ASSOCIATION_INTERNAL_URL")
            or "http://frontend-prod:3002").rstrip("/")


def bell_http() -> httpx.AsyncClient:
    from llm_bawt.bawthub_auth import service_auth
    return httpx.AsyncClient(verify=shared_tls(), base_url=bell_base_url(), timeout=_TIMEOUT, auth=service_auth())


def delivered(result: str) -> bool:
    """Whether at least one phone received the push."""
    return result == "sent" or result.startswith("partial:")


def bell_link(url: str | None) -> str | None:
    """The app path of an already-validated push link, for in-app navigation."""
    if not url:
        return None
    if not (url.startswith("/") and not url.startswith("//")):
        parts = urlsplit(url)
        url = urlunsplit(("", "", parts.path or "/", parts.query, parts.fragment))
    # BawtHub refuses a path a browser could read as another origin; drop the
    # link rather than lose the entry.
    if url.startswith("//") or any(c == "\\" or ord(c) < 32 or ord(c) == 127 for c in url):
        return None
    return url


async def record_push_bell(http: httpx.AsyncClient, *, push_id: str, bot_id: str,
                           user_id: str, title: str, message: str, urgency: str,
                           link: str | None, result: str) -> bool:
    """POST one bell entry for a delivered push; False (logged) on any failure."""
    body = {"pushId": push_id, "botId": bot_id, "userId": user_id, "title": title,
            "message": message, "urgency": urgency, "link": bell_link(link),
            "result": result}
    try:
        response = await http.post(BELL_PATH, json=body)
    except httpx.HTTPError as error:
        logger.warning("notify bell %s not recorded: %s", push_id, type(error).__name__)
        return False
    if not response.is_success:
        logger.warning("notify bell %s not recorded: HTTP %s", push_id, response.status_code)
        return False
    return True


async def push_bell_read(http: httpx.AsyncClient, *, push_id: str, user_id: str) -> bool:
    """Whether the user has already seen this entry; False when it can't be told."""
    try:
        response = await http.get(HISTORY_PATH, params={"user": user_id, "push_id": push_id})
        items = response.json().get("items") if response.is_success else None
    except (httpx.HTTPError, ValueError) as error:
        logger.warning("notify bell %s not readable: %s", push_id, type(error).__name__)
        return False
    return bool(items and items[0].get("read"))
