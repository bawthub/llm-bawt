"""Web push channel for ``notify_user`` (TASK-2812).

BawtHub owns the device subscriptions and the VAPID keys and does the
sending; this module posts one push to its service-authenticated internal
route and maps the reply to a channel result:

* ``sent``: every enabled device accepted it.
* ``partial:webpush_error``: some did, some didn't.
* ``webpush_error:<failed|status|unreachable>``: none did.
* ``unknown``: the request may have reached BawtHub before it failed.
* ``no_devices``: the user has no enabled device; not a try.

Logs carry an HTTP status or error type, never the pushed text.
"""
from __future__ import annotations

import logging
from typing import NamedTuple

import httpx

from llm_bawt.integrations.notify_bell import bell_http, bell_link

logger = logging.getLogger(__name__)

SEND_PATH = "/internal/web-push/send"
CAN_RING_PATH = "/internal/web-push/can-ring"
# BawtHub sends to all devices in parallel with a 10 s per-device limit;
# wait longer than that so a confirmed delivery isn't reported as unknown.
SEND_TIMEOUT = httpx.Timeout(5.0, read=15.0)


class WebPushReply(NamedTuple):
    result: str
    #: Devices that were told to ring (TASK-4242); the rest got an ordinary notification.
    rang: int = 0


def web_push_body(payload: dict, *, message: str, bot_id: str, urgency: str, url: str | None,
                  user_id: str | None, picture: str | None = None, icon: str | None = None,
                  ring: bool = False, tag: str | None = None) -> dict:
    """The internal route's body. Tapping opens the link, else the bot's chat.

    ``picture`` is a stored asset sent like a picture text (TASK-4260), ``icon``
    the sender's portrait. A push carries app paths, never the bytes: the device
    loads them with the user's own sign-in, and shows the text alone when it can't.
    """
    body = {"userId": user_id, "botId": bot_id, "title": payload["title"],
            "body": payload["message"],
            "url": bell_link(url) or f"/chat/{bot_id}", "tag": f"bawthub-{tag or bot_id}",
            "urgency": urgency}
    if picture:
        # Its own tag: the next push from this bot doesn't wipe an unseen picture.
        body |= {"tag": f"bawthub-{picture}",
                 "image": f"/api/chat/uploads/{picture}/preview"}
    if icon:
        body["icon"] = icon
    if ring:
        body["ring"] = True
    return body


def channel_result(reply: dict) -> str:
    devices, sent = int(reply.get("devices") or 0), int(reply.get("sent") or 0)
    if devices == 0:
        return "no_devices"
    if sent == devices:
        return "sent"
    return "partial:webpush_error" if sent else "webpush_error:failed"


async def send_web_push(body: dict, http: httpx.AsyncClient | None = None) -> WebPushReply:
    try:
        if http is None:
            async with bell_http() as client:
                response = await client.post(SEND_PATH, json=body, timeout=SEND_TIMEOUT)
        else:
            response = await http.post(SEND_PATH, json=body, timeout=SEND_TIMEOUT)
    except (httpx.ConnectError, httpx.ConnectTimeout) as error:
        logger.warning("web push unreachable: %s", type(error).__name__)
        return WebPushReply("webpush_error:unreachable")
    except httpx.HTTPError as error:
        logger.warning("web push outcome unknown: %s", type(error).__name__)
        return WebPushReply("unknown")
    except Exception as error:  # e.g. no service token: a channel failure, not a crash
        logger.warning("web push not sent: %s", type(error).__name__)
        return WebPushReply("webpush_error:unavailable")
    if not response.is_success:
        logger.warning("web push returned HTTP %s", response.status_code)
        return WebPushReply(f"webpush_error:{response.status_code}")
    try:
        reply = response.json()
    except ValueError:
        return WebPushReply("unknown")
    reply = reply if isinstance(reply, dict) else {}
    return WebPushReply(channel_result(reply), int(reply.get("rang") or 0))


async def _reach(user_id: str, what: str) -> bool | None:
    try:
        async with bell_http() as http:
            response = await http.get(CAN_RING_PATH, params={"user": user_id})
        return bool(response.raise_for_status().json()[what])
    except Exception as error:
        logger.warning("web push: could not check the user's devices: %s", type(error).__name__)
        return None


async def can_ring(user_id: str) -> bool | None:
    """Whether any device of the user's can ring; None when that couldn't be checked."""
    return await _reach(user_id, "canRing")


async def has_device(user_id: str) -> bool | None:
    """Whether any device of the user's has notifications on; None when that couldn't be checked."""
    return await _reach(user_id, "hasDevice")
