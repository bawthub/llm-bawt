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
from dataclasses import dataclass
from urllib.parse import quote

import httpx

from llm_bawt.integrations.notify_bell import bell_http, bell_link

logger = logging.getLogger(__name__)

SEND_PATH = "/internal/web-push/send"
# BawtHub sends to all devices in parallel with a 10 s per-device limit;
# wait longer than that so a confirmed delivery isn't reported as unknown.
SEND_TIMEOUT = httpx.Timeout(5.0, read=15.0)


@dataclass(frozen=True)
class PushPicture:
    """A stored picture sent like a picture text (TASK-4260).

    A push carries app paths, never the bytes: the device loads them with the
    user's own sign-in, and shows the text alone when it can't.
    """
    asset_id: str
    sender_has_portrait: bool = False


def web_push_body(payload: dict, *, message: str, bot_id: str, urgency: str, url: str | None,
                  user_id: str | None, picture: PushPicture | None = None,
                  tag: str | None = None) -> dict:
    """The internal route's body. Tapping opens the link, else the bot's chat."""
    body = {"userId": user_id, "botId": bot_id, "title": payload["title"],
            "body": payload["message"],
            "url": bell_link(url) or f"/chat/{bot_id}", "tag": f"bawthub-{tag or bot_id}",
            "urgency": urgency}
    if picture:
        # Its own tag: the next push from this bot doesn't wipe an unseen picture.
        body |= {"tag": f"bawthub-{picture.asset_id}",
                 "image": f"/api/chat/uploads/{picture.asset_id}/preview"}
        if picture.sender_has_portrait:
            body["icon"] = f"/api/llm/profiles/bot/{quote(bot_id, safe='')}/portrait"
    return body


def channel_result(reply: dict) -> str:
    devices, sent = int(reply.get("devices") or 0), int(reply.get("sent") or 0)
    if devices == 0:
        return "no_devices"
    if sent == devices:
        return "sent"
    return "partial:webpush_error" if sent else "webpush_error:failed"


async def send_web_push(body: dict, http: httpx.AsyncClient | None = None) -> str:
    try:
        if http is None:
            async with bell_http() as client:
                response = await client.post(SEND_PATH, json=body, timeout=SEND_TIMEOUT)
        else:
            response = await http.post(SEND_PATH, json=body, timeout=SEND_TIMEOUT)
    except (httpx.ConnectError, httpx.ConnectTimeout) as error:
        logger.warning("web push unreachable: %s", type(error).__name__)
        return "webpush_error:unreachable"
    except httpx.HTTPError as error:
        logger.warning("web push outcome unknown: %s", type(error).__name__)
        return "unknown"
    except Exception as error:  # e.g. no service token: a channel failure, not a crash
        logger.warning("web push not sent: %s", type(error).__name__)
        return "webpush_error:unavailable"
    if not response.is_success:
        logger.warning("web push returned HTTP %s", response.status_code)
        return f"webpush_error:{response.status_code}"
    try:
        reply = response.json()
    except ValueError:
        return "unknown"
    return channel_result(reply if isinstance(reply, dict) else {})
