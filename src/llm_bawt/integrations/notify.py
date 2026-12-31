"""Phone push notifications (TASK-1531, TASK-2812).

Each push goes to two channels side by side:

* BawtHub web push to every device the user enabled in the app
  (:mod:`.notify_web_push`); needs no setting.
* Home Assistant ``notify`` services, when the setting lists any.

Quiet hours, limits and the optional HA targets come from the global
``notify`` runtime setting, never from source::

    {"ha_services": ["mobile_app_<device>"],
     "quiet_hours": {"start": "22:00", "end": "07:00", "timezone": "<IANA zone>"},
     "per_bot_interval_seconds": 600, "global_per_hour": 6,
     "dedupe_window_seconds": 3600}

Every key is optional. The Home Assistant URL and token are the shared
integration credentials (:mod:`.ha_credentials`), resolved per call. Results
never carry the token or a response body.
"""
from __future__ import annotations

import asyncio
import logging
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, time as dtime, timezone
from urllib.parse import quote, urlsplit
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx

from llm_bawt.integrations.ha_credentials import (
    HACredentials, resolve_ha_credentials,
)
from llm_bawt.integrations.notify_store import Limits, NotifyStore
from llm_bawt.runtime_settings import RuntimeSettingsStore
from llm_bawt.providers.connection_secrets import ConnectionUnavailable

logger = logging.getLogger(__name__)

#: A call the user asked for has no rate limit, and its key never expires: the window
#: lets a repeat through once it is news again, which the same call never is.
RING_LIMITS = Limits(0, sys.maxsize, sys.maxsize)

SETTING_KEY = "notify"
URGENCIES = ("normal", "high")
_SERVICE = re.compile(r"[a-z0-9_]+")
_CLOCK = re.compile(r"([01]\d|2[0-3]):([0-5]\d)")
_TIMEOUT = httpx.Timeout(10.0)


class NotifyNotConfigured(ValueError):
    """The ``notify`` setting is absent or unusable; the message says why."""


@dataclass(frozen=True)
class QuietHours:
    start: dtime
    end: dtime
    zone: ZoneInfo

    def active(self, now: datetime) -> bool:
        local = now.astimezone(self.zone).time()
        if self.start <= self.end:
            return self.start <= local < self.end
        return local >= self.start or local < self.end  # wraps past midnight


@dataclass(frozen=True)
class NotifySettings:
    services: tuple[str, ...]
    quiet_hours: QuietHours | None = None
    limits: Limits = field(default_factory=lambda: Limits(600, 6, 3600))

    @classmethod
    def load(cls, config) -> NotifySettings:
        raw = RuntimeSettingsStore(config).get_scope_settings("global", "*").get(SETTING_KEY)
        return cls.parse(raw)

    @classmethod
    def parse(cls, raw) -> NotifySettings:
        # TASK-2812: web push needs no setting, so an absent one means "web
        # push only, default limits". Home Assistant services are optional.
        if raw is None:
            raw = {}
        if not isinstance(raw, dict):
            raise NotifyNotConfigured("notify setting must be an object")
        services = raw.get("ha_services", [])
        if (not isinstance(services, list)
                or not all(isinstance(s, str) and _SERVICE.fullmatch(s) for s in services)):
            raise NotifyNotConfigured("notify.ha_services must be a list of notify service names")
        return cls(services=tuple(dict.fromkeys(services)),
                   quiet_hours=_quiet_hours(raw.get("quiet_hours")),
                   limits=Limits(_positive(raw, "per_bot_interval_seconds", 600),
                                 _positive(raw, "global_per_hour", 6),
                                 _positive(raw, "dedupe_window_seconds", 3600)))


def _positive(raw: dict, key: str, default: int) -> int:
    value = raw.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise NotifyNotConfigured(f"notify.{key} must be a positive integer")
    return value


def _quiet_hours(raw) -> QuietHours | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise NotifyNotConfigured("notify.quiet_hours must be an object")
    clocks = []
    for key in ("start", "end"):
        match = _CLOCK.fullmatch(str(raw.get(key, "")))
        if not match:
            raise NotifyNotConfigured(f"notify.quiet_hours.{key} must be HH:MM")
        clocks.append(dtime(int(match[1]), int(match[2])))
    try:
        zone = ZoneInfo(str(raw.get("timezone") or ""))
    except (ZoneInfoNotFoundError, ValueError):
        raise NotifyNotConfigured("notify.quiet_hours.timezone must be an IANA time zone") from None
    if clocks[0] == clocks[1]:
        raise NotifyNotConfigured("notify.quiet_hours start and end must differ")
    return QuietHours(clocks[0], clocks[1], zone)


def resolve_link(link: str | None, origin: str) -> str | None:
    """An app-relative path or a URL on the public origin, as an absolute URL."""
    if not link:
        return None
    origin = (origin or "").rstrip("/")
    if not origin:
        raise ValueError("link needs a public origin (LLM_BAWT_PUBLIC_ORIGIN); none is set")
    if link.startswith("/") and not link.startswith("//"):
        return origin + link
    parts, own = urlsplit(link), urlsplit(origin)
    if parts.scheme == own.scheme and parts.netloc == own.netloc and not parts.username:
        return link
    raise ValueError("link must be an app-relative path or a URL on the public origin")


def sender_name(bot_id: str) -> str:
    """The verified sender's display name from its bot profile, else its id."""
    try:
        from llm_bawt.bots import get_bot
        bot = get_bot(bot_id)
    except Exception:  # attribution must never block a push
        logger.warning("notify: could not resolve display name for %s", bot_id, exc_info=True)
        bot = None
    name = (getattr(bot, "name", "") or "").strip()
    return name or bot_id


def sender_portrait(bot_id: str) -> str | None:
    """The app path of the sender's portrait, or None when it has none."""
    try:
        from llm_bawt.media.bot_portraits import portrait_store
        if not portrait_store().exists(bot_id):
            return None
    except Exception:  # a push without a picture beats no push
        logger.warning("notify: could not look up a portrait for %s", bot_id, exc_info=True)
        return None
    return f"/api/llm/profiles/bot/{quote(bot_id, safe='')}/portrait"


def build_payload(message: str, *, title: str | None, urgency: str, bot_id: str,
                  url: str | None, sender: str | None = None, unrung: bool = False) -> dict:
    """The Home Assistant companion-app payload; iOS and Android keys side by side.

    Title and text come from :func:`push_text`, the one rule every surface uses.
    """
    data: dict = {"group": f"bawthub-{bot_id}"}
    if url:
        data["url"] = url          # iOS
        data["clickAction"] = url  # Android
    if urgency == "high":
        data["push"] = {"interruption-level": "time-sensitive"}  # iOS
        data["priority"] = "high"                                 # Android
        data["ttl"] = 0                                           # Android: deliver now
    shown_title, shown_message = push_text(bot_id, title, message, sender, unrung=unrung)
    return {"message": shown_message, "title": shown_title, "data": data}


#: Longest text any channel accepts (web push and the bell both cap at 1000).
MAX_TEXT = 1000


#: Around a call's text when none of the user's devices can ring (TASK-4341).
UNRUNG = "Couldn't ring you. "
UNRUNG_WHY = ("\nNone of your devices can ring. Calls need the phone app, up to date and with "
              "notifications on.")


def push_text(bot_id: str, title: str | None, message: str,
              sender: str | None = None, *, unrung: bool = False) -> tuple[str, str]:
    """``(title, text)`` shown on every surface: phone push, web push and bell.

    The title is the sender's name alone (TASK-3405), so it reads as who sent
    it and a bot can't hide or replace it through its own title text. The
    bot's own title, if any, becomes the first line of the text. ``unrung``: this
    was meant to be a call, and no device can ring; a long text is cut, never the why.
    """
    sender = (sender or bot_id).strip() or bot_id
    title = (title or "").strip()
    text = f"{title}\n{message}" if title else message
    before, after = (UNRUNG, UNRUNG_WHY) if unrung else ("", "")
    room = MAX_TEXT - len(before) - len(after)
    if len(text) > room:
        text = text[:room - 1].rstrip() + "…"
    return sender, f"{before}{text}{after}"


async def send_to_service(http: httpx.AsyncClient, credentials: HACredentials, service: str,
                          payload: dict) -> str:
    """``sent``, ``unknown`` or ``ha_error:<status|unreachable>``; never a body or the token."""
    try:
        response = await http.post(
            f"{credentials.base_url}/api/services/notify/{service}", json=payload,
            headers={"Authorization": f"Bearer {credentials.token}"}, timeout=_TIMEOUT)
    except (httpx.ConnectError, httpx.ConnectTimeout) as error:
        # Never reached HA: definitely not sent.
        logger.warning("notify %s unreachable: %s", service, type(error).__name__)
        return "ha_error:unreachable"
    except httpx.HTTPError as error:
        # Request may have been accepted before the failure: outcome unknown.
        logger.warning("notify %s outcome unknown: %s", service, type(error).__name__)
        return "unknown"
    if response.is_success:
        return "sent"
    logger.warning("notify %s returned HTTP %s", service, response.status_code)
    return f"ha_error:{response.status_code}"


#: Channel results meaning "nothing to send to here"; they don't count as a try.
ABSENT = ("no_devices", "not_connected")


async def can_alert(config, user_id: str) -> bool | None:
    """Whether a push to this user has anywhere to go; None when that couldn't be checked."""
    from llm_bawt.integrations import notify_web_push
    try:
        settings = await asyncio.to_thread(NotifySettings.load, config)
        if settings.services and await asyncio.to_thread(resolve_ha_credentials, config):
            return True
    except Exception as error:
        logger.warning("notify: could not check where a push would go: %s", type(error).__name__)
        return None
    return await notify_web_push.has_device(user_id)


def combine(results: dict[str, str]) -> str:
    """One receipt result from the per-target results that were attempted."""
    failed = [r for r in results.values() if r != "sent"]
    if not failed:
        return "sent"
    # Some phone already got it: "partial:" keeps counting toward the limits
    # so a retry can't push to that phone twice.
    if len(failed) < len(results):
        return f"partial:{failed[0]}"
    # No confirmed delivery, but one may have gone out: keep it counted.
    if "unknown" in failed:
        return "unknown"
    return failed[0]


class Notifier:
    """Settings → suppression → send to every channel → audit, for one verified bot."""

    def __init__(self, config, store: NotifyStore, http: httpx.AsyncClient, *,
                 now=lambda: datetime.now(timezone.utc), web_push=None):
        from llm_bawt.integrations.notify_web_push import send_web_push
        self.config, self.store, self.http, self.now = config, store, http, now
        self.web_push = web_push or send_web_push

    async def notify(self, bot_id: str, message: str, *, title: str | None = None,
                     urgency: str = "normal", link: str | None = None,
                     dedupe_key: str | None = None, user_id: str | None = None,
                     requested: bool = False, picture: str | None = None,
                     ring: bool = False, unrung: bool = False, tag: str | None = None) -> dict:
        """``user_id`` picks whose devices get the web push; None means the
        app's default recipients. ``requested`` is a push the user asked for (a
        reminder, a call, an approval only they can give): rate limits don't apply
        to it. ``picture`` (a stored asset) is shown by web push only; Home
        Assistant gets the text. A web push replaces the shown one with its
        ``tag``, by default the bot's last.
        ``ring`` rings the devices that can as a call from this bot, and the
        receipt's ``rang`` says whether any did. The caller has checked that
        the user asked for the call. ``unrung``: it also found that no device
        can ring, so the call goes as an ordinary push that says so."""
        if urgency not in URGENCIES:
            raise ValueError("urgency must be normal or high")
        audit = (bot_id, urgency, message, dedupe_key)

        async def done(result: str, **extra) -> dict:
            row = await asyncio.to_thread(self.store.record, *audit, result)
            return {"result": result, "id": row, **extra}

        try:
            url = resolve_link(link, self.config.PUBLIC_ORIGIN)
        except ValueError as error:
            return await done("refused:invalid_link", detail=str(error))

        try:
            settings = await asyncio.to_thread(NotifySettings.load, self.config)
        except NotifyNotConfigured as error:
            return await done("not_configured", detail=str(error))
        credentials, ha_problem = None, None
        if settings.services:
            try:
                credentials = await asyncio.to_thread(resolve_ha_credentials, self.config)
            except ConnectionUnavailable as error:
                ha_problem = f"ha_error:{error.code}"
            else:
                if credentials is None:
                    ha_problem = "not_connected"
        now = self.now()
        if urgency != "high" and settings.quiet_hours and settings.quiet_hours.active(now):
            return await done("suppressed:quiet_hours")
        limits = (RING_LIMITS if ring else
                  Limits(0, sys.maxsize, settings.limits.dedupe_window_seconds) if requested
                  else settings.limits)
        row, admitted = await asyncio.to_thread(self.store.admit, *audit, limits,
                                                now.timestamp())
        if admitted != "sending":
            return {"result": admitted, "id": row}
        sender = await asyncio.to_thread(sender_name, bot_id)
        icon = await asyncio.to_thread(sender_portrait, bot_id) if picture or ring else None
        payload = build_payload(message, title=title, urgency=urgency, bot_id=bot_id, url=url,
                                sender=sender, unrung=unrung)
        from llm_bawt.integrations.notify_web_push import web_push_body
        # Both channels go out together: a slow phone never delays Home Assistant.
        async def ha(service: str) -> str:
            return ha_problem or await send_to_service(self.http, credentials, service, payload)

        services = list(settings.services)
        outcomes = await asyncio.gather(
            self.web_push(web_push_body(payload, message=message, bot_id=bot_id, urgency=urgency,
                                        url=url, user_id=user_id, picture=picture, icon=icon,
                                        ring=ring and not unrung, tag=tag)),
            *(ha(service) for service in services))
        results = {"web_push": outcomes[0].result, **dict(zip(services, outcomes[1:]))}
        attempted = {k: v for k, v in results.items() if v not in ABSENT}
        if not attempted:
            # No enabled device and no connected HA: nothing went out, so the
            # reservation is released rather than counted.
            result = "not_configured"
            await asyncio.to_thread(self.store.finish, row, result)
            return {"result": result, "id": row, "services": results,
                    "detail": "no device has notifications enabled and Home Assistant "
                              "is not set up"}
        result = combine(attempted)
        await asyncio.to_thread(self.store.finish, row, result)
        return {"result": result, "id": row, "services": results,
                **({"rang": outcomes[0].rang > 0} if ring else {})}
