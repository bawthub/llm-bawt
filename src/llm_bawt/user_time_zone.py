"""Each user's own time zone: the one place it is stored and read.

The browser names its IANA zone with every chat send, so the stored value
follows the user when they travel. Until a user has sent one, the
installation's configured ``TZ`` stands in. Plain UTC, from a browser or from
``TZ``, is how an unconfigured machine looks and says nothing about where the
user is, so it counts as unknown: ``user_time_zone`` answers None and callers
say so instead of assuming UTC.
"""
from __future__ import annotations

import logging
import os
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

logger = logging.getLogger(__name__)

_SCOPE = "user"
_KEY = "time_zone"
_UTC_NAMES = frozenset({"UTC", "ETC/UTC"})


def known_zone(name: Any) -> str | None:
    """``name`` when it is a time zone this server knows, else None."""
    if not isinstance(name, str) or not 0 < len(name.strip()) <= 64:
        return None
    try:
        ZoneInfo(name.strip())
    except (OSError, ValueError, LookupError):
        return None
    return name.strip()


def _place(name: Any) -> str | None:
    """A known zone that says where someone is; None for plain UTC."""
    zone = known_zone(name)
    return None if zone is None or zone.upper() in _UTC_NAMES else zone


def installation_time_zone() -> str | None:
    """The configured ``TZ``, or None when it is unset, unknown or plain UTC."""
    return _place(os.environ.get("TZ", "").strip().lstrip(":"))


def save_user_time_zone(config: Any, user_id: str | None, name: Any) -> None:
    """Keep the zone the user's browser sent. Never raises: the chat send goes on without it."""
    from .runtime_settings import RuntimeSettingsStore

    zone, user = _place(name), (user_id or "").strip().lower()
    if not zone or not user:
        return
    try:
        store = RuntimeSettingsStore(config)
        if store.engine is not None and store.get_value(_SCOPE, user, _KEY) != zone:
            store.set_value(_SCOPE, user, _KEY, zone)
    except Exception:
        logger.warning("Could not save the time zone of user %s", user, exc_info=True)


def user_time_zone(config: Any, user_id: str | None, *, connection: Any = None) -> str | None:
    """The user's IANA zone, else the installation's, else None (unknown). Never raises.

    A caller that already holds a database ``connection`` passes it to read there."""
    from .runtime_settings import RuntimeSettingsStore

    user = (user_id or "").strip().lower()
    if user:
        try:
            if zone := known_zone(RuntimeSettingsStore(config).get_value(
                    _SCOPE, user, _KEY, connection=connection)):
                return zone
        except Exception:
            logger.warning("Could not read the time zone of user %s", user, exc_info=True)
    return installation_time_zone()


def spoken_time(when: datetime, zone: str) -> str:
    """``Thursday, December 24, 2026 at 5:30 PM EST``: ``when`` as a person in ``zone`` says it."""
    local = when.astimezone(ZoneInfo(zone))
    return (f"{local.strftime('%A, %B')} {local.day}, {local.year} at "
            f"{local.hour % 12 or 12}:{local.strftime('%M %p %Z')}")
