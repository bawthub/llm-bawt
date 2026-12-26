"""The person a request belongs to when it doesn't say, instead of a hard-coded name.

``DEFAULT_USER`` (env ``LLM_BAWT_DEFAULT_USER``) wins when an operator set one.
Otherwise it is the install's owner: the account created at first-run setup,
which BawtHub records in the ``install_owner_user_id`` runtime setting when the
owner is created and again on every boot (TASK-3812). Before setup the result
is empty and callers that need a user reject the request.
"""
from __future__ import annotations

import asyncio
import logging
import time
from functools import lru_cache
from typing import Any

logger = logging.getLogger(__name__)

INSTALL_OWNER_SETTING = "install_owner_user_id"
_KNOWN_TTL_S = 60.0
_UNKNOWN_TTL_S = 5.0
_owner: tuple[str, float] = ("", 0.0)  # (owner, monotonic expiry)


@lru_cache(maxsize=1)
def _process_config() -> Any:
    from llm_bawt.utils.config import Config

    return Config()


def _read_owner(connection: Any = None) -> str:
    from llm_bawt.runtime_settings import RuntimeSettingsStore

    value = RuntimeSettingsStore(_process_config()).get_value(
        "global", "*", INSTALL_OWNER_SETTING, connection=connection)
    return value.strip() if isinstance(value, str) else ""


def install_owner_id(connection: Any = None) -> str:
    """The owner account's user id, or ``""`` before setup. Briefly cached.

    A caller that already holds a database ``connection`` passes it to read there.
    """
    global _owner
    owner, expires = _owner
    now = time.monotonic()
    if now < expires:
        return owner
    try:
        owner = _read_owner(connection)
    except Exception:  # noqa: BLE001 - keep the last known owner through a database blip
        logger.warning("could not read the install owner", exc_info=True)
    _owner = (owner, now + (_KNOWN_TTL_S if owner else _UNKNOWN_TTL_S))
    return owner


def default_user_id(config: Any = None) -> str:
    """The configured default user, else the install's owner, else ``""``."""
    configured = getattr(config if config is not None else _process_config(), "DEFAULT_USER", None)
    if isinstance(configured, str) and configured.strip():
        return configured.strip()
    return install_owner_id()


async def request_user_id(config: Any, *named: str | None) -> str:
    """The first user a request names, else :func:`default_user_id`, off the event loop."""
    for user in named:
        if user:
            return user
    return await asyncio.to_thread(default_user_id, config)
