"""Fill an unset ``maintenance_model`` from a bot's background-capable model (TASK-3161).

First-run setup creates a bot but never picks a background job model, so a
fresh install ran with summaries, titles and recall off. When the global
``maintenance_model`` is empty, the first bot whose model resolves to an
API-key (with a connected key) or no-auth endpoint becomes the default and is
written to the global setting. Subscription (OAuth) endpoints never qualify:
background jobs do not run on subscription logins.

The lookup runs lazily from :func:`runtime_settings.resolve_job_model`, so it
covers a fresh setup and an existing install after an update with no extra
step. A miss is cached briefly so an install with nothing usable doesn't walk
the bot list on every job call.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

log = logging.getLogger(__name__)

SETTING_KEY = "maintenance_model"
_MISS_TTL_SECONDS = 60.0

_lock = threading.Lock()
_last_miss_at: float | None = None


def reset_cache() -> None:
    global _last_miss_at
    with _lock:
        _last_miss_at = None


def _candidate_bots(config: Any) -> list[Any]:
    """Bots in preference order: the configured default bot first, then by slug."""
    from ..bots import BotManager

    manager = BotManager(config)
    bots = list(manager.list_bots())
    try:
        default = manager.get_default_bot()
    except Exception:
        default = None
    if default is not None:
        bots = [default] + [b for b in bots if b.slug != default.slug]
    return bots


def background_ref_for_bot(config: Any, bot: Any) -> str | None:
    """The bot's model ref if background jobs can actually serve it, else None."""
    from ..model_catalog import bot_model_ref
    from .background_clients import endpoint_api_key, factory_for, resolve_background_model

    try:
        ref = bot_model_ref(config, bot)
    except Exception:
        ref = getattr(bot, "default_model", None)
    if not ref:
        return None
    try:
        model_def = resolve_background_model(config, ref)
        if not model_def or factory_for(model_def) is None:
            return None
        endpoint_api_key(config, model_def)  # raises when an api-key path has no key
    except Exception as error:
        log.debug("maintenance default: %s (%s) not usable: %s", getattr(bot, "slug", "?"), ref, error)
        return None
    return ref


def find_background_model(config: Any) -> str | None:
    for bot in _candidate_bots(config):
        ref = background_ref_for_bot(config, bot)
        if ref:
            return ref
    return None


def ensure_default_maintenance_model(config: Any) -> str | None:
    """Return a usable model ref after storing it globally, or None when none exists."""
    global _last_miss_at
    with _lock:
        if _last_miss_at is not None and time.monotonic() - _last_miss_at < _MISS_TTL_SECONDS:
            return None
        try:
            ref = find_background_model(config)
        except Exception as error:
            log.warning("maintenance default lookup failed: %s", error)
            ref = None
        if not ref:
            _last_miss_at = time.monotonic()
            return None
        _last_miss_at = None
    try:
        from ..runtime_settings import RuntimeSettingsStore

        RuntimeSettingsStore(config).set_value("global", "*", SETTING_KEY, ref)
        log.info("maintenance_model was unset; defaulted to %s", ref)
    except Exception as error:
        # Still serve this call; the next resolve retries the write.
        log.warning("could not store default maintenance_model %s: %s", ref, error)
    return ref
