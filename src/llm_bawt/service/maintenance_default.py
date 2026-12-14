"""Fill an unset ``maintenance_model`` from a bot's background-capable model (TASK-3161).

First-run setup creates a bot but never picks a background job model, so a
fresh install ran with summaries, titles and recall off. When the global
``maintenance_model`` is empty, the first bot whose model resolves to an
API-key (with a connected key) or no-auth endpoint picks the default: that
connection's small model (Haiku, a "mini", Flash...) when it lists one, else
the bot's own model. When no bot qualifies, a usable small model on any other
connection (e.g. an API key added during setup) is used. It is written to the global setting. Subscription (OAuth) endpoints never qualify:
background jobs do not run on subscription logins.

The lookup runs lazily from :func:`runtime_settings.resolve_job_model`, so it
covers a fresh setup and an existing install after an update with no extra
step. A miss is cached briefly so an install with nothing usable doesn't walk
the bot list on every job call.
"""

from __future__ import annotations

import logging
import re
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


def _usable(config: Any, ref: str, label: str) -> bool:
    """True when background jobs can actually serve ``ref``."""
    from .background_clients import endpoint_api_key, factory_for, resolve_background_model

    try:
        model_def = resolve_background_model(config, ref)
        if not model_def or factory_for(model_def) is None:
            return False
        endpoint_api_key(config, model_def)  # raises when an api-key path has no key
    except Exception as error:
        log.debug("maintenance default: %s (%s) not usable: %s", label, ref, error)
        return False
    return True


def background_ref_for_bot(config: Any, bot: Any) -> str | None:
    """The bot's model ref if background jobs can actually serve it, else None."""
    from ..model_catalog import bot_model_ref

    try:
        ref = bot_model_ref(config, bot)
    except Exception:
        ref = getattr(bot, "default_model", None)
    if not ref or not _usable(config, ref, getattr(bot, "slug", "?")):
        return None
    return ref


# Name markers of a provider's small, cheap tier, best first. Matched against
# the models the connection actually lists, so no model IDs are hardcoded.
_SMALL_MARKERS = ("haiku", "mini", "flash-lite", "flash", "nano", "small", "lite")
_NOT_SMALL = re.compile(r"(realtime|audio|transcribe|tts|image|search|embed|vision)")


def _version_key(key: str) -> tuple[int, ...]:
    return tuple(int(n) for n in re.findall(r"\d+", key) if len(n) < 8)  # skip date stamps


def _catalog(config: Any) -> Any:
    ensure_catalog = getattr(config, "ensure_model_catalog", None)
    return ensure_catalog() if callable(ensure_catalog) else None


def _rank_small(endpoints: Any) -> list[str]:
    """Small-tier refs among ``endpoints``: best marker first, newest version first within a marker."""
    ranked = []
    for other in endpoints:
        name = other.model.key.lower()
        if _NOT_SMALL.search(name):
            continue
        tokens = re.split(r"[^a-z0-9]+", name)
        joined = "-".join(tokens)
        for rank, marker in enumerate(_SMALL_MARKERS):
            if marker in tokens or f"-{marker}-" in f"-{joined}-":
                ranked.append((rank, _version_key(name), other.ref))
                break
    # Newest first: (5, 4) beats (5,); negating then ascending would put (5,) first.
    ranked.sort(key=lambda r: r[1], reverse=True)
    ranked.sort(key=lambda r: r[0])  # stable: marker rank wins, version order kept within it
    return [r for *_x, r in ranked]


def small_siblings(config: Any, ref: str) -> list[str]:
    """Small-tier models on the same connection as ``ref``, best (newest) first."""
    catalog = _catalog(config)
    if catalog is None:
        return []
    try:
        endpoint = catalog.resolve_endpoint(ref, harness="background")
    except Exception:
        return []
    path_key = endpoint.access_path.key
    return _rank_small(e for e in catalog.endpoints() if e.access_path.key == path_key)


def small_models_anywhere(config: Any) -> list[str]:
    """Small-tier models on any connection, best first (for when no bot's connection can serve jobs)."""
    catalog = _catalog(config)
    if catalog is None:
        return []
    try:
        return _rank_small(catalog.endpoints())
    except Exception:
        return []


def find_background_model(config: Any) -> str | None:
    """Prefer the small model on the first usable bot's connection, else that bot's model.

    When no bot's connection can serve background jobs (every bot is on a
    subscription login, say, and an API key was added separately), fall back to
    a usable small model on any other connection.
    """
    for bot in _candidate_bots(config):
        ref = background_ref_for_bot(config, bot)
        if ref:
            for small in small_siblings(config, ref):
                if small == ref or _usable(config, small, "small sibling"):
                    return small
            return ref
    for small in small_models_anywhere(config):
        if _usable(config, small, "other connection"):
            return small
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
