"""The installation's one web search setting, and how each provider last did (TASK-4679).

Read on every search, so a change on the settings page applies at once. The MCP
server and the app are separate processes, so the last outcomes are rows too.
"""
from __future__ import annotations

import logging
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

logger = logging.getLogger(__name__)

SETTING_KEY = "web_search"
#: Its own setting, so the model catalog refuses to delete the model it names.
MODEL_KEY = "web_search_model"
_STATUS_PREFIX = "web_search_status."
DEPTHS = ("deep", "quick")
#: X bills every search: never, when a question asks for it, or for news too.
X_MODES = ("off", "asked", "news")
#: An unchanged outcome is written again after this long, to keep its time current.
STATUS_KEEP_S = 600.0

_noted: dict[str, tuple[str | None, float]] = {}
_noted_lock = threading.Lock()


@dataclass(frozen=True)
class SearchSettings:
    default_depth: str = "deep"
    x_mode: str = "asked"
    #: Switched off by hand. A provider added later starts on.
    off: frozenset[str] = frozenset()

    def on(self, provider: str) -> bool:
        return self.x_mode != "off" if provider == "x" else provider not in self.off

    def stored(self) -> dict[str, Any]:
        return {"default_depth": self.default_depth, "x_mode": self.x_mode, "off": sorted(self.off)}


def _parsed(value: Any) -> SearchSettings:
    """A stored value, with the default for any part that isn't one of its choices."""
    if not isinstance(value, Mapping):
        return SearchSettings()
    base = SearchSettings()
    depth, x_mode, off = (value.get(name) for name in ("default_depth", "x_mode", "off"))
    return SearchSettings(
        default_depth=depth if depth in DEPTHS else base.default_depth,
        x_mode=x_mode if x_mode in X_MODES else base.x_mode,
        off=frozenset(name for name in off if isinstance(name, str)) if isinstance(off, list) else base.off,
    )


def _store(config: Any):
    from ..runtime_settings import RuntimeSettingsStore
    from ..utils.config import has_database_credentials

    if not getattr(config, "POSTGRES_PASSWORD", None) or not has_database_credentials(config):
        return None
    store = RuntimeSettingsStore(config)
    return store if store.engine is not None else None


def search_settings(config: Any) -> SearchSettings:
    """The saved choices, or the defaults when they can't be read: a search must still run."""
    try:
        store = _store(config)
        return _parsed(store.get_value("global", "*", SETTING_KEY)) if store else SearchSettings()
    except Exception as error:  # noqa: BLE001
        logger.warning("Search settings unavailable, using the defaults: %s", type(error).__name__)
        return SearchSettings()


def note_outcome(config: Any, provider: str, error: str | None, *, rejected: bool = False) -> None:
    """Remember whether a provider's last search worked, and if its key was refused. Never fails the search."""
    now = time.monotonic()
    with _noted_lock:
        before = _noted.get(provider)
        # A refused key is always written: the row may have been cleared for a new key that is refused too.
        if not rejected and before is not None and before[0] == error and now - before[1] < STATUS_KEEP_S:
            return
        _noted[provider] = (error, now)
    try:
        if store := _store(config):
            store.set_value("global", "*", f"{_STATUS_PREFIX}{provider}",
                            {"error": error, "at": datetime.now(UTC).isoformat(timespec="seconds"),
                             **({"rejected": True} if rejected else {})})
    except Exception as problem:  # noqa: BLE001
        logger.warning("Search provider status not saved: %s", type(problem).__name__)


def forget_outcome(provider: str) -> None:
    """Make the next search save its outcome and time even when nothing changed."""
    with _noted_lock:
        _noted.pop(provider, None)


def rejected(config: Any) -> frozenset[str]:
    """The providers whose key was refused last time, so they count as not connected."""
    try:
        return frozenset(name for name, last in outcomes(config).items() if last.get("rejected"))
    except Exception as error:  # noqa: BLE001 - then the search itself finds out
        logger.warning("Search provider status unavailable: %s", type(error).__name__)
        return frozenset()


def sources_changed(config: Any, provider: str | None = None) -> None:
    """A key or a search setting changed: bots list ``web_search`` again on their next turn.

    ``provider`` is the one whose key changed, so what happened with the old key no longer counts.
    """
    from ..integrations.bawthub_mcp.client import forget_catalogs

    if provider is not None:
        forget_outcome(provider)
        try:
            if (store := _store(config)) and outcomes(config).get(provider, {}).get("rejected"):
                store.set_value("global", "*", f"{_STATUS_PREFIX}{provider}", {})
        except Exception as problem:  # noqa: BLE001 - the next search corrects it
            logger.warning("Search provider status not cleared: %s", type(problem).__name__)
    forget_catalogs()


def outcomes(config: Any) -> dict[str, dict[str, Any]]:
    """``{provider: {"error", "at"}}`` for every provider that has been tried."""
    store = _store(config)
    rows = store.get_scope_settings("global", "*") if store else {}
    return {key.removeprefix(_STATUS_PREFIX): value for key, value in rows.items()
            if key.startswith(_STATUS_PREFIX) and isinstance(value, dict) and value}
