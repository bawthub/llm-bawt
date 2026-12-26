"""Push an access path's usage report to every UI window (TASK-3179).

BawtHub is streaming-first: after page load a window reads usage only on
resync or an explicit refresh. A finished turn, a background call charged to a
balance, and a manual balance save or clear all move what the usage chip
shows, so each asks for a push here. After a short per-provider debounce the
app reads the report once on the server and publishes ``provider_usage`` on
the global config stream.

The read follows the server's own rules: subscription windows come from the
shared report cache (the provider's rate limit is respected exactly as before),
a provider-reported credit is fetched fresh (only the provider knows what is
left), and an anchored balance is read from its counter row.

Never raises into the caller. A failed read publishes nothing: windows keep
the last report until a page load, resync or manual refresh.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

logger = logging.getLogger(__name__)

EVENT_TYPE = "provider_usage"
#: Coalesces a burst (several bots finishing, a repeated terminal publish) into
#: one read, and lets the turn's own ``turn_complete`` go out first.
DEBOUNCE_SECONDS = 1.0

_loop: asyncio.AbstractEventLoop | None = None
_timers: dict[str, asyncio.TimerHandle] = {}
_tasks: set[asyncio.Task] = set()
#: provider -> the last published report, so an unchanged cached report is not
#: re-sent to every window after every turn.
_published: dict[str, str] = {}


def bind_loop(loop: asyncio.AbstractEventLoop | None) -> None:
    """The app's serving loop; pushes requested from any thread run on it."""
    global _loop
    _loop = loop


def request_usage_push(access_path_key: Any) -> None:
    """Debounced push of the report that owns ``access_path_key``. Safe from any
    thread; a no-op for a path with no usage report or in a process with no
    bound loop (the app process is the only publisher)."""
    loop = _loop
    if loop is None or loop.is_closed() or not isinstance(access_path_key, str) or not access_path_key:
        return
    try:
        from . import usage_adapter_for_access_path

        adapter = usage_adapter_for_access_path(access_path_key)
        if adapter is None:
            return
        loop.call_soon_threadsafe(_arm, loop, adapter.provider, access_path_key)
    except Exception:  # noqa: BLE001 - a missed push is recovered on resync or refresh
        logger.debug("provider_usage push request dropped for %s", access_path_key, exc_info=True)


def _arm(loop: asyncio.AbstractEventLoop, provider: str, access_path_key: str) -> None:
    old = _timers.pop(provider, None)
    if old is not None:
        old.cancel()
    _timers[provider] = loop.call_later(DEBOUNCE_SECONDS, _start, provider, access_path_key)


def _start(provider: str, access_path_key: str) -> None:
    _timers.pop(provider, None)
    task = asyncio.ensure_future(push_usage(access_path_key))
    _tasks.add(task)
    task.add_done_callback(_tasks.discard)


def usage_event(report: Any, access_path_key: str, adapter: Any) -> dict | None:
    """The ``provider_usage`` frame, or None when the report must not replace
    what windows show (a failed read, or a provider credit that is not fresh)."""
    from .balance import BALANCE_PROVIDER

    if report is None or adapter is None or report.provider != adapter.provider:
        return None
    if report.status == "error" or not report.available and not report.limits and report.balance is None:
        return None
    if adapter.balance_mode == BALANCE_PROVIDER and (report.status != "ok" or report.cached):
        return None  # no fabricated or stale credit; windows keep what they have
    return {
        "_type": EVENT_TYPE, "access_path_key": access_path_key,
        "report": report.model_dump(mode="json", exclude={"raw"}),
    }


def _fingerprint(event: dict) -> str:
    # A provider with no balance gets a new balance_updated_at on every read.
    report = {key: value for key, value in event["report"].items() if key not in ("cached", "balance_updated_at")}
    return json.dumps(report, sort_keys=True, default=str)


async def _publish(event: dict | None, provider: str) -> bool:
    from ..dependencies import get_service

    if event is None:
        return False
    fingerprint = _fingerprint(event)
    if _published.get(provider) == fingerprint:
        return False
    subscriber = getattr(get_service(), "_redis_subscriber", None)
    if subscriber is None or await subscriber.publish_global_config_event(event) is None:
        return False
    _published[provider] = fingerprint
    return True


async def push_usage(access_path_key: str) -> bool:
    """Read the path's report once and publish it when it changed."""
    try:
        from . import get_usage, usage_adapter_for_access_path
        from .balance import BALANCE_PROVIDER

        adapter = usage_adapter_for_access_path(access_path_key)
        if adapter is None:
            return False
        # Some adapters read their mode from the database: keep it off the loop.
        mode = await asyncio.to_thread(getattr, adapter, "balance_mode")
        report = await get_usage(adapter.provider, force=mode == BALANCE_PROVIDER)
        event = await asyncio.to_thread(usage_event, report, access_path_key, adapter)
        return await _publish(event, adapter.provider)
    except Exception:  # noqa: BLE001 - a missed push is recovered on resync or refresh
        logger.warning("provider_usage push failed for %s", access_path_key, exc_info=True)
        return False


async def publish_report(report: Any) -> bool:
    """Publish a report the caller just read (a manual balance save or clear)."""
    try:
        from . import _ACCESS_PATH_ADAPTERS

        if report is None:
            return False
        paths = sorted(key for key, adapter in _ACCESS_PATH_ADAPTERS.items() if adapter.provider == report.provider)
        if not paths:
            return False
        adapter = _ACCESS_PATH_ADAPTERS[paths[0]]
        event = await asyncio.to_thread(usage_event, report, paths[0], adapter)
        return await _publish(event, adapter.provider)
    except Exception:  # noqa: BLE001 - the write itself succeeded; other windows resync
        logger.warning("provider_usage publish failed", exc_info=True)
        return False
