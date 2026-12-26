"""Tell the user a house was down and new work ran in the mansion (TASK-2077).

Called by :func:`agent_bridge.houses.route_new_command` at most once per
house/backend outage (Redis ``SET NX`` dedupe there). Best-effort: a failed
notice never blocks the send, which has already been routed to the mansion.
"""
from __future__ import annotations

import asyncio
import logging

logger = logging.getLogger(__name__)


async def push_system_notice(*, bot_id: str, user_id: str | None, title: str, message: str,
                             dedupe_key: str, urgency: str = "high",
                             link: str | None = None, bell_first: bool = False) -> dict:
    """Push through the user's notification settings and, once delivered,
    record it in their bell. Returns the push receipt.

    ``bell_first`` records the entry before pushing, for a notice they must
    find even with no phone set up; it raises when that can't be done."""
    import httpx
    from agent_bridge.shared_tls import shared_tls

    from ..integrations import notify as notify_module
    from ..integrations import notify_bell
    from ..integrations.notify import Notifier
    from ..integrations.notify_store import NotifyStore
    from ..utils.config import Config
    from ..utils.db import get_shared_engine

    config = Config()
    store = await asyncio.to_thread(lambda: NotifyStore(get_shared_engine(config)))
    if bell_first:
        shown_title, shown_message = notify_module.push_text(bot_id, title, message, None)
        async with notify_bell.bell_http() as http:
            if not user_id or not await notify_bell.record_push_bell(
                    http, push_id=dedupe_key, bot_id=bot_id, user_id=user_id, title=shown_title,
                    message=shown_message, urgency=urgency, link=link, result="notice"):
                raise RuntimeError("the notice couldn't be recorded")
    async with httpx.AsyncClient(verify=shared_tls()) as http:
        receipt = await Notifier(config, store, http).notify(
            bot_id, message, title=title, urgency=urgency, link=link, dedupe_key=dedupe_key,
            user_id=user_id)
    if bell_first or not user_id or not notify_bell.delivered(str(receipt.get("result", ""))) \
            or not receipt.get("id"):
        return receipt
    shown_title, shown_message = notify_module.push_text(bot_id, title, message, None)
    async with notify_bell.bell_http() as http:
        await notify_bell.record_push_bell(
            http, push_id=receipt["id"], bot_id=bot_id, user_id=user_id,
            title=shown_title, message=shown_message,
            urgency=urgency, link=link, result=receipt["result"])
    return receipt


def fallback_notifier(user_id: str | None):
    """A ``FallbackNotifier`` that pushes to the user and records a bell entry."""

    async def notify(house: str, backend: str, bot_id: str) -> None:
        await push_system_notice(
            bot_id=bot_id or "system", user_id=user_id, title=f"House {house} is down",
            message=(f"{bot_id or 'A bot'}'s new work is running in the mansion because house "
                     f"{house} ({backend}) stopped checking in. Turns already running there "
                     "were not moved."),
            dedupe_key=f"house-fallback:{house}:{backend}")

    return notify


def house_fallback_for(config: dict):
    """The fallback notice for a housed bot's config; None for the mansion."""
    if not config.get("house"):
        return None
    return fallback_notifier(str(config.get("user_id") or "") or None)
