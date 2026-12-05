"""Executor for the path C quota-fallback follow-up (TASK-2836).

A delivery carrying ``quota_fallback_of`` runs once on the bot's Claude SDK
secondary endpoint, in a request-local instance with an isolated bridge
session. The bot's primary (Codex) instance, its cached client and its
thread binding are never touched.
"""
from __future__ import annotations

import dataclasses

from ..bot_identities import SYSTEM_BOT_ID
from ..bots import BotManager
from .quota_fallback import METADATA_KEY
from .request_model_execution import BoundAgentLLMBawt, build_bound_instance

HARNESS = "claude-code"
SESSION_SCOPE = "quota-fallback"


class QuotaFallbackLLMBawt(BoundAgentLLMBawt):
    """The bot, run as a Claude SDK agent on its secondary endpoint."""

    def _resolution_harness(self, bot):
        return HARNESS

    def _adapt_bot(self, bot):
        return dataclasses.replace(
            bot, harness=HARNESS, agent_backend=HARNESS, bot_type="agent",
            endpoint_id=bot.secondary_endpoint_id, secondary_endpoint_id=None,
            # Codex settings and thread ids never reach the Claude bridge.
            agent_backend_config={"session_scope": SESSION_SCOPE},
        )


def quota_fallback_record(service, request):
    """The claimed system fallback delivery behind this request, if any."""
    delivery_id = getattr(request, "inter_bot_delivery_id", None)
    dispatcher = getattr(service, "_inter_bot_dispatcher", None)
    if not delivery_id or dispatcher is None:
        return None
    record = dispatcher.store.get(delivery_id)
    if record is None or not (record.metadata or {}).get(METADATA_KEY):
        return None
    if record.sender_bot_id != SYSTEM_BOT_ID or record.target_bot_id != request.bot_id:
        raise ValueError("Quota fallback delivery does not match its request")
    return record


def secondary_endpoint_ref(service, bot_id: str) -> str:
    bot = BotManager(service.config).get_bot(bot_id)
    secondary = getattr(bot, "secondary_endpoint_id", None) if bot else None
    if secondary is None:
        raise ValueError("Quota fallback bot no longer has a secondary endpoint")
    catalog = service.config.ensure_model_catalog()
    if catalog is None:
        raise ValueError("Quota fallback model catalog unavailable")
    return catalog.resolve_endpoint(secondary, harness=HARNESS).ref


def create_quota_fallback_instance(service, request):
    model = secondary_endpoint_ref(service, request.bot_id)
    return build_bound_instance(service, request, model, instance_type=QuotaFallbackLLMBawt)
