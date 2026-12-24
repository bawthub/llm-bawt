"""Which new turns use the terminal protocol: all of them, unless switched off."""
from __future__ import annotations

import asyncio

from ..runtime_setting_resolution import resolve_bot_runtime_setting, resolve_global_runtime_setting
from ..utils.config import has_database_credentials


def protocol_admission_enabled(config, bot_id: str) -> bool:
    """Run off-loop with admission work. This never upgrades an existing row.

    Requiring the recovery writer prevents enabling admissions into a report-
    only pump. Turning admission off never disables already-marked recovery.
    An install without a database keeps no turn rows, so it has nothing to mark.
    """
    if (not bot_id or not getattr(config, "REDIS_URL", None)
            or not has_database_credentials(config)):
        return False
    if resolve_bot_runtime_setting(config, bot_id, "turn_terminal_protocol_enabled") is not True:
        return False
    return resolve_global_runtime_setting(config, "terminal_recovery_mode") == "recover"


async def direct_protocol_options(config, bot_id, request, admission_claim) -> dict:
    """Reserved/supplied IDs use their initial marker, never current settings."""
    if admission_claim is not None or getattr(request, "inter_bot_turn_id", None):
        return {}
    enabled = await asyncio.to_thread(protocol_admission_enabled, config, bot_id)
    return {"terminal_protocol": True} if enabled else {}
