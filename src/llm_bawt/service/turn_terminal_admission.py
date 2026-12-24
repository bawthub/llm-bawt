"""Which new turns use the terminal protocol: all but private ones, unless switched off."""
from __future__ import annotations

import asyncio

from ..runtime_setting_resolution import resolve_bot_runtime_setting, resolve_global_runtime_setting
from ..sessions.persistence import is_private_session
from ..utils.config import has_database_credentials


def protocol_admission_enabled(config, bot_id: str, *, session_id: str | None) -> bool:
    """Run off-loop with admission work. This never upgrades an existing row.

    Requiring the recovery writer prevents enabling admissions into a report-
    only pump. Turning admission off never disables already-marked recovery.
    An install without a database keeps no turn rows, so it has nothing to mark.
    A private session never uses it: the protocol's whole job is saving the
    reply so it can be recovered (TASK-3968).
    """
    if (not bot_id or not getattr(config, "REDIS_URL", None)
            or not has_database_credentials(config)):
        return False
    if is_private_session(session_id):
        return False
    if resolve_bot_runtime_setting(config, bot_id, "turn_terminal_protocol_enabled") is not True:
        return False
    return resolve_global_runtime_setting(config, "terminal_recovery_mode") == "recover"


async def direct_protocol_options(config, bot_id, request, admission_claim) -> dict:
    """Reserved/supplied IDs use their initial marker, never current settings."""
    if admission_claim is not None or getattr(request, "inter_bot_turn_id", None):
        return {}
    enabled = await asyncio.to_thread(
        protocol_admission_enabled, config, bot_id,
        session_id=getattr(request, "session_id", None),
    )
    return {"terminal_protocol": True} if enabled else {}
