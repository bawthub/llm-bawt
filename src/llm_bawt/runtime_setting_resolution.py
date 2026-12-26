"""Resolve one database-backed setting outside a turn's resolver.

Nothing is cached: reads see the latest row, including ones written directly
in this process.
"""

from __future__ import annotations

from typing import Any


def resolve_global_runtime_setting(config: Any, key: str) -> Any:
    """Resolve a system-wide setting while deliberately ignoring bot rows."""
    from .runtime_settings import RuntimeSettingsStore, configured_default, usable_value

    value = usable_value(key, RuntimeSettingsStore(config).get_value("global", "*", key))
    return value if value is not None else configured_default(config, key)[0]


def resolve_compact_threshold(
    config: Any, bot_id: str | None, *, model_threshold: Any, context_window: Any,
) -> int:
    """How many tokens a bot's agent session may reach before it is compacted; 0 = no limit.

    The bot's own size, else its model's, else the global one. The bot's own size
    stops at the model's window, so it still works after a move to a smaller model.
    """
    from .runtime_settings import RuntimeSettingsStore, usable_value
    from .setting_definitions import AGENT_COMPACT_SIZE

    own = bot_id and usable_value(
        AGENT_COMPACT_SIZE, RuntimeSettingsStore(config).get_value("bot", bot_id, AGENT_COMPACT_SIZE))
    if own is not None and own >= 0:
        window = int(context_window or 0)
        return min(own, window) if window > 0 else own  # 0 stays "no limit"
    if model_threshold is None:
        model_threshold = resolve_global_runtime_setting(config, "agent_compact_threshold")
    return max(0, int(model_threshold or 0))


def resolve_bot_runtime_setting(config: Any, bot_id: str | None, key: str) -> Any:
    """Resolve a setting as the bot's own turns do."""
    from .runtime_settings import RuntimeSettingsResolver

    return RuntimeSettingsResolver(config=config, bot_id=bot_id).resolve(key)
