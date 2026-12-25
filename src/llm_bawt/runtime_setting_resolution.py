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


def resolve_bot_runtime_setting(config: Any, bot_id: str | None, key: str) -> Any:
    """Resolve a setting as the bot's own turns do."""
    from .runtime_settings import RuntimeSettingsResolver

    return RuntimeSettingsResolver(config=config, bot_id=bot_id).resolve(key)
