"""The text of a registry prompt: the saved edit, or the shipped default.

:func:`prompt_text` is the one way runtime code falls back from an edited prompt
to its shipped text (TASK-3975). It resolves the bot's override, then the global
row, then the shipped default. An edit that is blank or lacks a slot the prompt's
definition requires, or a registry that can't be read, yields the shipped
default, so a bad save or a database hiccup never drops an instruction.
"""
from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

from .definitions import DEFAULT_PROMPT_DEFINITIONS
from .template_text import extract_placeholders, render_template

logger = logging.getLogger(__name__)


def prompt_text(
    key: str, bot_id: str | None = None, variables: Mapping[str, Any] | None = None,
    *, config: Any = None, connection: Any = None,
) -> str:
    """The text of ``key`` for ``bot_id`` with ``variables`` filled in.

    Filling is one pass: values are never re-scanned, and a ``{name}`` that is
    not a variable stays as written. Without ``variables`` the body is returned
    exactly as saved. A caller inside a transaction passes its ``connection``.

    Raises ``LookupError`` for a key the code doesn't register, even when an old
    row for it exists, and when the shipped text itself lacks a required slot.
    """
    from . import registry as prompt_registry

    body = None
    if key in DEFAULT_PROMPT_DEFINITIONS:
        try:
            resolver = (prompt_registry.get_prompt_resolver(config) if config is not None
                        else prompt_registry.get_prompt_resolver())
            resolved = resolver.resolve(
                key, scope_type="bot" if bot_id else "global", scope_id=bot_id,
                **({} if connection is None else {"connection": connection}),
            )
            body = resolved.body if resolved else None
        except Exception as error:
            logger.warning("prompt %s could not be read; using the shipped default: %s", key, error)
    return usable_text(key, body, variables)


def system_message(config: Any) -> str:
    """``config.SYSTEM_MESSAGE``, or the registry default when no bot set one."""
    if config.SYSTEM_MESSAGE is None:
        return prompt_text("jobs.default_system")
    return config.SYSTEM_MESSAGE


def usable_text(key: str, saved: str | None, variables: Mapping[str, Any] | None = None) -> str:
    """``saved`` filled in, or the shipped text when ``saved`` can't be used."""
    definition = DEFAULT_PROMPT_DEFINITIONS.get(key)
    if definition is None:
        raise LookupError(f"prompt {key!r} is not registered")
    required = set(definition.required_vars)
    if (saved or "").strip():
        missing = required - set(extract_placeholders(saved))
        if not missing:
            return _fill(saved, variables)
        logger.warning("prompt %s lacks %s; using the shipped default", key, sorted(missing))
    default = definition.default_body()
    if missing := required - set(extract_placeholders(default)):
        raise LookupError(f"the shipped text of {key!r} lacks {sorted(missing)}")
    return _fill(default, variables)


def _fill(body: str, variables: Mapping[str, Any] | None) -> str:
    if variables is None:
        return body
    unknown = {name: f"{{{name}}}" for name in extract_placeholders(body)}
    return render_template(body, {**unknown, **variables})


__all__ = ["prompt_text", "system_message", "usable_text"]
