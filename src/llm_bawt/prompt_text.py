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

from .prompt_template_text import extract_placeholders, render_template

logger = logging.getLogger(__name__)


def prompt_text(
    key: str, bot_id: str | None = None, variables: Mapping[str, Any] | None = None,
    *, config: Any = None,
) -> str:
    """The text of ``key`` for ``bot_id`` with ``variables`` filled in.

    Filling is one pass: values are never re-scanned, and a ``{name}`` that is
    not a variable stays as written. Without ``variables`` the body is returned
    exactly as saved.

    Raises ``LookupError`` for a key the code doesn't register, even when an old
    row for it exists, and when the shipped text itself lacks a required slot.
    """
    from . import prompt_registry

    definition = prompt_registry.PromptResolver.definition_for(key)
    if definition is None:
        raise LookupError(f"prompt {key!r} is not registered")
    try:
        resolver = (prompt_registry.get_prompt_resolver(config) if config is not None
                    else prompt_registry.get_prompt_resolver())
        resolved = resolver.resolve(
            key, scope_type="bot" if bot_id else "global", scope_id=bot_id,
        )
        body = (resolved.body if resolved else "") or ""
        if body.strip():
            missing = set(definition.required_vars) - set(extract_placeholders(body))
            if not missing:
                return _fill(body, variables)
            logger.warning("prompt %s lacks %s; using the shipped default", key, sorted(missing))
    except Exception as error:
        logger.warning("prompt %s could not be read; using the shipped default: %s", key, error)
    default = definition.default_body()
    if missing := set(definition.required_vars) - set(extract_placeholders(default)):
        raise LookupError(f"the shipped text of {key!r} lacks {sorted(missing)}")
    return _fill(default, variables)


def _fill(body: str, variables: Mapping[str, Any] | None) -> str:
    if variables is None:
        return body
    unknown = {name: f"{{{name}}}" for name in extract_placeholders(body)}
    return render_template(body, {**unknown, **variables})


__all__ = ["prompt_text"]
