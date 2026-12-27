"""Numbered accounts: how a second or later login or key is named.

A provider's first account keeps its plain names (``claude`` on access path
``anthropic-oauth``, ``anthropic-api`` on ``anthropic-api``). Account N (N >= 2)
adds ``-N`` to its provider id and to every access path it pays for, so each
one is its own connection, its own endpoints and its own balance.

:data:`API_KEY_PATHS` lists the providers that take several API keys
(TASK-4548). The key adapters read their access paths from it. This module is
pure naming: the bridge imports it without a database.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

#: Provider id -> the access paths its API key pays for. Bots run on these keys.
API_KEY_PATHS: dict[str, tuple[str, ...]] = {
    "anthropic-api": ("anthropic-api",),
    "openai-api": ("openai-api", "openai-responses"),
    "openrouter": ("openrouter-anthropic", "openrouter-chat"),
    "xai": ("xai-chat", "xai-responses"),
    "zai": ("zai-anthropic",),
    "kimi-coding": ("kimi-coding-chat",),
    "moonshot": ("moonshot-anthropic",),
}
_PROVIDER_BY_PATH = {path: provider for provider, paths in API_KEY_PATHS.items() for path in paths}
_NUMBERED = re.compile(r"^(.+)-([2-9]|[1-9]\d+)$")


def numbered(base: str, number: int) -> str:
    """``base`` for the first account, ``base-N`` for account N."""
    return base if number == 1 else f"{base}-{number}"


def split(name: str | None, bases: Iterable[str]) -> tuple[str, int] | None:
    """(base, number) when ``name`` is one of ``bases`` or a numbered copy, else None."""
    value = str(name or "")
    if value in bases:
        return value, 1
    match = _NUMBERED.match(value)
    if match and match.group(1) in bases:
        return match.group(1), int(match.group(2))
    return None


def api_key_provider(provider_id: str | None) -> tuple[str, int] | None:
    """(first key's provider id, key number) for an API-key provider id."""
    return split(provider_id, API_KEY_PATHS)


def api_key_path(access_path: str | None) -> tuple[str, int] | None:
    """(first key's access path, key number) for a path an API key pays for."""
    return split(access_path, _PROVIDER_BY_PATH)


def provider_for_api_key_path(access_path: str | None) -> str | None:
    """The provider id whose key pays ``access_path``, else None."""
    found = api_key_path(access_path)
    return numbered(_PROVIDER_BY_PATH[found[0]], found[1]) if found else None


def access_paths(provider_id: str) -> tuple[str, ...]:
    """Every access path the key ``provider_id`` pays for."""
    found = api_key_provider(provider_id)
    if found is None:
        return ()
    base, number = found
    return tuple(numbered(path, number) for path in API_KEY_PATHS[base])


def account_number(provider_id: str) -> int:
    """Which of a provider's API keys ``provider_id`` is; 1 for anything else."""
    found = api_key_provider(provider_id)
    return found[1] if found else 1


def is_extra_key_path(access_path: str | None) -> bool:
    """An access path paid by a second or later API key."""
    found = api_key_path(access_path)
    return found is not None and found[1] > 1
