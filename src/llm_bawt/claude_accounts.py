"""Claude subscription accounts (TASK-3033).

A deployment can connect more than one Claude subscription. Each account is
its own catalog access path, its own provider connection and its own refresh
chain, so bots split across accounts by pinning endpoints (DB config only).

* The first account keeps its historical names: provider ``claude`` on access
  path ``anthropic-oauth``.
* Account ``N`` (N >= 2) is provider ``claude-N`` on access path
  ``anthropic-oauth-N``.

An account exists when its access path row exists in the catalog. This module
is pure naming; it never touches the DB.
"""

from __future__ import annotations

from .providers.account_numbers import numbered, split

DEFAULT_PROVIDER_ID = "claude"
DEFAULT_ACCESS_PATH = "anthropic-oauth"


def account_number_for_access_path(key: str | None) -> int | None:
    """1 for ``anthropic-oauth``, N for ``anthropic-oauth-N``, else None."""
    found = split(key, (DEFAULT_ACCESS_PATH,))
    return found[1] if found else None


def account_number_for_provider(provider_id: str | None) -> int | None:
    """1 for ``claude``, N for ``claude-N``, else None."""
    found = split(provider_id, (DEFAULT_PROVIDER_ID,))
    return found[1] if found else None


def is_claude_account_path(key: str | None) -> bool:
    return account_number_for_access_path(key) is not None


def is_extra_account_path(key: str | None) -> bool:
    """An access path for a second or later Claude account."""
    number = account_number_for_access_path(key)
    return number is not None and number > 1


def provider_id(number: int) -> str:
    return numbered(DEFAULT_PROVIDER_ID, number)


def access_path(number: int) -> str:
    return numbered(DEFAULT_ACCESS_PATH, number)


def label(number: int) -> str:
    return "Claude" if number == 1 else f"Claude account {number}"


def provider_for_access_path(key: str | None) -> str | None:
    number = account_number_for_access_path(key)
    return provider_id(number) if number is not None else None


def access_path_for_provider(provider: str | None) -> str | None:
    number = account_number_for_provider(provider)
    return access_path(number) if number is not None else None

