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

import re

DEFAULT_PROVIDER_ID = "claude"
DEFAULT_ACCESS_PATH = "anthropic-oauth"

_PATH_RE = re.compile(r"^anthropic-oauth(?:-([2-9]|[1-9]\d+))?$")
_PROVIDER_RE = re.compile(r"^claude(?:-([2-9]|[1-9]\d+))?$")


def account_number_for_access_path(key: str | None) -> int | None:
    """1 for ``anthropic-oauth``, N for ``anthropic-oauth-N``, else None."""
    match = _PATH_RE.match(str(key or ""))
    if not match:
        return None
    return int(match.group(1)) if match.group(1) else 1


def account_number_for_provider(provider_id: str | None) -> int | None:
    """1 for ``claude``, N for ``claude-N``, else None."""
    match = _PROVIDER_RE.match(str(provider_id or ""))
    if not match:
        return None
    return int(match.group(1)) if match.group(1) else 1


def is_claude_account_path(key: str | None) -> bool:
    return account_number_for_access_path(key) is not None


def is_extra_account_path(key: str | None) -> bool:
    """An access path for a second or later Claude account."""
    number = account_number_for_access_path(key)
    return number is not None and number > 1


def provider_id(number: int) -> str:
    return DEFAULT_PROVIDER_ID if number == 1 else f"{DEFAULT_PROVIDER_ID}-{number}"


def access_path(number: int) -> str:
    return DEFAULT_ACCESS_PATH if number == 1 else f"{DEFAULT_ACCESS_PATH}-{number}"


def label(number: int) -> str:
    return "Claude" if number == 1 else f"Claude account {number}"


def provider_for_access_path(key: str | None) -> str | None:
    number = account_number_for_access_path(key)
    return provider_id(number) if number is not None else None


def access_path_for_provider(provider: str | None) -> str | None:
    number = account_number_for_provider(provider)
    return access_path(number) if number is not None else None


def extra_account_numbers(config=None) -> list[int]:
    """Numbers of the extra accounts present in the installed catalog, sorted."""
    from .utils.config import Config  # noqa: PLC0415 — keep naming import-light

    if config is None:
        try:
            from .service.dependencies import get_service  # noqa: PLC0415

            config = get_service().config
        except Exception:  # noqa: BLE001 — service not up (CLI)
            config = Config()
    try:
        catalog = config.ensure_model_catalog()
    except Exception:  # noqa: BLE001
        catalog = None
    if catalog is None:
        return []
    numbers = {
        account_number_for_access_path(endpoint.access_path.key)
        for endpoint in catalog.endpoints()
    }
    return sorted(n for n in numbers if n is not None and n > 1)
