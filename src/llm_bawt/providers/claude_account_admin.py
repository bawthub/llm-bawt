"""Add another Claude subscription account (TASK-3033).

An account is a catalog access path: ``anthropic-oauth-N`` copies the first
account's path (vendor, protocol, upstream, auth and per-harness prompt
overrides) and its model endpoints, so every Claude model the first account
offers is pinnable on the new one. Its credential is a separate login under
provider ``claude-N``; nothing here touches a credential.
"""

from __future__ import annotations

from collections.abc import Iterable

from sqlalchemy import Connection, Engine, text

from .. import claude_accounts
from .key_accounts import copy_access_path


def add_claude_account(engine: Engine) -> int:
    """Create the next account's access path and endpoints; return its number."""
    with engine.begin() as conn:
        # One writer at a time picks the next number.
        conn.execute(text("SELECT pg_advisory_xact_lock(hashtext('claude-accounts'))"))
        source = conn.execute(
            text("SELECT id FROM access_paths WHERE key = :key"),
            {"key": claude_accounts.DEFAULT_ACCESS_PATH},
        ).scalar()
        if source is None:
            raise LookupError("the first Claude account's access path is missing")
        keys = conn.execute(
            text("SELECT key FROM access_paths WHERE key LIKE :prefix"),
            {"prefix": f"{claude_accounts.DEFAULT_ACCESS_PATH}-%"},
        ).scalars()
        numbers = [claude_accounts.account_number_for_access_path(k) for k in keys]
        number = max([1, *(n for n in numbers if n)]) + 1
        copy_access_path(conn, source, claude_accounts.access_path(number))
    return number


def extra_account_numbers(config=None) -> list[int]:
    """Numbers of the extra accounts present in the installed catalog, sorted."""
    from ..utils.config import Config  # noqa: PLC0415

    if config is None:
        try:
            from ..service.dependencies import get_service  # noqa: PLC0415

            config = get_service().config
        except Exception:  # noqa: BLE001 — service not up (CLI)
            config = Config()
    try:
        catalog = config.ensure_model_catalog()
    except Exception:  # noqa: BLE001
        catalog = None
    if catalog is None:
        return []
    return _extra_numbers(endpoint.access_path.key for endpoint in catalog.endpoints())


def stored_account_numbers(conn: Connection) -> list[int]:
    """:func:`extra_account_numbers` as the database has it now, not as this process loaded it."""
    return _extra_numbers(conn.execute(text(
        "SELECT DISTINCT a.key FROM access_paths a JOIN model_endpoints e ON e.access_path_id = a.id"
    )).scalars())


def _extra_numbers(path_keys: Iterable[str]) -> list[int]:
    numbers = {claude_accounts.account_number_for_access_path(key) for key in path_keys}
    return sorted(n for n in numbers if n is not None and n > 1)
