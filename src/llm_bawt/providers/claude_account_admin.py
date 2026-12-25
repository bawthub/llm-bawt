"""Add another Claude subscription account (TASK-3033).

An account is a catalog access path: ``anthropic-oauth-N`` copies the first
account's path (vendor, protocol, upstream, auth and per-harness prompt
overrides) and its model endpoints, so every Claude model the first account
offers is pinnable on the new one. Its credential is a separate login under
provider ``claude-N``; nothing here touches a credential.
"""

from __future__ import annotations

from sqlalchemy import Engine, text

from .. import claude_accounts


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
        new_id = conn.execute(
            text(
                """
                INSERT INTO access_paths
                    (key, vendor, protocol, base_url, auth_mechanism, engine_kind,
                     system_prompt_overrides)
                SELECT :key, vendor, protocol, base_url, auth_mechanism, engine_kind,
                       system_prompt_overrides
                FROM access_paths WHERE id = :source
                RETURNING id
                """
            ),
            {"key": claude_accounts.access_path(number), "source": source},
        ).scalar_one()
        conn.execute(
            text(
                """
                INSERT INTO model_endpoints
                    (model_id, access_path_id, upstream_model_id, serving_config,
                     context_window_override, tool_support_override, pricing)
                SELECT model_id, :new_id, upstream_model_id, serving_config,
                       context_window_override, tool_support_override, pricing
                FROM model_endpoints WHERE access_path_id = :source
                """
            ),
            {"new_id": new_id, "source": source},
        )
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
    numbers = {
        claude_accounts.account_number_for_access_path(endpoint.access_path.key)
        for endpoint in catalog.endpoints()
    }
    return sorted(n for n in numbers if n is not None and n > 1)
