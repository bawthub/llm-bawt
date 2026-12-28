"""What the Usage page can't read from chat turns: who paid, and background work (TASK-4556).

Chat turns carry their own cost. This adds the rest of a period:

* ``paths``: every access path's kind of billing and the API key that pays it;
* ``background``: background calls per access path, model and bot;
* ``deleted``: charges of chats deleted since, whose bot and model went with them.

A background call is read from one record only: ``api_balance_ledger`` for a path
with a balance, whose rows name the bot they were made for, and
``utility_usage`` for the paths no ledger covers. Calls of a bot outside
``bots`` are left out.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import text

from ...providers.account_numbers import api_key_path
from ...providers.key_accounts import path_keys
from .balance import SOURCE_CHAT, SOURCE_MAINTENANCE, balance_adapter_for_path

_KINDS = {"metered": "api", "subscription": "subscription"}


def access_path_kinds(conn: Any) -> dict[str, dict[str, Any]]:
    """Access path -> ``kind`` (api, subscription, local, unknown), ``vendor`` and its key."""
    from ...providers.registry import access_path_billing_mode

    vendors = dict(conn.execute(text("SELECT key, vendor FROM access_paths")).all())
    keys = path_keys(conn)
    for path in keys:  # a removed key's paths are gone, but not what it paid
        vendors.setdefault(path, vendors.get(api_key_path(path)[0]))
    return {path: {
        "kind": "local" if vendors.get(path) == "local" else _KINDS.get(access_path_billing_mode(path), "unknown"),
        "vendor": vendors.get(path), "key_name": None, "connected_at": None,
        **({"key_name": keys[path]["name"], "connected_at": keys[path]["connected_at"]} if path in keys else {}),
    } for path in sorted(vendors)}


def charges(conn: Any, *, start: datetime, end: datetime, bots: list[str]) -> dict[str, Any]:
    """Everything above for [start, end). ``bots`` are the ones the reader may see."""
    paths = access_path_kinds(conn)
    since = {path: facts["connected_at"] for path, facts in paths.items() if facts["connected_at"]}
    span = {"start": start, "end": end, "chat": SOURCE_CHAT, "maint": SOURCE_MAINTENANCE,
            "keys": list(since), "since": list(since.values())}
    connected = "SELECT * FROM unnest(CAST(:keys AS text[]), CAST(:since AS timestamptz[])) AS k(path, since)"
    ledger = conn.execute(text(f"""
        WITH keys AS ({connected}), rows AS (
            SELECT l.*, l.source = :maint AS background,
                   CASE WHEN l.source = :maint THEN l.usage_json::jsonb END AS facts
            FROM api_balance_ledger l
            WHERE l.turn_created_at >= :start AND l.turn_created_at < :end
              AND (l.source = :maint
                   OR l.source = :chat AND NOT EXISTS (SELECT 1 FROM turn_logs t WHERE t.id = l.turn_id))
        )
        SELECT r.access_path_key AS path, r.background, r.facts ->> 'model' AS model, r.facts ->> 'bot_id' AS bot_id,
               COALESCE(r.turn_created_at < k.since, false) AS earlier_key,
               COUNT(*) AS calls, COUNT(*) FILTER (WHERE r.cost_usd IS NULL) AS unpriced, SUM(r.cost_usd) AS cost
        FROM rows r LEFT JOIN keys k ON k.path = r.access_path_key
        GROUP BY 1, 2, 3, 4, 5
    """), span).mappings().all()
    # A failed call that no provider reported usage for cost nothing that is known of.
    recorded = conn.execute(text(f"""
        WITH keys AS ({connected}), calls AS (
            SELECT NULLIF(split_part(model, '@', 2), '') AS path, NULLIF(split_part(model, '@', 1), '') AS model,
                   bot_id, created_at, cost_usd
            FROM utility_usage WHERE created_at >= :start AND created_at < :end
              AND NOT (cost_usd IS NULL AND estimated AND outcome <> 'ok')
        )
        SELECT c.path, true AS background, c.model, c.bot_id, COALESCE(c.created_at < k.since, false) AS earlier_key,
               COUNT(*) AS calls, COUNT(*) FILTER (WHERE c.cost_usd IS NULL) AS unpriced, SUM(c.cost_usd) AS cost
        FROM calls c LEFT JOIN keys k ON k.path = c.path
        GROUP BY 1, 2, 3, 4, 5
    """), span).mappings().all()

    rows = [*ledger, *(row for row in recorded if row["path"] and balance_adapter_for_path(row["path"]) is None)]
    found: dict[str, list] = {"background": [], "deleted": []}
    for row in rows:
        if row["bot_id"] and row["bot_id"] not in bots:
            continue
        found["background" if row["background"] else "deleted"].append({
            **{key: row[key] for key in ("path", "earlier_key", "model", "bot_id", "calls", "unpriced")},
            "cost_usd": None if row["cost"] is None else str(row["cost"])})
    return {"paths": paths, **found}
