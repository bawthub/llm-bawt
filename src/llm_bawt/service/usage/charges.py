"""What the Usage page can't read from chat turns: who paid, and background work (TASK-4556).

Chat turns carry their own cost. This adds the rest of a period:

* ``paths``: every access path's kind of billing and the API key that pays it;
* ``background``: background calls per access path, model and bot;
* ``deleted``: charges of chats deleted since, whose bot and model went with them.

``utility_usage`` knows a background call's bot but has no pictures or live
calls; ``api_balance_ledger`` has every paid call but no bot. Both record the
same call at the same price, so what the ledger holds beyond the calls that name
a bot is background work without one. Calls of a bot outside ``bots`` are left
out entirely, never moved into that remainder.
"""
from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import text

from ...providers.account_numbers import api_key_path
from ...providers.key_accounts import path_keys
from .balance import SOURCE_CHAT, SOURCE_MAINTENANCE

_FIGURES = ("calls", "unpriced", "cost_usd")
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


def _add(into: dict, key: tuple, row: Any) -> None:
    total = into.setdefault(key, [0, 0, None])
    total[0] += row["calls"]
    total[1] += row["unpriced"]
    if row["cost"] is not None:
        total[2] = (total[2] or Decimal(0)) + Decimal(row["cost"])


def _less(whole: list, part: list) -> list:
    """What is left of ``whole``; the two tables can disagree by a call at the period's edge."""
    cost = None if whole[2] is None else max(whole[2] - (part[2] or 0), Decimal(0))
    return [max(whole[0] - part[0], 0), max(whole[1] - part[1], 0), cost]


def without_a_bot(ledger: list, recorded: list, named: list) -> list:
    """Calls that name no bot: the fuller of the two records, less the calls that do."""
    costs = [c for c in (ledger[2], recorded[2]) if c is not None]
    whole = [max(ledger[0], recorded[0]), max(ledger[1], recorded[1]), max(costs) if costs else None]
    return _less(whole, named)


def charges(conn: Any, *, start: datetime, end: datetime, bots: list[str]) -> dict[str, Any]:
    """Everything above for [start, end). ``bots`` are the ones the reader may see."""
    paths = access_path_kinds(conn)
    since = {path: facts["connected_at"] for path, facts in paths.items() if facts["connected_at"]}
    span = {"start": start, "end": end, "chat": SOURCE_CHAT, "maint": SOURCE_MAINTENANCE,
            "keys": list(since), "since": list(since.values())}
    connected = "SELECT * FROM unnest(CAST(:keys AS text[]), CAST(:since AS timestamptz[])) AS k(path, since)"
    ledger_rows = conn.execute(text(f"""
        WITH keys AS ({connected})
        SELECT l.access_path_key AS path, l.source = :maint AS background,
               CASE WHEN l.source = :maint THEN l.usage_json::jsonb ->> 'model' END AS model,
               COALESCE(l.turn_created_at < k.since, false) AS earlier_key,
               COUNT(*) AS calls, COUNT(*) FILTER (WHERE l.cost_usd IS NULL) AS unpriced, SUM(l.cost_usd) AS cost
        FROM api_balance_ledger l LEFT JOIN keys k ON k.path = l.access_path_key
        WHERE l.turn_created_at >= :start AND l.turn_created_at < :end
          AND (l.source = :maint OR l.source = :chat AND NOT EXISTS (SELECT 1 FROM turn_logs t WHERE t.id = l.turn_id))
        GROUP BY 1, 2, 3, 4
    """), span).mappings().all()
    call_rows = conn.execute(text(f"""
        WITH keys AS ({connected}), calls AS (
            SELECT NULLIF(split_part(model, '@', 2), '') AS path, NULLIF(split_part(model, '@', 1), '') AS model,
                   bot_id, created_at, cost_usd
            FROM utility_usage WHERE created_at >= :start AND created_at < :end
        )
        SELECT c.path, c.model, c.bot_id, COALESCE(c.created_at < k.since, false) AS earlier_key,
               COUNT(*) AS calls, COUNT(*) FILTER (WHERE c.cost_usd IS NULL) AS unpriced, SUM(c.cost_usd) AS cost
        FROM calls c LEFT JOIN keys k ON k.path = c.path
        GROUP BY 1, 2, 3, 4
    """), span).mappings().all()

    ledger: dict[tuple, list] = {}
    recorded: dict[tuple, list] = {}
    named: dict[tuple, list] = {}
    by_bot: dict[tuple, list] = {}
    deleted: dict[tuple, list] = {}
    for row in ledger_rows:
        _add(ledger if row["background"] else deleted, (row["path"], row["earlier_key"], row["model"]), row)
    for row in call_rows:
        key = (row["path"], row["earlier_key"], row["model"])
        _add(recorded, key, row)
        if row["bot_id"]:
            _add(named, key, row)
            if row["bot_id"] in bots:
                _add(by_bot, (*key, row["bot_id"]), row)

    nothing = [0, 0, None]
    rest = {(*key, None): without_a_bot(ledger.get(key, nothing), recorded.get(key, nothing), named.get(key, nothing))
            for key in {**ledger, **recorded}}

    def out(rows: dict[tuple, list]) -> list[dict[str, Any]]:
        return [{**dict(zip(("path", "earlier_key", "model", "bot_id"), key)), **dict(zip(_FIGURES, figures)),
                 "cost_usd": None if figures[2] is None else str(figures[2])}
                for key, figures in rows.items() if figures[0]]

    return {"paths": paths, "background": out({**by_bot, **rest}), "deleted": out(deleted)}
