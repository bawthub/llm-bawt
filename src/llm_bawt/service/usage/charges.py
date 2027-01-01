"""What the Usage page can't read from chat turns: who paid, and background work (TASK-4556).

Chat turns carry their own cost. This adds the rest of a period:

* ``paths``: every access path's kind of billing and the API key that pays it;
* ``background``: background calls per access path, model, bot and job;
* ``deleted``: charges of chats deleted since, whose bot and model went with them;
* ``bots``: which recorded bot IDs were renamed or belong to no bot any more.

A background call is read from one record only: ``api_balance_ledger`` for a path
with a balance, whose rows name the bot they were made for, and
``utility_usage`` for the paths no ledger covers. Every charge is returned,
private and deleted bots' included, so a period adds up; a call that names no
bot has a null ``bot_id``.

A ledger row names its job since TASK-4705. An older one takes the job of the
``utility_usage`` row with the same model and token counts written as it was
charged; a picture or video is known by its model. ``job`` is null for the rest.

Each row also has its tokens (TASK-5142) and how many of its calls have none
recorded (``uncounted``): live calls, some pictures, and every deleted chat.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import text

from ...providers.account_numbers import api_key_path
from ...providers.key_accounts import path_keys
from .balance import SOURCE_CHAT, SOURCE_MAINTENANCE, balance_adapter_for_path
from .spending import job_name

_KINDS = {"metered": "api", "subscription": "subscription"}
#: Counted as chat turns are: cache writes are part of fresh input, and given apart too. Null when no call of a
#: row was measured.
_TOKENS = ("fresh_input_tokens", "cache_read_tokens", "cache_write_tokens", "output_tokens")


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


def charges(conn: Any, *, start: datetime, end: datetime, edges: list[datetime] | None = None) -> dict[str, Any]:
    """Everything above for [start, end).

    ``edges``, in order, split the rows by time as well: a row's ``slot`` is the last edge its calls don't precede.
    """
    paths = access_path_kinds(conn)
    since = {path: facts["connected_at"] for path, facts in paths.items() if facts["connected_at"]}
    span = {"start": start, "end": end, "chat": SOURCE_CHAT, "maint": SOURCE_MAINTENANCE,
            "keys": list(since), "since": list(since.values()), "edges": edges or [start]}
    connected = "SELECT * FROM unnest(CAST(:keys AS text[]), CAST(:since AS timestamptz[])) AS k(path, since)"
    ledger = conn.execute(text(f"""
        WITH keys AS ({connected}), rows AS (
            SELECT l.*, l.source = :maint AS background,
                   CASE WHEN l.source = :maint THEN l.usage_json::jsonb END AS facts
            FROM api_balance_ledger l
            WHERE l.turn_created_at >= :start AND l.turn_created_at < :end
              AND (l.source = :maint
                   OR l.source = :chat AND NOT EXISTS (SELECT 1 FROM turn_logs t WHERE t.id = split_part(l.turn_id, '#', 1)))
        ), billed AS MATERIALIZED (
            -- The time allowed below is 12 s, so it always falls in two 12 s slots. Both sides carry their slot
            -- before they meet: calls with the same counts (often all zero) are then compared only near each other.
            SELECT r.turn_id, r.turn_created_at, (r.facts ->> 'model') || '@' || r.access_path_key AS model,
                   r.facts ->> 'input_tokens' AS input, r.facts ->> 'cache_read_tokens' AS cached,
                   r.facts ->> 'output_tokens' AS output,
                   floor(extract(epoch FROM r.turn_created_at - interval '2 seconds') / 12)::bigint + n AS slot
            FROM rows r CROSS JOIN generate_series(0, 1) AS n
            WHERE NOT r.facts ? 'job'
        ), recorded AS MATERIALIZED (
            SELECT id, caller, created_at, model, input_tokens::text AS input, cache_read_tokens::text AS cached,
                   output_tokens::text AS output, floor(extract(epoch FROM created_at) / 12)::bigint AS slot
            FROM utility_usage
            WHERE NOT estimated
              AND created_at >= :start - interval '2 seconds' AND created_at < :end + interval '10 seconds'
        ), candidates AS (
            SELECT b.turn_id, u.id, u.caller,
                   row_number() OVER (PARTITION BY b.turn_id
                                      ORDER BY abs(extract(epoch FROM u.created_at - b.turn_created_at)), u.id) AS nearest,
                   min(u.caller) OVER (PARTITION BY b.turn_id) = max(u.caller) OVER (PARTITION BY b.turn_id) AS one_job
            FROM billed b JOIN recorded u USING (slot, model, input, cached, output)
            WHERE u.created_at BETWEEN b.turn_created_at - interval '2 seconds' AND b.turn_created_at + interval '10 seconds'
        ), matched AS (  -- a call several charges point at says nothing sure about any of them
            SELECT min(turn_id) AS turn_id, min(caller) AS caller FROM candidates
            WHERE nearest = 1 GROUP BY id HAVING count(*) = 1 AND bool_and(one_job)
        )
        SELECT r.access_path_key AS path, r.background, r.facts ->> 'model' AS model, r.facts ->> 'bot_id' AS bot_id,
               COALESCE(r.facts ->> 'job', r.facts ->> 'kind', m.caller,
                        (SELECT min(kind) FROM media_models WHERE model_id = r.facts ->> 'model')) AS job,
               COALESCE(r.turn_created_at < k.since, false) AS earlier_key,
               width_bucket(r.turn_created_at, CAST(:edges AS timestamptz[])) - 1 AS slot,
               COUNT(*) AS calls, COUNT(*) FILTER (WHERE r.cost_usd IS NULL) AS unpriced, SUM(r.cost_usd) AS cost,
               SUM((r.facts ->> 'input_tokens')::bigint + COALESCE((r.facts ->> 'cache_write_tokens')::bigint, 0)) AS fresh_input_tokens,
               SUM((r.facts ->> 'cache_read_tokens')::bigint) AS cache_read_tokens,
               SUM((r.facts ->> 'cache_write_tokens')::bigint) AS cache_write_tokens,
               SUM((r.facts ->> 'output_tokens')::bigint) AS output_tokens,
               COUNT(*) FILTER (WHERE r.facts ->> 'input_tokens' IS NULL) AS uncounted
        FROM rows r LEFT JOIN keys k ON k.path = r.access_path_key LEFT JOIN matched m ON m.turn_id = r.turn_id
        GROUP BY 1, 2, 3, 4, 5, 6, 7
    """), span).mappings().all()
    # A failed call that no provider reported usage for cost nothing that is known of. These records store a count
    # that wasn't reported as a guess or as zeros, so neither is a measurement.
    recorded = conn.execute(text(f"""
        WITH keys AS ({connected}), calls AS (
            SELECT NULLIF(split_part(model, '@', 2), '') AS path, NULLIF(split_part(model, '@', 1), '') AS model,
                   bot_id, caller, created_at, cost_usd,
                   input_tokens + cache_write_tokens AS fresh, cache_read_tokens AS cached, cache_write_tokens AS written,
                   output_tokens AS output,
                   NOT estimated AND input_tokens + cache_write_tokens + cache_read_tokens + output_tokens > 0 AS counted
            FROM utility_usage WHERE created_at >= :start AND created_at < :end
              AND NOT (cost_usd IS NULL AND estimated AND outcome <> 'ok')
        )
        SELECT c.path, true AS background, c.model, c.bot_id, c.caller AS job, COALESCE(c.created_at < k.since, false) AS earlier_key,
               width_bucket(c.created_at, CAST(:edges AS timestamptz[])) - 1 AS slot,
               COUNT(*) AS calls, COUNT(*) FILTER (WHERE c.cost_usd IS NULL) AS unpriced, SUM(c.cost_usd) AS cost,
               SUM(c.fresh) FILTER (WHERE c.counted) AS fresh_input_tokens, SUM(c.cached) FILTER (WHERE c.counted) AS cache_read_tokens,
               SUM(c.written) FILTER (WHERE c.counted) AS cache_write_tokens,
               SUM(c.output) FILTER (WHERE c.counted) AS output_tokens, COUNT(*) FILTER (WHERE NOT c.counted) AS uncounted
        FROM calls c LEFT JOIN keys k ON k.path = c.path
        GROUP BY 1, 2, 3, 4, 5, 6, 7
    """), span).mappings().all()

    rows = [*ledger, *(row for row in recorded if row["path"] and balance_adapter_for_path(row["path"]) is None)]
    found: dict[str, list] = {"background": [], "deleted": []}
    for row in rows:
        found["background" if row["background"] else "deleted"].append({
            **{key: row[key] for key in ("path", "earlier_key", "model", "bot_id", "calls", "unpriced", "uncounted", "slot")},
            **{key: None if row[key] is None else int(row[key]) for key in _TOKENS},
            "job": job_name(row["job"]),
            "cost_usd": None if row["cost"] is None else str(row["cost"])})
    asked = {row["bot_id"] for row in rows if row["bot_id"]}
    return {"paths": paths, **found, "bots": recorded_bots(conn, asked, start=start, end=end)}


def recorded_bots(conn: Any, asked: set[str], *, start: datetime, end: datetime) -> dict[str, Any]:
    """Which bot each recorded ID means now: ``asked`` and those of the period's chat turns.

    ``renamed`` maps an ID a bot no longer has to the one it has now. ``deleted``
    lists the IDs that lead to no bot. Any other ID is a bot's own.
    """
    from ...bot_slug_aliases import aliases_by_bot
    from ...utils.bot_partition import sanitize_table_name

    ids = asked | set(conn.execute(text(
        "SELECT DISTINCT bot_id FROM turn_logs WHERE created_at >= :start AND created_at < :end AND bot_id <> ''"),
        {"start": start, "end": end}).scalars())
    live = set(conn.execute(text("SELECT slug FROM bot_profiles")).scalars())
    renames = dict(conn.execute(text(
        "SELECT old_slug, new_slug FROM bot_renames WHERE status IN ('moved', 'done') ORDER BY id")).all())
    aliases = {old: bot for bot, olds in aliases_by_bot(conn).items() for old in olds}

    def current(bot: str) -> str | None:
        passed: set[str] = set()
        while bot not in live:
            following = aliases.get(sanitize_table_name(bot)) or renames.get(bot)
            if following is None or bot in passed:
                return None
            passed.add(bot)
            bot = following
        return bot

    now = {bot: current(bot) for bot in sorted(ids)}
    return {"renamed": {old: bot for old, bot in now.items() if bot is not None and bot != old},
            "deleted": [old for old, bot in now.items() if bot is None]}
