"""Fold "1M" Claude models into the plain ones, keeping each bot's compact size (TASK-4471).

Since version 5 the plain Opus, Sonnet and Fable ids already hold 1M tokens, so
their ``[1m]`` twin was only ever added for its own compact size. A bot now has
one itself (``agent_compact_size``), so bots, settings and schedules on a twin
move to the plain model and the twin goes. A bot whose limit would change gets
its old one written down. The previous release reads every row left behind; it
only ignores the new setting. Usage and turn history name models as text and
are not touched.

Revision ID: 0059_one_claude_size
Revises: 0058_going_back
Create Date: 2026-12-26
"""

from __future__ import annotations

import json
import re

from alembic import op
from sqlalchemy import text

revision = "0059_one_claude_size"
down_revision = "0058_going_back"
branch_labels = None
depends_on = None

#: 4.6 still needs ``[1m]`` for its 1M window, so only 5 and later match. Moving
#: names such as ``opus[1m]`` have no version and stay.
TWIN = re.compile(r"^(claude-(?:opus|sonnet|fable)-(?:[5-9]|[1-9]\d)(?:-\d+)*)\[1m\]$")
#: What the app used for an unset global limit when this was written.
GLOBAL_COMPACT = 200_000


def _plain_name(name: str) -> str:
    return re.sub(r"\s*(\[1m\]|\(1m\)|(· )?\b1m\b( context)?)", "", name, flags=re.IGNORECASE).strip()


def _endpoints(conn) -> list[dict]:
    return [dict(row) for row in conn.execute(text("""
        SELECT e.id, e.model_id, e.access_path_id, a.key AS access, m.key, m.display_name,
               m.compact_threshold, COALESCE(e.upstream_model_id, m.key) AS upstream,
               COALESCE(e.context_window_override, m.default_context_window) AS size
          FROM model_endpoints e
          JOIN models m ON m.id = e.model_id
          JOIN access_paths a ON a.id = e.access_path_id
         WHERE a.vendor = 'anthropic' AND a.protocol = 'anthropic-messages'
         ORDER BY e.access_path_id, e.id
    """)).mappings()]


def _global_compact(conn) -> int:
    stored = conn.execute(text("""
        SELECT value_json FROM runtime_settings
         WHERE scope_type = 'global' AND scope_id = '*' AND key = 'agent_compact_threshold'
    """)).scalar()
    try:
        value = json.loads(stored) if stored else None
    except ValueError:
        value = None
    return value if type(value) is int else GLOBAL_COMPACT


def _keep_limits(conn, twin: dict, plain_compact: int | None, shared: int) -> None:
    """Write down the limit of each agent bot on ``twin`` that the move would change."""
    before = shared if twin["compact_threshold"] is None else twin["compact_threshold"]
    after = shared if plain_compact is None else plain_compact
    if before == after:
        return
    # 0 is "no limit", which for one bot is all its model holds.
    size = min(before, twin["size"]) if before > 0 else twin["size"]
    conn.execute(text("""
        INSERT INTO runtime_settings (scope_type, scope_id, key, value_json, updated_at)
        SELECT 'bot', slug, 'agent_compact_size', :size, NOW() FROM bot_profiles
         WHERE endpoint_id = :twin AND agent_backend IS NOT NULL
        ON CONFLICT (scope_type, scope_id, key) DO NOTHING
    """), {"size": json.dumps(size), "twin": twin["id"]})


def _rename_references(conn, names: dict[str, str]) -> None:
    def renamed(value):
        if isinstance(value, str):
            return names.get(value.strip(), value)
        if isinstance(value, list):
            return [renamed(item) for item in value]
        if isinstance(value, dict):
            return {key: renamed(item) for key, item in value.items()}
        return value

    for row in conn.execute(text("SELECT id, value_json FROM runtime_settings")).all():
        if not any(name in row.value_json for name in names):
            continue
        try:
            value = json.loads(row.value_json)
        except ValueError:
            continue
        if (new := renamed(value)) != value:
            conn.execute(text("UPDATE runtime_settings SET value_json = :value, updated_at = NOW() WHERE id = :id"),
                         {"value": json.dumps(new), "id": row.id})
    for old, new in names.items():
        conn.execute(text("UPDATE prompt_schedules SET requested_model = :new WHERE requested_model = :old"),
                     {"old": old, "new": new})
        conn.execute(text("""
            UPDATE bot_profiles
               SET agent_backend_config = jsonb_set(agent_backend_config::jsonb, '{subagent_model}', to_jsonb(CAST(:new AS text)))
             WHERE agent_backend_config->>'subagent_model' = :old
        """), {"old": old, "new": new if "@" in old else new.partition("@")[0]})  # sent to Claude as is


def fold(conn) -> None:
    twins = [row for row in _endpoints(conn) if TWIN.match(row["upstream"])]
    if not twins:
        return
    shared = _global_compact(conn)
    names: dict[str, str] = {}
    for twin in twins:
        base = TWIN.match(twin["upstream"]).group(1)
        plain = [row for row in _endpoints(conn) if row["upstream"] == base]
        same_access = next((row for row in plain if row["access_path_id"] == twin["access_path_id"]), None)
        target = same_access or next(iter(plain), None)
        if target is None:
            named = conn.execute(text("SELECT id, key, compact_threshold FROM models WHERE key = :key"),
                                 {"key": base}).mappings().first()
            if named is None:
                # No plain model yet: this one becomes it, compact size and all.
                conn.execute(text("""
                    UPDATE models SET key = :key, display_name = :name, updated_at = NOW() WHERE id = :id
                """), {"key": base, "name": _plain_name(twin["display_name"]) or base, "id": twin["model_id"]})
                target = {"model_id": twin["model_id"], "key": base,
                          "compact_threshold": twin["compact_threshold"]}
            else:
                target = {"model_id": named["id"], "key": named["key"],
                          "compact_threshold": named["compact_threshold"]}
        _keep_limits(conn, twin, target["compact_threshold"], shared)
        # A plain model saved with a smaller window would cut the kept limit down.
        conn.execute(text("""
            UPDATE models SET default_context_window = GREATEST(default_context_window, :size), updated_at = NOW()
             WHERE id = :id
        """), {"size": twin["size"], "id": target["model_id"]})
        if same_access:
            conn.execute(text("""
                UPDATE model_endpoints SET context_window_override = GREATEST(context_window_override, :size)
                 WHERE id = :id AND context_window_override IS NOT NULL
            """), {"size": twin["size"], "id": same_access["id"]})
            for column in ("endpoint_id", "secondary_endpoint_id"):
                conn.execute(text(f"UPDATE bot_profiles SET {column} = :new WHERE {column} = :old"),
                             {"new": same_access["id"], "old": twin["id"]})
            conn.execute(text("DELETE FROM model_endpoints WHERE id = :id"), {"id": twin["id"]})
        else:
            # The plain model isn't on this access yet: the endpoint itself moves, id and bots with it.
            conn.execute(text("""
                UPDATE model_endpoints SET model_id = :model, upstream_model_id = :upstream, updated_at = NOW()
                 WHERE id = :id
            """), {"model": target["model_id"], "upstream": None if target["key"] == base else base, "id": twin["id"]})
            # The profile trigger copies the model's name onto the bot.
            conn.execute(text("UPDATE bot_profiles SET endpoint_id = endpoint_id WHERE endpoint_id = :id"),
                         {"id": twin["id"]})
        reference = f"{target['key']}@{twin['access']}"
        for old in {twin["key"], twin["upstream"]} - {target["key"]}:
            names[f"{old}@{twin['access']}"] = reference
            # Without an access it meant the first one, which is how these are ordered.
            names.setdefault(old, reference)
        conn.execute(text("""
            DELETE FROM models m WHERE id = :id AND NOT EXISTS (SELECT 1 FROM model_endpoints WHERE model_id = m.id)
        """), {"id": twin["model_id"]})
    _rename_references(conn, names)


def upgrade() -> None:
    fold(op.get_bind())


def downgrade() -> None:
    pass
