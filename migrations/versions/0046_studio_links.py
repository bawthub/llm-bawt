"""Studio lists the pictures bots make in chat (TASK-4126).

A ``media_generations`` row can point at the stored picture a bot made
(``asset_id``) instead of holding a file of its own. It goes when that picture
does. ``private_bot_id`` and ``owner_user_id`` keep a private bot's pictures to
that bot and its person, and ``turn_id`` lets wiping the turn take the entry.

Pictures made before this are linked once, from the tool calls that made them.

Revision ID: 0046_studio_links
Revises: 0045_memory_update
Create Date: 2026-12-24
"""

from __future__ import annotations

import json

from alembic import context, op
from sqlalchemy import text

from llm_bawt.utils.schema import ensure_columns, ensure_relations

revision = "0046_studio_links"
down_revision = "0045_memory_update"
branch_labels = None
depends_on = None

COLUMNS = {
    "asset_id": ("TEXT REFERENCES media_assets (id) ON DELETE CASCADE", None),
    "turn_id": ("TEXT", None),
    "private_bot_id": ("TEXT", None),
    "owner_user_id": ("TEXT", None),
}
INDEXES = {
    # One entry per picture.
    "media_generations_asset_idx":
        "CREATE UNIQUE INDEX media_generations_asset_idx ON media_generations (asset_id)",
    "media_generations_turn_idx":
        "CREATE INDEX media_generations_turn_idx ON media_generations (turn_id) WHERE turn_id IS NOT NULL",
}

#: What each provider drew with when a result didn't name its model. Calls that
#: name no provider either are older than the choice: every one of them was Grok.
MODELS = {"grok": "grok-imagine-image", "openai": "gpt-image-2"}

# The result is JSON, sometimes inside a JSON string, so quotes may be escaped.
_FIELD = r"""(?:^|[^_a-z]){name}\\*"\s*:\s*\\*"({value})"""

_MADE = text("""
    SELECT DISTINCT ON (a.id) a.id AS asset_id, a.width, a.height, a.size_bytes, a.mime_type,
           COALESCE(a.owner_user_id, c.user_id) AS owner_user_id,
           c.arguments_json, c.provider, c.model, c.turn_id, c.created_at,
           COALESCE(a.private_bot_id, (SELECT t.bot_slug FROM bot_profile_tags t
                                       WHERE t.bot_slug = lower(c.bot_id) AND t.tag_slug = 'private'))
               AS private_bot_id
    FROM (SELECT created_at, turn_id, bot_id, user_id, arguments_json,
                 substring(result_text FROM :asset) AS asset_id,
                 substring(result_text FROM :provider) AS provider,
                 substring(result_text FROM :model) AS model
          FROM tool_call_records
          WHERE tool_name IN ('generate_image', 'mcp__bawthub__generate_image')
            AND is_error IS NOT TRUE) c
    JOIN media_assets a ON a.id = c.asset_id AND a.kind = 'image'
    ORDER BY a.id, c.created_at
""")

_LINK = text("""
    INSERT INTO media_generations
        (id, status, progress, media_type, prompt, provider, model, aspect_ratio, resolution, duration,
         width, height, file_size_bytes, mime_type, created_at, completed_at,
         asset_id, turn_id, private_bot_id, owner_user_id)
    VALUES ('gen_' || substr(md5(:asset_id), 1, 20), 'completed', 100, 'image', :prompt, :provider, :model,
            :aspect_ratio, :resolution, NULL, :width, :height, :size_bytes, :mime_type, :created_at, :created_at,
            :asset_id, :turn_id, :private_bot_id, :owner_user_id)
    ON CONFLICT DO NOTHING
""")


def _arguments(raw: str | None) -> dict:
    try:
        parsed = json.loads(raw or "")
    except ValueError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _text(arguments: dict, name: str) -> str | None:
    value = arguments.get(name)
    return value.replace("\x00", "").strip() or None if isinstance(value, str) else None


def link_earlier_pictures(conn) -> int:
    """One Studio entry for each picture still stored whose prompt was kept."""
    patterns = {"asset": _FIELD.format(name="asset_id", value="ma_[0-9A-Z]{26}"),
                "provider": _FIELD.format(name="provider", value="[a-z0-9_-]+"),
                "model": _FIELD.format(name="model", value="[A-Za-z0-9._-]+")}
    linked = 0
    for row in conn.execute(_MADE, patterns).mappings().all():
        arguments = _arguments(row["arguments_json"])
        prompt = _text(arguments, "prompt")
        if not prompt:
            continue
        provider = row["provider"] or (_text(arguments, "provider") or "grok").lower()
        linked += conn.execute(_LINK, {
            **{key: row[key] for key in ("asset_id", "width", "height", "size_bytes", "mime_type", "created_at",
                                         "turn_id", "private_bot_id", "owner_user_id")},
            "prompt": prompt, "provider": provider,
            "model": row["model"] or _text(arguments, "model") or MODELS.get(provider, provider),
            "aspect_ratio": _text(arguments, "aspect_ratio"), "resolution": _text(arguments, "resolution"),
        }).rowcount
    return linked


def upgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("0046_studio_links inspects the live catalog; run it online, not with --sql")
    conn = op.get_bind()
    ensure_columns(conn, "media_generations", COLUMNS)
    # Its creation marks the first run: a replay never brings back entries the user removed.
    if "media_generations_asset_idx" in ensure_relations(conn, INDEXES):
        link_earlier_pictures(conn)


def downgrade() -> None:
    # Preserve the entries and their privacy marks.
    pass
