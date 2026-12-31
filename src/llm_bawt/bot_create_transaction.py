"""Single commit boundary for a complete new bot profile, tags, and overrides."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from fastapi import HTTPException
from sqlalchemy import inspect, text
from sqlmodel import Session

from .bot_purge_inventory import BLOCKS_REUSE
from .runtime_settings import BotProfile, BotProfileStore, ProfileWriteGuard, RuntimeSetting
from .setting_definitions import SETTING_DEFINITIONS, STORAGE_RUNTIME_SETTING
from .utils.bot_partition import lock_bot_storage, require_usable_new_slug, sanitize_table_name, storage_id_sql


def retained_identity(conn, slug: str, storage_id: str, *, ignore: tuple[str, ...] = ()) -> str | None:
    """Why a new ID would inherit a deleted bot's audit, settings or stored turns, or None.

    Partition rows use a lossy sanitized ID; tag, setting and audit slugs can
    also identify a *different* bot that maps to that same ID (live bots are
    :func:`require_usable_new_slug`'s job). Checks both forms; call under the
    storage lock before any write (a purge holds the same lock). ``ignore``
    names inventory entries the caller judges itself.
    """
    reason = f"An earlier bot used the ID '{slug}' and its data is still here. Choose a different name."
    tables = set(inspect(conn).get_table_names())
    identities = (
        ("bot_profile_tags", "bot_slug", None),
        ("bot_profile_changes", "bot_slug", None),
        ("runtime_settings", "scope_id", "scope_type='bot'"),
        ("prompt_templates", "scope_id", "scope_type='bot'"),
        ("prompt_template_versions", "scope_id", "scope_type='bot'"),
        ("entity_profiles", "entity_id", "entity_type::text IN ('BOT','bot')"),
        ("entity_profile_attributes", "entity_id", "entity_type::text IN ('BOT','bot')"),
    )
    for table, column, qualifier in identities:
        if table not in tables:
            continue
        where = (f"{qualifier} AND " if qualifier else "")
        if conn.execute(text(
            f"SELECT EXISTS (SELECT 1 FROM {table} WHERE {where}{storage_id_sql(column)}=:storage)"
        ), {"storage": storage_id}).scalar_one():
            return reason
    params = {"slug": slug, "storage": storage_id}
    for spec in BLOCKS_REUSE:
        if spec.key not in ignore and spec.present(tables) and conn.execute(text(
            f"SELECT EXISTS (SELECT 1 FROM {spec.table} WHERE {spec.predicate})"
        ), params).scalar_one():
            return reason
    return None


class BotCreateTransaction:
    """Persist a complete create under the profile's existing admission/tag lock.

    Runtime settings and bot tags share the profile transaction. A table lock is
    deliberately brief and create-only: legacy settings writers do not take the
    per-bot lock, and a deleted profile may leave bot-scoped settings behind.
    Refuse that pre-existing identity rather than silently importing its options.
    """

    def __init__(self, store: BotProfileStore):
        if store.engine is None:
            raise HTTPException(status_code=503, detail="Bot profiles DB unavailable")
        self.store = store

    @classmethod
    def refuse_unusable_name(cls, conn, slug: str) -> None:
        """Every reason a create refuses this ID. Reads only, so a plan can ask the same question."""
        # The store checks this too; here it answers before the vaguer
        # retained-data refusals.
        require_usable_new_slug(conn, slug)
        cls._refuse_retained_identity(conn, slug, sanitize_table_name(slug))

    @staticmethod
    def _refuse_retained_identity(conn, slug: str, storage_id: str) -> None:
        """A create may not take a retired name, or inherit a deleted bot's data."""
        from . import bot_slug_aliases
        if bot_slug_aliases.storage_id_reserved(conn, storage_id):
            raise HTTPException(status_code=409, detail=(
                f"The ID '{slug}' is an earlier name of another bot. Choose a different name."))
        if reason := retained_identity(conn, slug, storage_id):
            raise HTTPException(status_code=409, detail=reason)

    def create(
        self,
        payload: dict[str, object],
        overrides: dict[str, Any],
        guard: ProfileWriteGuard,
        validate_writes: Callable[[Any, list[tuple[str, str, str, object]]], None],
        *,
        on_create: Callable[[Any, BotProfile], None] | None = None,
        before_create: Callable[[Any], None] | None = None,
    ) -> BotProfile:
        with Session(self.store.engine, expire_on_commit=False) as session:
            conn = session.connection()
            slug = str(payload["slug"]).strip().lower()
            lock_bot_storage(conn, sanitize_table_name(slug))
            self.refuse_unusable_name(conn, slug)
            profile = self.store.upsert(
                payload, guard=guard, session=session, create_only=True,
                **({"before_create": before_create} if before_create is not None else {}),
            )
            slug = profile.slug
            if conn.dialect.name == "postgresql":
                conn.execute(text("LOCK TABLE runtime_settings IN SHARE ROW EXCLUSIVE MODE"))
            orphaned = conn.execute(text(
                "SELECT EXISTS (SELECT 1 FROM runtime_settings "
                "WHERE scope_type='bot' AND scope_id=:slug)"
            ), {"slug": slug}).scalar_one()
            if orphaned:
                raise HTTPException(status_code=409, detail="Existing bot settings require cleanup before this slug can be reused")

            persona_id = profile.prompt_override_id
            if persona_id is not None:
                persona = conn.execute(text(
                    "SELECT 1 FROM prompt_templates WHERE id=:id AND category='persona' "
                    "AND scope_type='global' FOR KEY SHARE"
                ), {"id": persona_id}).first()
                if persona is None:
                    raise HTTPException(status_code=422, detail="Selected persona is not available")

            overrides = dict(overrides)
            scope = overrides.get("history_scope")
            continuity = overrides.get("session_memory_continuity")
            if scope is not None:
                mirrored = scope != "none"
                if continuity is not None and continuity != mirrored:
                    raise HTTPException(status_code=422, detail="session_memory_continuity must mirror history_scope")
                overrides["session_memory_continuity"] = mirrored

            writes = []
            for key, value in overrides.items():
                definition = SETTING_DEFINITIONS.get(key)
                if (definition is None or definition.storage != STORAGE_RUNTIME_SETTING
                        or not definition.applies_to):
                    raise HTTPException(status_code=422, detail=f"Not an editable bot setting: {key}")
                if value is None:  # new bot: null/omission means inherit, not a stored JSON null
                    continue
                if profile.bot_type not in definition.applies_to:
                    raise HTTPException(status_code=422, detail=f"Not an editable bot setting: {key}")
                if not definition.accepts(value):
                    raise HTTPException(status_code=422, detail=f"Invalid value for bot setting: {key}")
                try:
                    encoded = json.dumps(value, ensure_ascii=False, allow_nan=False)
                except (TypeError, ValueError) as exc:
                    raise HTTPException(status_code=422, detail=f"Invalid JSON for bot setting: {key}") from exc
                writes.append(("bot", slug, key, value, encoded))

            validate_writes(conn, [(scope, bot, key, value) for scope, bot, key, value, _ in writes])
            for scope, bot, key, _value, encoded in writes:
                session.add(RuntimeSetting(scope_type=scope, scope_id=bot, key=key, value_json=encoded))
            if on_create is not None:
                on_create(conn, profile)
            session.commit()
            return profile
