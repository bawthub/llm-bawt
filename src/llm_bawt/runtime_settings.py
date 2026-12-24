"""Runtime settings storage and resolution.

Supports layered runtime tuning with precedence:
request overrides > bot DB settings > global DB settings > Config fallback.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
from dataclasses import dataclass
from typing import TYPE_CHECKING
from typing import Any, Protocol

from sqlalchemy import BigInteger, Boolean, Column, DateTime, Integer, String, Text, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.dialects.postgresql import JSONB
from sqlmodel import Field, Session, SQLModel, select

from .utils.config import Config, has_database_credentials
from .utils.schema import SchemaBootstrapGuard
from .bot_types import normalize_bot_type

if TYPE_CHECKING:
    from .bots import Bot

logger = logging.getLogger(__name__)


def _is_global_only(key: str) -> bool:
    """A bot-scope row for a global-only setting is ignored (TASK-2284)."""
    from .setting_definitions import is_global_only_runtime_setting

    return is_global_only_runtime_setting(key)


RUNTIME_SETTING_KEY_MAX_LENGTH = 128
"""Width of ``runtime_settings.key`` and ``scope_id``."""


class RuntimeSetting(SQLModel, table=True):
    """DB-backed runtime setting."""

    __tablename__ = "runtime_settings"

    id: int | None = Field(default=None, primary_key=True)
    scope_type: str = Field(
        sa_column=Column(String(16), nullable=False, index=True),
        description="global or bot",
    )
    scope_id: str = Field(
        sa_column=Column(String(RUNTIME_SETTING_KEY_MAX_LENGTH), nullable=False, index=True),
        description="* for global, bot slug for bot scope",
    )
    key: str = Field(sa_column=Column(String(RUNTIME_SETTING_KEY_MAX_LENGTH), nullable=False, index=True))
    value_json: str = Field(sa_column=Column(Text, nullable=False))
    updated_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        sa_column=Column(DateTime(timezone=True), nullable=False),
    )


class BotProfile(SQLModel, table=True):
    """DB-backed bot personality profile."""

    __tablename__ = "bot_profiles"

    id: int | None = Field(default=None, primary_key=True)
    slug: str = Field(sa_column=Column(String(128), nullable=False, index=True, unique=True))
    name: str = Field(sa_column=Column(String(255), nullable=False))
    description: str = Field(sa_column=Column(Text, nullable=False, default=""))
    system_prompt: str = Field(sa_column=Column(Text, nullable=False))
    # Active persona override. NULL => use ``system_prompt`` (the default persona).
    # When set, points at a ``prompt_templates`` row (category='persona',
    # scope_type='global') whose body REPLACES ``system_prompt`` at prompt-build
    # time. The base ``system_prompt`` is never mutated by switching, so clearing
    # this back to NULL restores the original prompt. See TASK-477.
    prompt_override_id: int | None = Field(
        default=None, sa_column=Column(Integer, nullable=True, index=True)
    )
    requires_memory: bool = Field(default=True)
    voice_optimized: bool = Field(default=False)
    tts_mode: bool = Field(
        default=False, sa_column=Column(Boolean, nullable=False, server_default=text("false"))
    )
    include_summaries: bool = Field(
        default=True, sa_column=Column(Boolean, nullable=False, server_default=text("true"))
    )
    include_in_global_search: bool = Field(
        default=True, sa_column=Column(Boolean, nullable=False, server_default=text("true"))
    )
    uses_tools: bool = Field(default=False)
    uses_search: bool = Field(default=False)
    uses_home_assistant: bool = Field(default=False)
    default_model: str | None = Field(default=None, sa_column=Column(String(255), nullable=True))
    harness: str | None = Field(default=None, sa_column=Column(String(32), nullable=True))
    endpoint_id: int | None = Field(default=None, sa_column=Column(BigInteger, nullable=True, index=True))
    # TASK-2836: Claude endpoint used for the rest of a turn when the primary's
    # quota/usage is exhausted. NULL = no fallback.
    secondary_endpoint_id: int | None = Field(default=None, sa_column=Column(BigInteger, nullable=True))
    # Runtime-owned: accepted turn binding, never changed by profile edits.
    # FK is installed after both independently bootstrapped tables exist.
    last_session_id: str | None = Field(default=None, sa_column=Column(String(36), nullable=True))
    color: str | None = Field(default=None, sa_column=Column(String(64), nullable=True))
    # Optional Rich color name for the CLI; null = derive from ``color``.
    cli_color: str | None = Field(default=None, sa_column=Column(String(64), nullable=True))
    avatar: str | None = Field(default=None, sa_column=Column(String(512), nullable=True))
    # Self-hosted, ready-to-embed render of ``avatar`` as a ``data:`` URL
    # (Twemoji SVG for emoji, normalized small WebP for images). Resolved
    # ONCE at write time so the chat UI never fetches an avatar from an
    # external CDN at runtime. NULL => frontend renders the native emoji
    # glyph (still zero external hosts).
    avatar_render: str | None = Field(default=None, sa_column=Column(Text, nullable=True))
    default_voice: str | None = Field(default=None, sa_column=Column(String(128), nullable=True))
    nextcloud_config: dict[str, Any] | None = Field(default=None, sa_column=Column(JSONB, nullable=True))
    bot_type: str | None = Field(default=None, sa_column=Column(String(32), nullable=True))
    agent_backend: str | None = Field(default=None, sa_column=Column(String(128), nullable=True))
    agent_backend_config: dict[str, Any] | None = Field(default=None, sa_column=Column(JSONB, nullable=True))
    # TASK-2077: command slot; NULL/'' = mansion (agent_bridge.houses).
    house: str | None = Field(default=None, sa_column=Column(String(32), nullable=True))
    # TASK-2080: keep the house through /new and the idle janitor.
    house_pinned: bool = Field(
        default=False, sa_column=Column(Boolean, nullable=False, server_default=text("false"))
    )
    # TASK-3327: how POST /v1/bots was reached ('app' = the owner's UI, 'bot' =
    # an agent's signed turn, 'api' = any other caller). Set once on create;
    # NULL for older rows and other creators. Drives the plain-delete purge.
    created_via: str | None = Field(default=None, sa_column=Column(String(16), nullable=True))
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        sa_column=Column(DateTime(timezone=True), nullable=False),
    )
    updated_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        sa_column=Column(DateTime(timezone=True), nullable=False),
    )


@dataclass(frozen=True)
class ProfileRuntime:
    """The profile fields that pick where a bot's turns run.

    ``bot_type`` and ``agent_backend`` pick the runtime (what the system gates
    hold, see :meth:`backend`); ``endpoint_id`` picks the model route, and so the
    credential, the route gate checks (TASK-1302 A1′).
    """

    bot_type: str | None
    agent_backend: str | None
    endpoint_id: int | None = None
    #: The quota-fallback route (TASK-2836); the route gate checks it too.
    secondary_endpoint_id: int | None = None

    @classmethod
    def of(cls, row: BotProfile) -> "ProfileRuntime":
        return cls(row.bot_type, row.agent_backend, row.endpoint_id,
                   getattr(row, "secondary_endpoint_id", None))

    def backend(self) -> tuple[str | None, str | None]:
        """The runtime alone, ``(bot_type, agent_backend)``."""
        return (self.bot_type, self.agent_backend)


class ProfileWriteGuard(Protocol):
    """Service-side admission hook for :meth:`BotProfileStore.upsert` (TASK-1233 S3).

    ``lock`` runs first in the write's transaction, before the row is read;
    ``check`` runs on the flushed row before commit (``previous`` is None for
    a create) and refuses by raising, which rolls the write back. The store
    stays free of service imports; the guard owns the policy.
    """

    def lock(self, conn: Any, slug: str) -> None: ...

    def check(self, conn: Any, previous: ProfileRuntime | None, row: BotProfile) -> None: ...


class BotAlreadyExists(ValueError):
    """A create-only write lost the per-bot lock to an existing profile."""


class BotProfileNotFound(ValueError):
    """An update-only write found no profile under the per-bot lock."""


class BotProfileStore:
    """DB access for bot personality profiles."""

    _schema_guard = SchemaBootstrapGuard()

    def __init__(self, config: Config):
        self.config = config
        self.engine = None
        # Why a configured DB left ``engine`` None, for callers that must
        # report it rather than read it as an empty table (TASK-1819).
        self.init_error: str | None = None
        if not has_database_credentials(config):
            return

        try:
            from .utils.db import get_shared_engine
            self.engine = get_shared_engine(config)  # TASK-202: shared pool
            if self.engine is None:
                self.init_error = "bot profiles DB URL unavailable"
                return
            self._ensure_tables_exist()
        except Exception as e:
            self.engine = None
            self.init_error = f"bot profiles DB unavailable: {e}"
            logger.warning("Bot profiles DB unavailable: %s", e)

    def _ensure_tables_exist(self) -> None:
        if self.engine is None:
            return
        def bootstrap(conn) -> None:
            from .bot_tags import catalog as tag_catalog
            # Before any DDL: the one-shot tag migration runs only in the
            # transaction that creates bot_profile_tags in this schema.
            tags_existed = tag_catalog.owned(conn, tag_catalog.ASSIGNMENT_TABLE)
            SQLModel.metadata.create_all(bind=conn, tables=[BotProfile.__table__])
            self._migrate_add_columns(conn)
            # After create_all, so an empty schema passes; a bot_profiles seen
            # only through a later search_path entry refuses here (TASK-1329).
            tag_catalog.require_owned(conn, "bot_profiles")
            tag_catalog.ensure_schema(conn)
            tag_catalog.seed(conn)
            tag_catalog.backfill_starter_grants(conn)
            from .house_retirement import ensure_schema as ensure_house_retirements
            ensure_house_retirements(conn)
            if not tags_existed:
                from .seeding.bot_presets import GENERATED_CATALOG

                if not GENERATED_CATALOG.is_file():
                    tag_catalog.seed_starter_roles(conn)
                migrated = tag_catalog.migrate_legacy_flag(conn)
                # WARNING, not INFO: this first bootstrap usually runs at module
                # import, before service logging is configured, and only the
                # lastResort handler (WARNING and up) prints then (TASK-1361).
                logger.warning("Bot tags: migrated %d legacy private assignments", migrated)
            from .bot_session_state import BotSessionState
            BotSessionState.ensure_schema(conn)
            from . import bot_profile_changes
            bot_profile_changes.ensure_schema(conn)
            from . import bot_slug_aliases
            bot_slug_aliases.ensure_schema(conn)
            from .memory.ownership_migration import ensure_activation_schema
            ensure_activation_schema(conn)

        self._schema_guard.run(self.engine, "bot-profile-store", bootstrap)

    def _migrate_add_columns(self, conn) -> None:
        """Add columns introduced after initial schema creation."""
        migrations = [
            "ALTER TABLE bot_profiles ADD COLUMN IF NOT EXISTS color VARCHAR(64)",
            "ALTER TABLE bot_profiles ADD COLUMN IF NOT EXISTS cli_color VARCHAR(64)",
            "ALTER TABLE bot_profiles ADD COLUMN IF NOT EXISTS bot_type VARCHAR(32)",
            "ALTER TABLE bot_profiles ADD COLUMN IF NOT EXISTS agent_backend VARCHAR(128)",
            "ALTER TABLE bot_profiles ADD COLUMN IF NOT EXISTS agent_backend_config JSONB",
            "ALTER TABLE bot_profiles ADD COLUMN IF NOT EXISTS tts_mode BOOLEAN NOT NULL DEFAULT FALSE",
            "ALTER TABLE bot_profiles ADD COLUMN IF NOT EXISTS include_summaries BOOLEAN NOT NULL DEFAULT TRUE",
            "ALTER TABLE bot_profiles ADD COLUMN IF NOT EXISTS include_in_global_search BOOLEAN NOT NULL DEFAULT TRUE",
            "ALTER TABLE bot_profiles ADD COLUMN IF NOT EXISTS default_voice VARCHAR(128)",
            "ALTER TABLE bot_profiles ADD COLUMN IF NOT EXISTS avatar VARCHAR(512)",
            "ALTER TABLE bot_profiles ADD COLUMN IF NOT EXISTS avatar_render TEXT",
            "ALTER TABLE bot_profiles ADD COLUMN IF NOT EXISTS prompt_override_id INTEGER",
            "ALTER TABLE bot_profiles ADD COLUMN IF NOT EXISTS house VARCHAR(32)",
            "ALTER TABLE bot_profiles ADD COLUMN IF NOT EXISTS house_pinned BOOLEAN NOT NULL DEFAULT FALSE",
            "ALTER TABLE bot_profiles ADD COLUMN IF NOT EXISTS secondary_endpoint_id BIGINT",
            "ALTER TABLE bot_profiles ADD COLUMN IF NOT EXISTS created_via VARCHAR(16)",
        ]
        for stmt in migrations:
            conn.execute(text(stmt))

    def get(self, slug: str) -> BotProfile | None:
        if self.engine is None:
            return None
        normalized_slug = (slug or "").strip().lower()
        if not normalized_slug:
            return None
        with Session(self.engine) as session:
            return session.exec(
                select(BotProfile).where(BotProfile.slug == normalized_slug)
            ).first()

    def list_all(self) -> list[BotProfile]:
        if self.engine is None:
            return []
        with Session(self.engine) as session:
            return list(session.exec(select(BotProfile).order_by(BotProfile.slug)).all())

    def upsert(self, profile: BotProfile | dict[str, Any], *,
               guard: ProfileWriteGuard | None = None,
               session: Session | None = None, create_only: bool = False,
               require_existing: bool = False,
               before_create: Callable[[Any], None] | None = None) -> BotProfile:
        """Write under the bot lock; a borrowed session defers commit.

        Check creation/update preconditions under the lock, not a stale probe.
        """
        if self.engine is None:
            raise RuntimeError("Bot profiles DB unavailable")

        if isinstance(profile, BotProfile):
            payload = profile.model_dump()
        else:
            payload = dict(profile)

        slug = str(payload.get("slug", "")).strip().lower()
        if not slug:
            raise ValueError("Bot profile slug is required")
        from .bot_identities import RESERVED_JOB_BOT_IDS
        if slug in RESERVED_JOB_BOT_IDS:
            raise ValueError(f"Bot slug {slug!r} is reserved for system actions")
        from . import bot_profile_changes as profile_changes
        from .bot_tags.catalog import lock_bot, profile_tag_write
        from .bot_tags.vocabulary import API_ASSIGNER

        borrowed = session is not None
        with (nullcontext(session) if borrowed else Session(self.engine)) as session:
            # Creation uses HTTP create/purge's storage -> tag lock order.
            # Existing updates keep their established house/tag lock order.
            creating = session.exec(select(BotProfile.slug).where(BotProfile.slug == slug)).first() is None
            if creating:
                from .utils.bot_partition import lock_bot_storage, sanitize_table_name
                lock_bot_storage(session.connection(), sanitize_table_name(slug))
            if "house" in payload:
                # Every house assignment writer serializes here first (TASK-2118),
                # so a manual PATCH can't interleave with a self-move's check.
                from .house_tenancy import lock_house_assignments
                lock_house_assignments(session.connection())
                from .house_retirement import assert_assignable
                assert_assignable(session.connection(), payload.get("house"), slug)
            if guard is not None:
                guard.lock(session.connection(), slug)
            # Every profile write reads the row under the bot's tag lock (the one
            # profile_tag_write takes anyway), guard or not, so the preconditions
            # below can't pass on a row another upsert is about to change.
            lock_bot(session.connection(), slug)
            row = session.exec(select(BotProfile).where(BotProfile.slug == slug)).first()
            if row is None and not creating:
                raise BotProfileNotFound(f"Bot '{slug}' was deleted during update; retry creation explicitly")
            if require_existing and row is None:
                raise BotProfileNotFound(f"Bot '{slug}' not found")
            if create_only:
                if row is not None:
                    raise BotAlreadyExists(f"Bot '{slug}' already exists")
                # Profile-only deletion can leave identity tags; never inherit them.
                existing_tags = session.connection().execute(text(
                    "SELECT EXISTS (SELECT 1 FROM bot_profile_tags WHERE bot_slug=:slug)"
                ), {"slug": slug}).scalar_one()
                if existing_tags:
                    raise BotAlreadyExists(f"Bot '{slug}' has retained tags; choose a different slug")
            from .campus_events import REASON_KEY, note_tenancy_change, tenancy_fields, version_of
            tenancy_before = tenancy_fields(row)
            # TASK-2120: stamp under the lock and past the stored one, so a
            # later commit for this bot always carries a larger location version.
            now = datetime.now(timezone.utc)
            if row is not None and row.updated_at is not None:
                stored = (row.updated_at if row.updated_at.tzinfo
                          else row.updated_at.replace(tzinfo=timezone.utc))
                now = max(now, stored + timedelta(microseconds=1))
            previous = ProfileRuntime.of(row) if row is not None else None
            previous_searchable = row.include_in_global_search if row is not None else None
            # Under the lock, before any write: a stale read refuses here (TASK-1521).
            profile_changes.check_preconditions(row, payload)
            # TASK-3185: an edit may not newly break "no model only for an
            # external+inactive bot"; checked again after the writes below.
            from .bot_tags.catalog import modelless_without_identity
            model_rule_held = row is not None and not modelless_without_identity(
                session.connection(), slug)
            before = profile_changes.snapshot(session.connection(), row)
            payload_agent_backend = payload.get("agent_backend") if "agent_backend" in payload else None
            if isinstance(payload_agent_backend, str):
                payload_agent_backend = payload_agent_backend.strip().lower() or None
            if row is None:
                if create_only and before_create is not None:
                    before_create(session.connection())
                row = BotProfile(
                    slug=slug,
                    name=str(payload.get("name") or slug.title()),
                    description=str(payload.get("description") or ""),
                    system_prompt=str(payload.get("system_prompt") or ""),
                    prompt_override_id=payload.get("prompt_override_id"),
                    requires_memory=bool(payload.get("requires_memory", True)),
                    voice_optimized=bool(payload.get("voice_optimized", False)),
                    tts_mode=bool(payload.get("tts_mode", False)),
                    include_summaries=bool(payload.get("include_summaries", True)),
                    include_in_global_search=profile_tag_write(
                        session.connection(), slug, previous=None, payload=payload),
                    uses_tools=bool(payload.get("uses_tools", False)),
                    uses_search=bool(payload.get("uses_search", False)),
                    uses_home_assistant=bool(payload.get("uses_home_assistant", False)),
                    default_model=payload.get("default_model"),
                    harness=payload.get("harness"),
                    endpoint_id=payload.get("endpoint_id"),
                    secondary_endpoint_id=payload.get("secondary_endpoint_id"),
                    color=payload.get("color"),
                    cli_color=payload.get("cli_color"),
                    avatar=payload.get("avatar"),
                    avatar_render=payload.get("avatar_render"),
                    default_voice=payload.get("default_voice"),
                    nextcloud_config=payload.get("nextcloud_config"),
                    bot_type=normalize_bot_type(payload.get("bot_type"), payload_agent_backend),
                    agent_backend=payload_agent_backend,
                    agent_backend_config=payload.get("agent_backend_config"),
                    house=payload.get("house") or None,
                    house_pinned=bool(payload.get("house_pinned", False)
                                      and payload.get("house")),
                    created_via=payload.get(profile_changes.CREATED_VIA) or None,
                    created_at=now,
                    updated_at=now,
                )
            else:
                row.name = str(payload.get("name", row.name) or row.name)
                row.description = str(payload.get("description", row.description) or "")
                row.system_prompt = str(payload.get("system_prompt", row.system_prompt) or row.system_prompt)
                if "prompt_override_id" in payload:
                    row.prompt_override_id = payload.get("prompt_override_id")
                row.requires_memory = bool(payload.get("requires_memory", row.requires_memory))
                row.voice_optimized = bool(payload.get("voice_optimized", row.voice_optimized))
                row.tts_mode = bool(payload.get("tts_mode", row.tts_mode))
                row.include_summaries = bool(payload.get("include_summaries", row.include_summaries))
                # The legacy flag mirrors ``not private``; a ``tags`` replace or the
                # flag's translation commits with it here (BOT_TAGS.md §4.1).
                row.include_in_global_search = profile_tag_write(
                    session.connection(), slug, previous=row.include_in_global_search,
                    payload=payload)
                row.uses_tools = bool(payload.get("uses_tools", row.uses_tools))
                row.uses_search = bool(payload.get("uses_search", row.uses_search))
                row.uses_home_assistant = bool(payload.get("uses_home_assistant", row.uses_home_assistant))
                if payload.get("default_model") is not None:
                    row.default_model = payload["default_model"]
                if "harness" in payload:
                    row.harness = payload.get("harness")
                if "endpoint_id" in payload:
                    row.endpoint_id = payload.get("endpoint_id")
                if "secondary_endpoint_id" in payload:
                    row.secondary_endpoint_id = payload.get("secondary_endpoint_id")
                # A named color: null clears it, so a rollback can restore "no
                # color" (TASK-1521); callers that leave color out keep it.
                if "color" in payload:
                    row.color = payload.get("color")
                if "cli_color" in payload:
                    row.cli_color = payload.get("cli_color")
                if "avatar" in payload:
                    row.avatar = payload.get("avatar")
                if "avatar_render" in payload:
                    row.avatar_render = payload.get("avatar_render")
                if "default_voice" in payload:
                    row.default_voice = payload.get("default_voice")
                if payload.get("nextcloud_config") is not None:
                    row.nextcloud_config = payload["nextcloud_config"]
                if "agent_backend" in payload:
                    row.agent_backend = payload_agent_backend
                    if payload_agent_backend is None and "agent_backend_config" not in payload:
                        row.agent_backend_config = {}
                if "agent_backend_config" in payload:
                    row.agent_backend_config = payload["agent_backend_config"]
                if "house" in payload:
                    row.house = payload.get("house") or None
                if "house_pinned" in payload:
                    row.house_pinned = bool(payload.get("house_pinned"))
                if not row.house:
                    # A pin belongs to a tenancy; leaving the house drops it.
                    row.house_pinned = False
                if "bot_type" in payload or "agent_backend" in payload or not row.bot_type:
                    # Derive bot_type from a SINGLE source of truth so the two
                    # fields can never drift (TASK-516):
                    #   - explicit bot_type in payload wins (caller intent),
                    #   - else if agent_backend was explicitly set/cleared,
                    #     derive from the NEW backend ALONE. Feeding the stale
                    #     row.bot_type back in made normalize_bot_type sticky
                    #     toward "agent", so clearing the backend (agent→chat)
                    #     left the row as agent-typed with no backend — an
                    #     invalid state that then 400s every later edit.
                    #   - else backfill from the existing row.
                    if "bot_type" in payload:
                        derived_type = payload.get("bot_type")
                    elif "agent_backend" in payload:
                        derived_type = None
                    else:
                        derived_type = row.bot_type
                    row.bot_type = normalize_bot_type(derived_type, row.agent_backend)
                row.updated_at = now

            # Single-source-of-truth invariant: a bot is an agent iff it has a
            # backend. Refuse to persist an agent-typed row with no backend so
            # the drift that stranded a chat bot (TASK-516) can never land, no matter
            # which caller (route, CLI, seed, migration) reaches this store.
            if row.bot_type == "agent" and not row.agent_backend:
                # Message follows the DB-trigger convention ("bot <slug>: ...")
                # so routes/settings._humanize_bot_constraint_error lifts it
                # into a clean 400. Keep the "bot_type=" token — it's the marker
                # that humanizer matches on.
                raise ValueError(
                    f"bot {slug}: agent_backend is required when bot_type=agent "
                    "(a bot is an agent only if it has a backend)"
                )

            session.add(row)
            session.flush()
            if (model_rule_held
                    and modelless_without_identity(session.connection(), slug)):
                # Under lock_bot, after this save's tag write (TASK-3185): an edit
                # can't clear a model or drop the tags that let a bot have none
                # unless it stays external+inactive. The route gate covers
                # creates; "bot <slug>:" lifts to a 400.
                raise ValueError(f"bot {slug}: a model is required unless the bot is "
                                 "tagged external and inactive")
            if previous is None:
                from .memory.ownership_migration import mark_new_bot
                mark_new_bot(session.connection(), slug)
            if guard is not None:
                guard.check(session.connection(), previous, row)
            profile_changes.record_change(
                session.connection(), slug, before, profile_changes.snapshot(session.connection(), row),
                payload, default_by=API_ASSIGNER)
            if previous is not None and before.get("prompt_override_id") != row.prompt_override_id:
                # TASK-2733: one marker at the switch point of each open chat.
                from .persona_markers import append_persona_markers
                append_persona_markers(
                    session.connection(), bot_id=slug,
                    before_id=before.get("prompt_override_id"), after_id=row.prompt_override_id)
            if previous is None or previous_searchable != row.include_in_global_search:
                from .bot_policy_events import policy_changed
                policy_changed(session.connection())
            # TASK-2120: the Campus location event is sent when this commits.
            note_tenancy_change(session, slug, tenancy_before, tenancy_fields(row),
                                payload.get(REASON_KEY), version_of(row))
            if not borrowed:
                session.commit()
                session.refresh(row)
            return row

    def delete(self, slug: str, *, drop_privacy_tags: bool = False) -> bool:
        """Delete the profile and its tag assignments (TASK-2044).

        ``private``/``no_global_search`` stay unless ``drop_privacy_tags``: the
        bot's retained messages and partitions are protected by them once the
        profile is gone (orphan cleanup reads ``private``; a re-created slug
        comes back private). Pass it only after the bot's data was purged.
        """
        if self.engine is None:
            raise RuntimeError("Bot profiles DB unavailable")
        normalized_slug = (slug or "").strip().lower()
        if not normalized_slug:
            return False
        from . import bot_profile_changes as profile_changes
        from .bot_tags.catalog import lock_bot
        from .bot_tags.vocabulary import LEGACY_PRIVATE_TAGS
        with Session(self.engine) as session:
            conn = session.connection()
            lock_bot(conn, normalized_slug)  # same order as upsert: tag lock, then row
            row = session.exec(
                select(BotProfile).where(BotProfile.slug == normalized_slug)
            ).first()
            if not row:
                return False
            from . import bot_slug_aliases
            retired = bot_slug_aliases.aliases_for(session.connection(), row.slug)
            if retired:
                raise bot_slug_aliases.BotHasAliases(row.slug, retired)
            keep = [] if drop_privacy_tags else [str(t) for t in LEGACY_PRIVATE_TAGS]
            tags_before = sorted(conn.execute(text(
                "SELECT tag_slug FROM bot_profile_tags WHERE bot_slug = :bot"
            ), {"bot": row.slug}).scalars())
            conn.execute(text("""
                DELETE FROM bot_profile_tags
                WHERE bot_slug = :bot AND NOT (tag_slug = ANY(CAST(:keep AS text[])))
            """), {"bot": row.slug, "keep": keep})
            profile_changes.record_change(
                conn, row.slug, {profile_changes.TAGS: tags_before},
                {profile_changes.TAGS: [t for t in tags_before if t in keep]},
                {profile_changes.CHANGE_NOTE: "profile deleted"}, "profile-delete")
            session.delete(row)
            from .bot_policy_events import policy_changed
            policy_changed(session.connection())
            session.commit()
            return True

    def seed_from_yaml(self, bots_dict: dict[str, Any]) -> int:
        """Inactive: nothing calls this (pinned by test_route_eligibility).

        It writes ``endpoint_id`` through an unguarded :meth:`upsert`, so it
        bypasses the bot-save route gate (TASK-1302 A1′). Reactivating it means
        passing the route save's ``guard=`` first.
        """
        if self.engine is None:
            raise RuntimeError("Bot profiles DB unavailable")
        if not isinstance(bots_dict, dict):
            return 0

        seeded = 0
        for slug, bot_data in bots_dict.items():
            if not isinstance(bot_data, dict):
                continue
            payload = {
                "slug": slug,
                "name": bot_data.get("name", str(slug).title()),
                "description": bot_data.get("description", ""),
                "system_prompt": bot_data.get("system_prompt", ""),
                "requires_memory": bot_data.get("requires_memory", True),
                "voice_optimized": bot_data.get("voice_optimized", False),
                "tts_mode": bot_data.get("tts_mode", False),
                "include_summaries": bot_data.get("include_summaries", True),
                "include_in_global_search": bot_data.get("include_in_global_search", True),
                "uses_tools": bot_data.get("uses_tools", False),
                "uses_search": bot_data.get("uses_search", False),
                "uses_home_assistant": bot_data.get("uses_home_assistant", False),
                "default_model": bot_data.get("default_model"),
                "harness": bot_data.get("harness"),
                "endpoint_id": bot_data.get("endpoint_id"),
                "nextcloud_config": bot_data.get("nextcloud"),
                "bot_type": normalize_bot_type(
                    bot_data.get("bot_type"),
                    bot_data.get("agent_backend"),
                ),
                "agent_backend": bot_data.get("agent_backend"),
                "agent_backend_config": bot_data.get("agent_backend_config"),
            }
            self.upsert(payload)
            seeded += 1
        return seeded


def purge_bot_data(config: Config, slug: str) -> dict[str, Any]:
    """Purge exact-bot conversation/configuration data, with or without a profile.

    Delete partition rows, sessions, bot-typed entity data and bot-owned jobs.
    Preserve bot_profiles itself, cross-bot delivery receipts, completed session
    outbox history, profile-change audit and runs owned by shared/other jobs.
    A retained job-run status is historical metadata, not proof of cancellation.
    Shared content-addressed blobs are not exclusively owned by this bot.

    Unconfirmed internal primitive: HTTP routes use bot_purge_execute, which
    requires a fresh preview digest and the protected/active guards.
    """
    from sqlalchemy import create_engine as _create_engine

    normalized = (slug or "").strip().lower()
    if not normalized:
        return {"error": "Invalid slug"}
    if not has_database_credentials(config):
        return {"error": "No database credentials configured"}

    host = getattr(config, "POSTGRES_HOST", "localhost")
    port = int(getattr(config, "POSTGRES_PORT", 5432))
    user = getattr(config, "POSTGRES_USER", "llm_bawt")
    password = getattr(config, "POSTGRES_PASSWORD", "")
    database = getattr(config, "POSTGRES_DATABASE", "llm_bawt")
    from urllib.parse import quote_plus as _qp
    url = f"postgresql+psycopg2://{_qp(user)}:{_qp(password)}@{host}:{port}/{database}"
    engine = _create_engine(url, echo=False)

    result: dict[str, Any] = {"slug": normalized, "dropped_tables": [], "deleted_rows": {}}

    try:
        with engine.connect() as conn:
            from .prompt_purge import PromptPurgeGuard
            prompt_purge = PromptPurgeGuard(conn)
            prompt_purge.guard({normalized})
            from .bot_purge_execute import delete_scoped_rows
            result["deleted_rows"].update(delete_scoped_rows(conn, normalized, prompt_purge))
            conn.commit()
    finally:
        engine.dispose()

    from .bot_purge_execute import evict_partition_caches
    evict_partition_caches(normalized)

    return result


def purge_orphaned_shared_rows(config: Config, dry_run: bool = False) -> dict[str, Any]:
    """Separate shared-row purge; never called by the partition cleanup route.

    Shared-row deletion requires its own review and authorization.
    """
    from sqlalchemy import text as _text
    from .bot_identities import RESERVED_JOB_BOT_IDS
    from .orphan_partitions import read_protected_slugs
    from .utils.db import get_shared_engine

    if not has_database_credentials(config):
        return {"error": "No database credentials configured"}

    engine = get_shared_engine(config)

    result: dict[str, Any] = {
        "dry_run": dry_run,
        "orphaned_bot_ids": [],
        "dropped_tables": [],
        "deleted_rows": {},
    }

    with engine.connect() as conn:
        if not dry_run:
            # Fence profile and tag writes from the known-slug read through the
            # DELETEs' commit; a conflict raises and nothing is deleted.
            conn.execute(_text(
                "LOCK TABLE bot_profiles, bot_profile_tags IN SHARE MODE NOWAIT"))
        # Known slugs from bot_profiles, plus reserved and private identities
        # (a private assignment outlives its profile, BOT_TAGS.md §6).
        rows = conn.execute(_text("SELECT slug FROM bot_profiles")).fetchall()
        known_slugs: set[str] = {r[0].strip().lower() for r in rows}
        known_slugs |= RESERVED_JOB_BOT_IDS | read_protected_slugs(conn)

        # --- Shared tables only ---
        table_rows = conn.execute(
            _text(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema='public' AND table_type='BASE TABLE'"
            )
        ).fetchall()
        all_tables = {r[0] for r in table_rows}
        from .prompt_purge import PromptPurgeGuard
        prompt_purge = PromptPurgeGuard(conn, all_tables)
        if not dry_run:
            # Guard shared-row deletion and stabilize affected producers before
            # discovering orphan identities.
            prompt_purge.guard(set())
            candidates = set()
            for table, column in (("scheduled_jobs", "bot_id"),
                                  ("inter_bot_deliveries", "target_bot_id")):
                if table in all_tables:
                    candidates.update(row[0] for row in conn.execute(
                        _text(f"SELECT DISTINCT {column} FROM {table}")
                    ) if row[0] and row[0] != "*" and row[0].strip().lower() not in known_slugs)
            prompt_purge.guard(candidates)

        # No partition or legacy-shard DDL belongs in shared-row purge.
        # Partition cleanup has its own bounds-based planner and executor.
        # --- Shared tables ---
        def _find_orphan_ids(table: str, id_col: str, extra_where: str = "") -> set[str]:
            where = f"WHERE {extra_where}" if extra_where else ""
            q = f"SELECT DISTINCT {id_col} FROM {table} {where}"
            rs = conn.execute(_text(q)).fetchall()
            return {r[0] for r in rs if r[0] and r[0].strip().lower() not in known_slugs}

        def _delete_orphans(table: str, id_col: str, ids: set[str], extra_where: str = "") -> int:
            if not ids:
                return 0
            and_clause = f" AND {extra_where}" if extra_where else ""
            total = 0
            for oid in ids:
                r = conn.execute(
                    _text(f"DELETE FROM {table} WHERE {id_col}=:v{and_clause}"),
                    {"v": oid},
                )
                total += r.rowcount
            return total

        # Accumulate all orphaned bot IDs across shared tables
        orphan_ids: set[str] = set()

        for table, id_col, extra in [
            ("turn_logs", "bot_id", ""),
            ("tool_call_records", "bot_id", ""),
            ("scheduled_jobs", "bot_id", "bot_id != '*'"),
            ("entity_profiles", "entity_id", "entity_type::text = 'bot'"),
            ("entity_profile_attributes", "entity_id", "entity_type::text = 'bot'"),
            ("prompt_templates", "scope_id", "scope_type='bot'"),
            ("prompt_template_versions", "scope_id", "scope_type='bot'"),
        ]:
            if table not in all_tables:
                continue
            orphans = _find_orphan_ids(table, id_col, extra)
            orphan_ids |= orphans
            if not dry_run and orphans:
                if table == "scheduled_jobs":
                    for oid in orphans:
                        for child, count in prompt_purge.delete_jobs(oid).items():
                            result["deleted_rows"][child] = result["deleted_rows"].get(child, 0) + count
                    continue
                cnt = _delete_orphans(table, id_col, orphans, extra)
                result["deleted_rows"][table] = result["deleted_rows"].get(table, 0) + cnt
            elif dry_run:
                result["deleted_rows"][table] = len(orphans)

        # runtime_settings uses scope_id not bot_id
        if "runtime_settings" in all_tables:
            rs = conn.execute(
                _text("SELECT DISTINCT scope_id FROM runtime_settings WHERE scope_type='bot'")
            ).fetchall()
            orphan_rs = {r[0] for r in rs if r[0] and r[0].strip().lower() not in known_slugs}
            orphan_ids |= orphan_rs
            if not dry_run and orphan_rs:
                cnt = _delete_orphans("runtime_settings", "scope_id", orphan_rs, "scope_type='bot'")
                result["deleted_rows"]["runtime_settings"] = cnt
            elif dry_run:
                result["deleted_rows"]["runtime_settings"] = len(orphan_rs)

        result["orphaned_bot_ids"] = sorted(orphan_ids)

        if not dry_run:
            conn.commit()

    return result


def cleanup_orphaned_bot_data(config: Config, dry_run: bool = True,
                              manifest_digest: str | None = None) -> dict[str, Any]:
    """Preview or execute only orphan partitions; never purge shared rows."""
    from .orphan_partitions import OrphanPartitionPlanner, PartitionManifestExecutor
    from .utils.db import get_shared_engine
    from .utils.paths import resolve_log_dir

    if not has_database_credentials(config):
        return {"error": "No database credentials configured"}
    engine = get_shared_engine(config)
    plan = OrphanPartitionPlanner(engine).plan()
    manifest = plan.manifest()
    if dry_run:
        return {"dry_run": True, "manifest": manifest}
    if not manifest_digest or manifest_digest != plan.content_digest:
        raise ValueError("Manifest digest mismatch; preview again")
    # One exclusive journal per digest. Never automatically replay a partial run.
    journal = resolve_log_dir() / "orphan-partitions" / f"{plan.content_digest}.jsonl"
    outcomes = PartitionManifestExecutor(engine).execute(
        plan, manifest_digest, journal_path=journal,
    )
    return {"dry_run": False, "manifest": manifest, "outcomes": outcomes,
            "status": "completed", "committed_count": len(outcomes),
            "journal_incomplete": False, "journal_error": None,
            "journal": str(journal) if outcomes else None}


class RuntimeSettingsStore:
    """Low-level DB access for runtime settings."""

    _schema_guard = SchemaBootstrapGuard()

    def __init__(self, config: Config):
        self.config = config
        self.engine = None
        if not has_database_credentials(config):
            return

        try:
            from .utils.db import get_shared_engine
            self.engine = get_shared_engine(config)  # TASK-202: shared pool
            if self.engine is None:
                return
            self._ensure_tables_exist()
        except Exception as e:
            self.engine = None
            logger.warning("Runtime settings DB unavailable: %s", e)

    def _ensure_tables_exist(self) -> None:
        if self.engine is None:
            return
        def bootstrap(conn) -> None:
            SQLModel.metadata.create_all(
                bind=conn,
                tables=[RuntimeSetting.__table__, BotProfile.__table__],
            )
            conn.execute(
                text(
                    """
                    CREATE UNIQUE INDEX IF NOT EXISTS idx_runtime_settings_scope_key
                    ON runtime_settings (scope_type, scope_id, key)
                    """
                )
            )

        self._schema_guard.run(self.engine, "runtime-settings-store", bootstrap)

    def get_scope_settings(self, scope_type: str, scope_id: str) -> dict[str, Any]:
        """Return all settings for a scope."""
        if self.engine is None:
            return {}
        with Session(self.engine) as session:
            rows = session.exec(
                select(RuntimeSetting).where(
                    RuntimeSetting.scope_type == scope_type,
                    RuntimeSetting.scope_id == scope_id,
                )
            ).all()
        out: dict[str, Any] = {}
        for row in rows:
            try:
                out[row.key] = json.loads(row.value_json)
            except Exception:
                logger.warning(
                    "Invalid runtime setting JSON for %s/%s key=%s",
                    scope_type,
                    scope_id,
                    row.key,
                )
        return out

    def get_raw_value_json(self, scope_type: str, scope_id: str, key: str) -> str | None:
        """The stored JSON text, or None only when the row is absent.

        Unlike ``get_value`` this never hides a failure: no engine raises,
        database errors propagate, and undecodable text is returned as-is for
        the caller to judge. For fail-closed readers (TASK-2590).
        """
        if self.engine is None:
            raise RuntimeError("Runtime settings DB unavailable")
        with Session(self.engine) as session:
            row = session.exec(
                select(RuntimeSetting).where(
                    RuntimeSetting.scope_type == scope_type,
                    RuntimeSetting.scope_id == scope_id,
                    RuntimeSetting.key == key,
                )
            ).first()
        return None if row is None else row.value_json

    def get_value(self, scope_type: str, scope_id: str, key: str) -> Any | None:
        """Return one setting's decoded value, or None when absent or invalid."""
        if self.engine is None:
            return None
        with Session(self.engine) as session:
            row = session.exec(
                select(RuntimeSetting).where(
                    RuntimeSetting.scope_type == scope_type,
                    RuntimeSetting.scope_id == scope_id,
                    RuntimeSetting.key == key,
                )
            ).first()
        if row is None:
            return None
        try:
            return json.loads(row.value_json)
        except Exception:
            logger.warning(
                "Invalid runtime setting JSON for %s/%s key=%s",
                scope_type,
                scope_id,
                key,
            )
            return None

    def set_value(self, scope_type: str, scope_id: str, key: str, value: Any) -> None:
        """Upsert setting value."""
        self.set_values([(scope_type, scope_id, key, value)])

    def set_values(self, writes: list[tuple[str, str, str, Any]]) -> None:
        """Upsert several settings in one transaction: all are stored or none (TASK-2204)."""
        if self.engine is None:
            raise RuntimeError("Runtime settings DB unavailable")
        encoded = [
            (scope_type, scope_id, key, json.dumps(value, ensure_ascii=False))
            for scope_type, scope_id, key, value in writes
        ]
        def _existing(session: Session, scope_type: str, scope_id: str, key: str):
            return session.exec(
                select(RuntimeSetting).where(
                    RuntimeSetting.scope_type == scope_type,
                    RuntimeSetting.scope_id == scope_id,
                    RuntimeSetting.key == key,
                )
            ).first()

        # pysqlite cannot nest a savepoint in its implicit transaction (the
        # release commits earlier rows), and SQLite here is single-writer test
        # storage, so the conflict guard is PostgreSQL-only.
        guard_conflicts = self.engine.dialect.name == "postgresql"
        with Session(self.engine) as session:
            for scope_type, scope_id, key, value_json in encoded:
                row = _existing(session, scope_type, scope_id, key)
                if row is None and not guard_conflicts:
                    row = RuntimeSetting(scope_type=scope_type, scope_id=scope_id, key=key)
                elif row is None:
                    # Another writer (installer seed, second tab) can insert
                    # the same key between our read and insert. Insert inside
                    # a savepoint so a unique-key conflict rolls back only this
                    # attempt; then update the row that won (TASK-2661).
                    try:
                        with session.begin_nested():
                            session.add(RuntimeSetting(
                                scope_type=scope_type,
                                scope_id=scope_id,
                                key=key,
                                value_json=value_json,
                            ))
                        continue
                    except IntegrityError:
                        row = _existing(session, scope_type, scope_id, key)
                        if row is None:
                            raise
                row.value_json = value_json
                row.updated_at = datetime.now(timezone.utc)
                session.add(row)
                # Flush per item so a repeated key in one batch updates the
                # row just added instead of inserting a duplicate.
                session.flush()
            session.commit()

    def set_value_if_unset(self, scope_type: str, scope_id: str, key: str, value: Any) -> Any:
        """Store ``value`` only while the setting is missing or empty; return the value that holds.

        A default chosen from a slow lookup must not overwrite a choice another
        writer saved meanwhile (TASK-3161), so the check and write share one
        transaction, with the row locked on PostgreSQL.
        """
        if self.engine is None:
            raise RuntimeError("Runtime settings DB unavailable")
        value_json = json.dumps(value, ensure_ascii=False)
        query = select(RuntimeSetting).where(
            RuntimeSetting.scope_type == scope_type,
            RuntimeSetting.scope_id == scope_id,
            RuntimeSetting.key == key,
        )
        if self.engine.dialect.name == "postgresql":
            query = query.with_for_update()
        with Session(self.engine) as session:
            row = session.exec(query).first()
            if row is not None:
                try:
                    current = json.loads(row.value_json) if row.value_json else None
                except ValueError:
                    current = row.value_json
                if current not in (None, ""):
                    return current
                row.value_json = value_json
                row.updated_at = datetime.now(timezone.utc)
                session.add(row)
                session.commit()
                return value
            try:
                session.add(RuntimeSetting(scope_type=scope_type, scope_id=scope_id, key=key, value_json=value_json))
                session.commit()
            except IntegrityError:
                # Another writer inserted it first; theirs holds.
                session.rollback()
                return self.get_value(scope_type, scope_id, key)
            return value

    def delete_value(self, scope_type: str, scope_id: str, key: str) -> bool:
        """Delete one setting value. Returns True if deleted."""
        if self.engine is None:
            raise RuntimeError("Runtime settings DB unavailable")
        with Session(self.engine) as session:
            row = session.exec(
                select(RuntimeSetting).where(
                    RuntimeSetting.scope_type == scope_type,
                    RuntimeSetting.scope_id == scope_id,
                    RuntimeSetting.key == key,
                )
            ).first()
            if not row:
                return False
            session.delete(row)
            session.commit()
            return True


class RuntimeSettingsResolver:
    """Resolve runtime settings with layered precedence and short-lived cache."""

    def __init__(
        self,
        config: Config,
        bot: Bot | None = None,
        bot_id: str | None = None,
        cache_ttl_seconds: float = 5.0,
    ):
        self.config = config
        self.bot = bot
        self.bot_id = (bot_id or getattr(bot, "slug", "") or "").strip().lower() or None
        self.cache_ttl_seconds = max(0.0, float(cache_ttl_seconds))
        self.store = RuntimeSettingsStore(config)
        self._bot_cache: dict[str, Any] = {}
        self._global_cache: dict[str, Any] = {}
        self._cache_loaded_at: float = 0.0

    def _refresh_cache_if_needed(self) -> None:
        if self.store.engine is None:
            return
        now = time.time()
        if self._cache_loaded_at and (now - self._cache_loaded_at) < self.cache_ttl_seconds:
            return
        self._global_cache = self.store.get_scope_settings("global", "*")
        self._bot_cache = (
            self.store.get_scope_settings("bot", self.bot_id)
            if self.bot_id
            else {}
        )
        self._cache_loaded_at = now

    def stored_values(self) -> dict[str, tuple[Any, str]]:
        """``resolve_with_source`` for every stored setting that has a value."""
        self._refresh_cache_if_needed()
        found = {key: self.resolve_with_source(key) for key in {**self._global_cache, **self._bot_cache}}
        return {key: value for key, value in found.items() if value[1] != "unset"}

    def for_bot(self, bot_id: str) -> "RuntimeSettingsResolver":
        """A resolver for another bot that reuses the global settings already read."""
        self._refresh_cache_if_needed()
        other = RuntimeSettingsResolver(self.config, bot_id=bot_id, cache_ttl_seconds=self.cache_ttl_seconds)
        if self._cache_loaded_at:
            other._global_cache, other._cache_loaded_at = self._global_cache, self._cache_loaded_at
            other._bot_cache = other.store.get_scope_settings("bot", other.bot_id) if other.bot_id else {}
        return other

    def resolve(
        self,
        key: str,
        fallback: Any = None,
        request_overrides: dict[str, Any] | None = None,
    ) -> Any:
        """Resolve a setting value using precedence chain."""
        return self.resolve_with_source(
            key, fallback=fallback, request_overrides=request_overrides
        )[0]

    def resolve_with_source(
        self,
        key: str,
        fallback: Any = None,
        request_overrides: dict[str, Any] | None = None,
    ) -> tuple[Any, str]:
        """Resolve a setting AND report which layer supplied it (TASK-487).

        Returns ``(value, source)`` where source is one of:
        ``request_override`` | ``bot_override`` | ``global_override`` |
        ``code_default`` | ``unset``. Precedence matches ``resolve``; this is
        the provenance-carrying sibling the effective-config inspector reads
        through so "why is this value what it is" is answerable without
        re-deriving the precedence chain by hand.
        """
        if request_overrides and key in request_overrides:
            return request_overrides[key], "request_override"

        self._refresh_cache_if_needed()
        if self._bot_cache.get(key) is not None and not _is_global_only(key):
            return self._bot_cache[key], "bot_override"
        if self._global_cache.get(key) is not None:
            return self._global_cache[key], "global_override"

        if fallback is not None:
            return fallback, "code_default"
        return None, "unset"

def resolve_job_model(config: Config, key: str) -> str | None:
    """Resolve a background-job model alias from the GLOBAL runtime setting.

    Background-job models (history summarization, profile maintenance) are system-wide, not per-bot (TASK-522), so this resolves at
    **global scope only**: a stray bot-scoped row can never shadow the global value. Falls back to the
    key's declared ``SETTING_DEFINITIONS`` default when no global row exists.

    These keys retired the old env/config vars (SUMMARIZATION_MODEL /
    EXTRACTION_MODEL / MAINTENANCE_MODEL / PROFILE_MAINTENANCE_MODEL); call sites
    keep their cascade by chaining ``resolve_job_model(config, k) or ...``.

    Returns the alias string, or ``None`` (empty string normalized to None) so
    an unset key falls through a caller's ``or`` cascade.
    """
    from .runtime_setting_resolution import resolve_global_runtime_setting

    value = resolve_global_runtime_setting(config, key)
    if not value and key == "maintenance_model":
        # TASK-3161: an unset default job model is filled from the first bot
        # whose model background jobs can serve (API key or no auth).
        from .service.maintenance_default import ensure_default_maintenance_model
        value = ensure_default_maintenance_model(config)
    return value or None
