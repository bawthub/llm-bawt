"""Rename a bot for real: its ID follows its name, and everything it has comes along (TASK-4564).

Saving a new name (:meth:`BotProfileStore.upsert`, so every writer) calls
:func:`stage` in the same transaction. A name whose ID is taken refuses the
save, so nothing changes. Otherwise the name is saved at once and a
``bot_renames`` row waits: a turn, a queued message or a call in progress keeps
running under the ID it started with.

``service/renaming/loop.py`` calls :func:`move` when the bot is idle. It is one
transaction under the bot's own locks: every column that names the bot (found
from the live schema, like the throwaway sweep) and the profile change together,
or nothing does. BawtHub moves its own rows as the last step before the commit,
so when it can't, nothing changes here either. When BawtHub did move them and
the commit then fails, ``bawthub_slug`` says so until they are put back. The old
ID becomes an alias with ``renamed_from`` set, which ``renamed_bots`` uses to
send old links and messages to the bot.

A request that was already past its checks when the move committed can still
write a row under the old ID. :func:`settle` moves such rows over.
"""

from __future__ import annotations

import json
import logging
import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass

from sqlalchemy import bindparam, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.exc import DBAPIError, IntegrityError

from ..bot_identities import RESERVED_JOB_BOT_IDS
from ..entity_presentation import stable_entity_color
from ..message_authorship import normalize_entity_id
from ..sessions.agent_keys import KEYS_BEFORE
from ..utils.bot_partition import (
    BotSlugRefused,
    lock_bot_storage,
    require_usable_new_slug,
    sanitize_table_name,
)

log = logging.getLogger(__name__)

PENDING, MOVED, DONE, REFUSED = "pending", "moved", "done", "refused"
ALIAS_REASON = "renamed"
UNIQUE_VIOLATION = "23505"

#: Tables whose ``bot_id`` is the storage ID (``sanitize_table_name``), not the slug.
STORAGE_TABLES = ("messages", "forgotten_messages", "memory_ownership_activations")
#: Bot columns the throwaway sweep treats specially; a rename changes every row.
MORE_BOT_COLUMNS = (
    ("playground_versions", "author_bot_id"),
    ("media_assets", "private_bot_id"),
    ("media_generations", "private_bot_id"),
)
#: Columns naming a bot, a user or neither, with the column that says which.
AUTHOR_COLUMNS = {"author_entity_id": "author_entity_type", "actor_entity_id": "actor_entity_type"}
#: Audit columns holding ``bot:<slug>``.
ACTOR_COLUMNS = frozenset({"changed_by", "assigned_by"})


@dataclass(frozen=True)
class Rename:
    id: int
    old_slug: str
    new_slug: str
    status: str
    #: Where BawtHub's rows may be although the bot isn't.
    bawthub_slug: str | None = None


class NotYet(Exception):
    """The bot is busy, so it keeps its old ID for now."""


class Impossible(Exception):
    """This rename can never happen; the message says why."""


# -- saving a name -----------------------------------------------------------

def slug_after(slug: str, name: str) -> str | None:
    """The ID ``slug`` gets when its bot is called ``name``, or None when it keeps the one it has.

    One that differs only in case or punctuation is the same ID as far as storage goes.
    """
    from ..seeding.bot_presets import slug_for_name

    derived = slug_for_name(name)
    return derived if derived and sanitize_table_name(derived) != sanitize_table_name(slug) else None


def stage(conn, *, slug: str, old_name: str, new_name: str, requested_by: str) -> None:
    """Queue the ID change a new name implies, or raise :class:`BotSlugRefused`.

    Runs in the save's transaction, under the bot's lock. A second name before
    the move replaces the first; a name that fits the current ID drops it.
    """
    from ..seeding.bot_presets import slug_for_name

    if conn.dialect.name != "postgresql":
        return
    if new_name != old_name and not slug_for_name(new_name):
        if re.search("[a-z0-9]", unicodedata.normalize("NFKD", new_name).lower()):
            raise BotSlugRefused("The name was not changed: it's too short to make the bot's ID from. "
                                 "Try a longer name, like Garden Helper.", 422)
        raise BotSlugRefused("The name was not changed: a bot's ID is made from its name, so the name needs "
                             "letters from A to Z or digits.", 422)
    new_slug = slug_after(slug, new_name)
    if new_slug is None:
        conn.execute(text("UPDATE bot_renames SET status='refused', error='another name was chosen', "
                          "finished_at=now() WHERE old_slug=:slug AND status='pending'"), {"slug": slug})
        return
    require_available(conn, slug, new_slug)
    conn.execute(text("""
        INSERT INTO bot_renames (old_slug, new_slug, old_name, new_name, requested_by)
        VALUES (:slug, :new_slug, :old_name, :new_name, :by)
        ON CONFLICT (old_slug) WHERE status = 'pending' DO UPDATE
        SET new_slug = EXCLUDED.new_slug, new_name = EXCLUDED.new_name, requested_by = EXCLUDED.requested_by
    """), {"slug": slug, "new_slug": new_slug, "old_name": old_name, "new_name": new_name,
           "by": requested_by[:128]})
    from ..utils.commit_wake import notify_in_transaction
    notify_in_transaction(conn)


def require_available(conn, slug: str, new_slug: str) -> None:
    """Refuse an ID that is reserved, another bot's, or still has a former bot's data.

    The message never names the other bot, which may be private.
    """
    taken = BotSlugRefused(f"The name was not changed: another bot already uses the ID '{new_slug}'. "
                           "Choose a different name.", 409)
    if new_slug in RESERVED_JOB_BOT_IDS:
        raise taken
    storage = sanitize_table_name(new_slug)
    lock_bot_storage(conn, storage)
    try:
        require_usable_new_slug(conn, new_slug, renaming=slug)
    except BotSlugRefused as refused:
        raise taken from refused
    owner = conn.execute(text("SELECT bot_slug, renamed_from FROM bot_slug_aliases WHERE old_slug=:s"),
                         {"s": storage}).first()
    # Going back to an ID it had before is fine.
    if owner is not None and (owner.bot_slug != slug or owner.renamed_from is None):
        raise taken
    if _has_former_data(conn, new_slug, storage):
        raise BotSlugRefused(f"The name was not changed: the ID '{new_slug}' belonged to an earlier bot whose "
                             "data is still here. Choose a different name.", 409)


def _has_former_data(conn, new_slug: str, storage: str) -> bool:
    from ..bot_create_transaction import retained_identity

    if retained_identity(conn, new_slug, storage, ignore=("inter_bot_deliveries",)):
        return True
    # A message sent to a name no bot had is kept as failed; it belongs to nobody.
    return bool(conn.execute(text(
        "SELECT EXISTS (SELECT 1 FROM inter_bot_deliveries "
        "WHERE (sender_bot_id=:slug OR target_bot_id=:slug) AND status IS DISTINCT FROM 'FAILED')"),
        {"slug": new_slug}).scalar_one())


# -- reading the queue -------------------------------------------------------

def unfinished(conn) -> list[Rename]:
    """Renames still to do or to undo in BawtHub, oldest first."""
    return [Rename(*row) for row in conn.execute(text(
        "SELECT id, old_slug, new_slug, status, bawthub_slug FROM bot_renames "
        "WHERE status IN ('pending', 'moved') OR bawthub_slug IS NOT NULL ORDER BY id")).all()]


def pending_slugs(conn, slugs: list[str] | None = None) -> dict[str, str]:
    """The ID each bot is about to get, by its current one."""
    if conn.dialect.name != "postgresql":
        return {}
    return {old: new for old, new in conn.execute(text(
        "SELECT old_slug, new_slug FROM bot_renames WHERE status='pending'")).all()
        if slugs is None or old in slugs}


def finish(conn, rename_id: int) -> None:
    conn.execute(text("UPDATE bot_renames SET status='done', finished_at=now(), error=NULL WHERE id=:id"),
                 {"id": rename_id})


def set_bawthub_slug(conn, rename_id: int, slug: str | None) -> None:
    """Note where BawtHub's rows may be from here on, or that they are with the bot."""
    conn.execute(text("UPDATE bot_renames SET bawthub_slug=:slug WHERE id=:id"), {"id": rename_id, "slug": slug})


def has_moved(conn, rename_id: int) -> bool:
    """Whether the bot has its new ID; also answers for a commit whose reply was lost."""
    return conn.execute(text("SELECT status FROM bot_renames WHERE id=:id"),
                        {"id": rename_id}).scalar() in (MOVED, DONE)


def note_error(conn, rename_id: int, error: str) -> None:
    conn.execute(text("UPDATE bot_renames SET error=:error WHERE id=:id"), {"id": rename_id, "error": error[:500]})


def forget(conn, slug: str) -> list[str]:
    """Release a deleted bot's earlier IDs, on the delete's transaction. Returns them."""
    if conn.dialect.name != "postgresql":
        return []
    from .. import bot_slug_aliases

    freed = bot_slug_aliases.release_renamed(conn, slug)
    conn.execute(text("DELETE FROM bot_renames WHERE :slug IN (old_slug, new_slug) "
                      "OR old_slug = ANY(:freed) OR new_slug = ANY(:freed)"), {"slug": slug, "freed": freed})
    return freed


# -- the move ----------------------------------------------------------------

def rename_targets(conn) -> list[tuple[str, str, str, str]]:
    """``(table, column, predicate, new value)`` for every column that can name a bot.

    The parameters are ``slug``/``new_slug`` and ``storage``/``new_storage``.
    """
    from ..bot_reference_sweep import reference_targets, schema_columns

    columns = schema_columns(conn)
    targets = [(table, "bot_id", '"bot_id" = :storage', ":new_storage")
               for table in STORAGE_TABLES if table in columns]
    skip = {(table, "bot_id") for table in STORAGE_TABLES} | set(MORE_BOT_COLUMNS)
    targets += [(table, column, predicate, ":new_slug") for table, column, predicate in reference_targets(conn)
                if (table, column) not in skip]
    targets += [(table, column, f'"{column}" = :slug', ":new_slug")
                for table, column in MORE_BOT_COLUMNS if column in columns.get(table, ())]
    for table, present in sorted(columns.items()):
        for column, kind in AUTHOR_COLUMNS.items():
            if {column, kind} <= present:
                targets.append((table, column, f'"{column}" = :slug AND lower("{kind}") = \'bot\'', ":new_slug"))
        targets += [(table, column, f'"{column}" = :actor', ":new_actor")
                    for column in sorted(ACTOR_COLUMNS & present)]
    return targets


def _params(old: str, new: str) -> dict[str, str]:
    return {"slug": old, "new_slug": new, "actor": f"bot:{old}", "new_actor": f"bot:{new}",
            "storage": sanitize_table_name(old), "new_storage": sanitize_table_name(new)}


def _update(conn, target: tuple[str, str, str, str], params: dict[str, str]) -> int:
    table, column, predicate, value = target
    names = [name for name in params if f":{name}" in f"{predicate} {value}".replace(")", " ").split()]
    return conn.execute(text(f'UPDATE "{table}" SET "{column}" = {value} WHERE {predicate}'),
                        {name: params[name] for name in names}).rowcount


def _update_values(conn, params: dict[str, str]) -> None:
    """Places that hold the ID inside a value, and messages still to be delivered."""
    conn.execute(text("""
        UPDATE inter_bot_deliveries
        SET payload_json = jsonb_set(payload_json, '{bot_id}', to_jsonb(CAST(:new_slug AS TEXT)))
        WHERE target_bot_id = :new_slug AND payload_json->>'bot_id' = :slug
          AND status NOT IN ('DELIVERED', 'FAILED', 'CANCELLED')
    """), {k: params[k] for k in ("slug", "new_slug")})
    conn.execute(text("""
        UPDATE prompt_schedules SET candidate_bot_ids = (
            SELECT json_agg(CASE WHEN bot = :slug THEN CAST(:new_slug AS TEXT) ELSE bot END ORDER BY place)
            FROM json_array_elements_text(candidate_bot_ids) WITH ORDINALITY AS listed (bot, place))
        WHERE json_typeof(candidate_bot_ids) = 'array' AND CAST(candidate_bot_ids AS jsonb) ? :slug
    """), {k: params[k] for k in ("slug", "new_slug")})
    conn.execute(text("UPDATE runtime_settings SET value_json = :new WHERE key = 'default_bot' AND value_json = :old"),
                 {"old": json.dumps(params["slug"]), "new": json.dumps(params["new_slug"])})


def _start_sessions_fresh(conn, new_slug: str) -> None:
    """The bot's open conversations go on from their own messages, in a new provider session.

    An agent keeps the instructions its provider session started with, and those
    name the bot's old ID. Side chats go with their short life. The marker is the
    one a deleted transcript leaves (``release_agent_sessions``).
    """
    conn.execute(text("""
        UPDATE sessions
        SET session_metadata = (session_metadata - 'agent_session_keys' - 'agent_session_key_models'
                                - 'agent_session_key_places')
            || jsonb_build_object('agent_session_released', jsonb_build_object('at', CURRENT_TIMESTAMP),
                                  CAST(:before AS text), COALESCE(session_metadata->CAST(:before AS text), '[]'::jsonb)
                                      || COALESCE((SELECT jsonb_agg(value) FROM jsonb_each(
                                             session_metadata->'agent_session_keys')), '[]'::jsonb))
        WHERE bot_id = :new_slug AND status = 'active'
          AND session_metadata ? 'agent_session_keys' AND session_metadata->>'side_of' IS NULL
    """), {"new_slug": new_slug, "before": KEYS_BEFORE})


def move(engine, rename: Rename, last_step: Callable[[], None] = lambda: None) -> dict[str, int]:
    """Give the bot its new ID, with everything it has, in one transaction.

    ``last_step`` runs when all that is left is the commit; if it raises, nothing changed.

    Raises :class:`NotYet` while the bot has something going on. When the move
    can't ever happen the old name is put back and :class:`Impossible` raised.
    Either way nothing else changed. Returns the rows moved by ``table.column``.
    """
    from ..bot_purge_execute import (
        _RETRYABLE, SNAPSHOT_ATTEMPTS, PurgeLocked, _acquire_fences, _release_fences, evict_partition_caches,
    )
    from ..memory.postgresql import ensure_bot_partitions

    with engine.begin() as conn:
        ensure_bot_partitions(conn, rename.new_slug)
    with engine.connect() as raw:
        try:
            for slug in (rename.old_slug, rename.new_slug):
                _acquire_fences(raw, slug)
            for attempt in range(1, SNAPSHOT_ATTEMPTS + 1):
                try:
                    moved = _move_in_snapshot(raw, rename, last_step)
                    break
                except DBAPIError as exc:
                    if attempt == SNAPSHOT_ATTEMPTS or getattr(exc.orig, "pgcode", None) not in _RETRYABLE:
                        raise
        except PurgeLocked as busy:
            raise NotYet(str(busy)) from busy
        except IntegrityError as exc:
            if getattr(exc.orig, "pgcode", None) != UNIQUE_VIOLATION:
                raise
            reason = Impossible(f"the ID '{rename.new_slug}' is already in use ({exc.orig.diag.constraint_name})")
        except Impossible as exc:
            reason = exc
        else:
            reason = None
        finally:
            _release_fences(raw)
    if reason is not None:
        _refuse(engine, rename, str(reason))
        raise reason
    evict_partition_caches(rename.old_slug)
    evict_partition_caches(rename.new_slug)
    return moved


def _move_in_snapshot(raw, rename: Rename, last_step: Callable[[], None]) -> dict[str, int]:
    from ..bot_policy_events import policy_changed
    from ..bot_purge_execute import LOCK_TIMEOUT
    from ..utils.commit_wake import notify_in_transaction

    old, new = rename.old_slug, rename.new_slug
    params = _params(old, new)
    conn = raw.execution_options(isolation_level="REPEATABLE READ")
    with conn.begin():
        conn.execute(text(f"SET LOCAL lock_timeout = '{LOCK_TIMEOUT}'"))
        profile = conn.execute(text("SELECT slug FROM bot_profiles WHERE slug=:s FOR UPDATE"), {"s": old}).first()
        current = conn.execute(text("SELECT status, new_slug, requested_by FROM bot_renames WHERE id=:id FOR UPDATE"),
                               {"id": rename.id}).first()
        if current is None or current.status != PENDING or current.new_slug != new:
            raise NotYet("a newer name replaced this one")
        if profile is None:
            raise Impossible(f"the bot '{old}' no longer exists")
        # Rows of an earlier change that are still on their way would be left behind.
        if conn.execute(text("SELECT 1 FROM bot_renames WHERE id <> :id AND ((status='moved' AND new_slug=:slug) "
                             "OR (bawthub_slug IS NOT NULL AND old_slug=:slug))"), {"id": rename.id, "slug": old}).first():
            raise NotYet(f"the last ID change of {old} is still finishing")
        _require_idle(conn, old)
        try:
            require_available(conn, old, new)
        except BotSlugRefused as refused:
            raise Impossible(str(refused)) from refused
        # First: portraits and earlier aliases follow the profile by foreign key.
        conn.execute(text("DELETE FROM bot_slug_aliases WHERE old_slug=:s AND bot_slug=:bot"),
                     {"s": params["new_storage"], "bot": old})
        # A bot with no color of its own shows one worked out from its ID, so that one is kept.
        conn.execute(text("UPDATE bot_profiles SET slug=:new_slug, color=COALESCE(NULLIF(color, ''), :color), "
                          "updated_at=clock_timestamp() WHERE slug=:slug"),
                     {"slug": old, "new_slug": new, "color": stable_entity_color("bot", normalize_entity_id(old))})
        moved: dict[str, int] = {}
        for target in rename_targets(conn):
            if n := _update(conn, target, params):
                key = f"{target[0]}.{target[1]}"
                moved[key] = moved.get(key, 0) + n
        _update_values(conn, params)
        _start_sessions_fresh(conn, new)
        conn.execute(text("INSERT INTO bot_slug_aliases (old_slug, bot_slug, reason, renamed_from) "
                          "VALUES (:storage, :new_slug, :reason, :slug)"),
                     {k: params[k] for k in ("storage", "new_slug", "slug")} | {"reason": ALIAS_REASON})
        conn.execute(text("INSERT INTO bot_profile_changes (bot_slug, changed_by, change_note, changes) "
                          "VALUES (:bot, :by, 'its ID followed its new name', :changes)")
                     .bindparams(bindparam("changes", type_=JSONB)),
                     {"bot": new, "by": new_actor(current.requested_by, old, new),
                      "changes": {"slug": {"before": old, "after": new}}})
        conn.execute(text("UPDATE bot_renames SET status='moved', moved_at=now(), error=NULL, "
                          "bawthub_slug=NULL WHERE id=:id"),
                     {"id": rename.id})
        policy_changed(conn)
        notify_in_transaction(conn)
        last_step()
    return moved


def new_actor(requested_by: str, old: str, new: str) -> str:
    """Who asked, by the ID they have now (a bot can rename itself)."""
    return f"bot:{new}" if requested_by == f"bot:{old}" else requested_by


def _require_idle(conn, slug: str) -> None:
    """Nothing is running for the bot. Messages still queued for it are fine: they move with it."""
    from ..delivery.turn_gates import GateActor, gate_blocks
    from ..prompts.purge import PromptPurgeGuard

    _require_no_turn(conn, slug)
    if conn.execute(text("SELECT 1 FROM inter_bot_deliveries WHERE target_bot_id=:s "
                         "AND status NOT IN ('QUEUED', 'DELIVERED', 'FAILED', 'CANCELLED') LIMIT 1"),
                    {"s": slug}).first():
        raise NotYet(f"a message to {slug} is being delivered")
    try:
        PromptPurgeGuard(conn).guard({slug})
    except ValueError as busy:
        raise NotYet(f"a scheduled prompt of {slug} is running") from busy
    # A queue held for this bot names it in the hold itself.
    if gate_blocks(conn, slug, GateActor("delivery_claim")) is not None:
        raise NotYet(f"{slug}'s queue is on hold")


def _require_no_turn(conn, slug: str) -> None:
    from ..delivery.turn_admission import MAIN_LANE, SIDE_LANE, classify_target

    for lane in (MAIN_LANE, SIDE_LANE):
        if not classify_target(conn, slug, exclude_turn_id=None, lane=lane).idle:
            raise NotYet(f"{slug} has a turn running")


def _refuse(engine, rename: Rename, reason: str) -> None:
    """Record why, and put the old name back unless someone changed it since."""
    from ..bot_purge_execute import drop_empty_partitions

    with engine.begin() as conn:
        row = conn.execute(text(
            "UPDATE bot_renames SET status='refused', error=:why, finished_at=now() "
            "WHERE id=:id AND status='pending' RETURNING old_name, new_name"),
            {"id": rename.id, "why": reason[:500]}).first()
        if row is not None:
            conn.execute(text("UPDATE bot_profiles SET name=:old, updated_at=clock_timestamp() "
                              "WHERE slug=:slug AND name=:new"),
                         {"old": row.old_name, "new": row.new_name, "slug": rename.old_slug})
    drop_empty_partitions(engine, rename.new_slug)


def settle(engine, rename: Rename) -> int:
    """Move rows still written under the old ID by work that began before the move.

    Raises :class:`NotYet` while such a turn is open. A row the bot already has
    under its new ID (a second active chat, say) stays behind and is logged.
    """
    params = _params(rename.old_slug, rename.new_slug)
    moved = 0
    with engine.begin() as conn:
        _require_no_turn(conn, rename.old_slug)
        for target in rename_targets(conn):
            savepoint = conn.begin_nested()
            try:
                moved += _update(conn, target, params)
                savepoint.commit()
            except IntegrityError:
                savepoint.rollback()
                log.warning("Renamed bot %s: rows of %s.%s stay under %s, it already has its own",
                            rename.new_slug, target[0], target[1], rename.old_slug)
        _update_values(conn, params)
    return moved


__all__ = ["Impossible", "NotYet", "Rename", "finish", "forget", "has_moved", "move", "note_error", "pending_slugs",
           "rename_targets", "require_available", "set_bawthub_slug", "settle", "slug_after", "stage", "unfinished"]
