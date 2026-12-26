"""What a chat bot remembers about a person: the store and how it reaches a chat.

A memory is a sentence or two in the bot's own voice, held for one bot and one
person (``user_id``, lower case). The bot writes them in its nightly update
(``memory_update``) or on the spot when asked to remember something. The most
important ones are always in its prompt, one whose follow-up date has come
rides the next message, and it searches for the rest.

A retired memory (by the bot or the user) leaves the bot's head, stays listed and
can be restored; only the user can then delete it for good. A changed one keeps
its earlier wording in ``old_versions``. Chat history is never touched.
"""
from __future__ import annotations

import hashlib
import json
import re
import uuid
from datetime import UTC, date, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from sqlalchemy import text

from ..prompts.text import prompt_text
from ..utils.bot_partition import sanitize_table_name
from .read_scope import not_private_sql

TABLE = "companion_moments"
#: Fingerprints of memories deleted for good, kept until their chats have been read.
DELETED = "companion_memory_deleted"
MAX_CHARS = 500
#: Kept memories the bot can use, and those it keeps but must not bring up.
KEPT = ("active", "muted")
PROMPT_TOKENS = 1200
#: Told on purpose: important, but below a loss or a milestone.
TOLD_IMPORTANCE = 7
FOLLOW_UPS_PER_TURN = 2
#: A follow-up nobody asked about by then has passed.
FOLLOW_UP_DAYS = 14
SOURCE_LIMIT = 50
#: What a memory is about, as the page labels it. ``memory`` is one without a label.
KINDS = ("life", "promise", "style", "joke", "milestone")
#: The kinds releases before the nightly update kept.
_OLD_KINDS = dict.fromkeys(("life_event", "loss", "joy", "struggle", "disclosure"), "life")

_PANEL = ("id, user_id, what, kind, told_at, significance, follow_up_after, last_mentioned_at, status, origin,"
          " user_edited, old_versions, retired_at, retired_by, retired_why,"
          " CASE WHEN jsonb_typeof(source_message_ids) = 'array'"
          " THEN jsonb_array_length(source_message_ids) ELSE 0 END AS source_count")

_STOP = frozenset("""
the and are was for has had his her its our did any can not but who why how all she him you
about after again also been before being could didn does doing from have having here
into just like more most much only other over really said same should some still such
than that their them then there these they this those through very want were what when
where which while will with would your yours you're i'm it's that's they're
told going""".split())


def person_key(user_id: Any) -> str | None:
    """How a person is stored on memories; None when unknown."""
    return str(user_id or "").strip().lower() or None


def memory_on(config: Any, bot: Any) -> bool:
    """Whether this bot keeps memories: a chat bot, unless its Memory setting is off."""
    from ..runtime_setting_resolution import resolve_bot_runtime_setting

    return (bot is not None and bot.bot_type == "chat" and bool(bot.requires_memory)
            and resolve_bot_runtime_setting(config, bot.slug, "companion_memory") is True)


def utc_now() -> datetime:
    """Now, as this table's zoneless UTC columns hold it."""
    return datetime.now(UTC).replace(tzinfo=None)


# ------------------------------------------------------------------- likeness

def words(value: str) -> set[str]:
    """The words that say what a text is about, numbers included."""
    return {w for w in re.findall(r"[a-z0-9][a-z0-9']*", (value or "").lower())
            if w not in _STOP and (len(w) > 2 or w.isdigit())}


def alike(a: str, b: str) -> float:
    """How much of the shorter text's meaning-carrying words the other one has."""
    return _shared(words(a), words(b))


def _shared(first: set[str], second: set[str]) -> float:
    if not first or not second:
        return 0.0
    return len(first & second) / min(len(first), len(second))


# ----------------------------------------------------------------------- read

def kept(conn, bot_id: str, user_id: str | None, *, lock: bool = False) -> list[dict[str, Any]]:
    """This person's memories the bot still keeps, oldest first."""
    return [dict(r) for r in conn.execute(text(
        f"SELECT * FROM {TABLE} WHERE bot_id = :b AND user_id = :u AND status = ANY(:s)"
        f" ORDER BY told_at, id{' FOR UPDATE' if lock else ''}"),
        {"b": bot_id, "u": person_key(user_id), "s": list(KEPT)}).mappings()]


def day_told(memory: dict[str, Any], zone: str | None) -> date:
    """The day it was last true, on the person's calendar (UTC where that isn't known)."""
    return memory["told_at"].replace(tzinfo=UTC).astimezone(ZoneInfo(zone or "UTC")).date()


def always_in_mind(memories: list[dict[str, Any]], zone: str | None,
                   budget: int = PROMPT_TOKENS) -> list[tuple[str, str]]:
    """``(id, line)`` of the most important active memories that fit the budget, oldest first."""
    chosen, used = [], 0
    active = [m for m in memories if m["status"] == "active"]
    for memory in sorted(active, key=lambda m: (m["significance"], m["told_at"]), reverse=True):
        day = day_told(memory, zone)
        line = f"- {memory['what']} ({day:%B} {day.day}, {day.year})"
        cost = len(line) // 4 + 1
        if used + cost <= budget:
            used += cost
            chosen.append((memory["told_at"], memory["id"], line))
    return [(memory_id, line) for _, memory_id, line in sorted(chosen)]


def render_kept(memories: list[dict[str, Any]], zone: str | None) -> str:
    """The memories every chat starts with; empty for none."""
    lines = [line for _, line in always_in_mind(memories, zone)]
    return "\n".join([prompt_text("companion.recall_heading"), *lines]) if lines else ""


def follow_ups(memories: list[dict[str, Any]], today: date) -> list[dict[str, Any]]:
    """Active memories to ask about now: their date has come and the bot hasn't been told yet."""
    due = [m for m in memories if m["status"] == "active" and m["follow_up_after"]
           and today - timedelta(days=FOLLOW_UP_DAYS) <= m["follow_up_after"] <= today
           and m["last_mentioned_at"] is None]
    return sorted(due, key=lambda m: (-m["significance"], m["follow_up_after"]))[:FOLLOW_UPS_PER_TURN]


def mark_mentioned(conn, bot_id: str, ids: list[str]) -> None:
    """The bot was reminded of these, so it asks once."""
    conn.execute(text(f"UPDATE {TABLE} SET last_mentioned_at = :now, mention_count = mention_count + 1"
                      " WHERE bot_id = :b AND id = ANY(:ids)"), {"now": utc_now(), "b": bot_id, "ids": ids})


def search(conn, bot_id: str, user_id: str, query: str, *, zone: str | None = None, since: date | None = None,
           limit: int = 8) -> list[dict[str, Any]]:
    """Active memories sharing words with ``query``, best match first; all of them for an empty one."""
    wanted = words(query)
    found = []
    for memory in kept(conn, bot_id, user_id):
        if memory["status"] != "active" or (since and day_told(memory, zone) < since):
            continue
        held = words(memory["what"])
        hits = sum(1 for w in wanted if w in held or (len(w) >= 5 and any(h.startswith(w[:5]) for h in held)))
        if hits or not wanted:
            found.append((hits, memory["significance"], memory["told_at"], memory))
    found.sort(key=lambda f: f[:3], reverse=True)
    return [{"id": m["id"], "what": m["what"], "noted": day_told(m, zone).isoformat(),
             "importance": m["significance"],
             **({"follow_up_after": m["follow_up_after"].isoformat()} if m["follow_up_after"] else {})}
            for *_, m in found[:limit]]


# ---------------------------------------------------------------------- write

def insert(conn, bot_id: str, user_id: str, what: str, *, told_at: datetime, importance: int,
           follow_up_after: date | None, source_message_ids: list[str], origin: str,
           kind: str | None = None) -> str:
    memory_id = str(uuid.uuid4())
    conn.execute(text(f"""
        INSERT INTO {TABLE} (bot_id, id, user_id, what, told_at, significance, follow_up_after,
            source_message_ids, origin, kind)
        VALUES (:b, :id, :u, :what, :told, :importance, :follow, CAST(:sources AS jsonb), :origin, :kind)
    """), {"b": bot_id, "id": memory_id, "u": person_key(user_id), "what": what, "told": told_at,
           "importance": importance, "follow": follow_up_after, "sources": json.dumps(source_message_ids),
           "origin": origin, "kind": kind if kind in KINDS else "memory"})
    return memory_id


def remember(conn, bot_id: str, user_id: str, what: str, *, follow_up_after: date | None,
             source_message_ids: list[str]) -> tuple[str, bool]:
    """Save what the bot was told to keep. Returns ``(id, saved)``.

    The same wording is never kept twice. One that was retired comes back, as
    the user just asked for it; one they muted stays muted.
    """
    said = " ".join(re.findall(r"[a-z0-9]+", what.lower()))
    for row in conn.execute(text(f"SELECT id, what, status FROM {TABLE} WHERE bot_id = :b AND user_id = :u"),
                            {"b": bot_id, "u": person_key(user_id)}).all():
        if " ".join(re.findall(r"[a-z0-9]+", row.what.lower())) == said:
            return row.id, row.status == "retired" and restore(conn, bot_id, user_id, row.id) is not None
    return insert(conn, bot_id, user_id, what, told_at=utc_now(), importance=TOLD_IMPORTANCE,
                  follow_up_after=follow_up_after, source_message_ids=source_message_ids, origin="told"), True


#: Adds the current wording, and what goes with it, to ``old_versions``. Binds ``:now``, ``:by`` and ``:update``.
_KEEP_WORDING = ("old_versions = old_versions || jsonb_build_array(jsonb_build_object("
                 "'what', what, 'until', CAST(:now AS text), 'by', CAST(:by AS text),"
                 " 'update_id', CAST(:update AS text), 'told_at', told_at, 'follow_up_after', follow_up_after,"
                 " 'last_mentioned_at', last_mentioned_at))")


def revise(conn, bot_id: str, memory_id: str, what: str, *, told_at: datetime, importance: int,
           follow_up_after: date | None, source_message_ids: list[str], update_id: str,
           kind: str | None = None) -> None:
    """The bot's own change: new wording, with its messages added to the ones it came from."""
    conn.execute(text(f"""
        UPDATE {TABLE} SET {_KEEP_WORDING}, what = :what, told_at = :told, significance = :importance,
            follow_up_after = :follow, last_mentioned_at = NULL, updated_at = :now, kind = COALESCE(:kind, kind),
            source_message_ids = CASE WHEN jsonb_typeof(source_message_ids) = 'array'
                THEN source_message_ids ELSE '[]'::jsonb END || CAST(:sources AS jsonb)
        WHERE bot_id = :b AND id = :id
    """), {"b": bot_id, "id": memory_id, "what": what, "told": told_at, "importance": importance,
           "follow": follow_up_after, "sources": json.dumps(source_message_ids), "now": utc_now(),
           "by": "bot", "update": update_id, "kind": kind if kind in KINDS else None})


def retire(conn, bot_id: str, user_id: str, memory_id: str, *, by: str,
           why: str | None = None) -> dict[str, Any] | None:
    """Take a memory out of the bot's head. It stays listed, and :func:`restore` brings it back."""
    return _changed(conn, bot_id, user_id, memory_id,
                    "status = 'retired', retired_at = :now, retired_by = :by, retired_why = :why",
                    "status <> 'retired'", by=by, why=why)


def restore(conn, bot_id: str, user_id: str, memory_id: str, *, muted: bool = False) -> dict[str, Any] | None:
    """Bring a retired memory back, ``muted`` if it was. One the bot had retired is now the
    user's call, so it is locked."""
    return _changed(conn, bot_id, user_id, memory_id,
                    f"status = '{'muted' if muted else 'active'}', user_edited = user_edited OR retired_by = 'bot',"
                    " retired_at = NULL, retired_by = NULL, retired_why = NULL", "status = 'retired'")


def edit(conn, bot_id: str, user_id: str, memory_id: str, *, what: str | None = None,
         status: str | None = None) -> dict[str, Any] | None:
    """The user's change to a kept memory: its wording, or whether the bot may bring it up."""
    sets, params = [], {}
    if what is not None:
        sets.append(f"{_KEEP_WORDING}, what = :what, user_edited = TRUE")
        params.update(what=what, by="user", update=None)
    if status is not None:
        sets.append("status = :status")
        params["status"] = status
    return _changed(conn, bot_id, user_id, memory_id, ", ".join(sets), "status <> 'retired'", **params)


def revert(conn, bot_id: str, user_id: str, memory_id: str) -> dict[str, Any] | None:
    """Go back to the wording before the last change, with the dates it had. The user's say, so it is locked."""
    old = conn.execute(text(f"SELECT old_versions -> -1 FROM {TABLE} WHERE bot_id = :b AND user_id = :u AND id = :id"
                            " AND status <> 'retired' FOR UPDATE"),
                       {"b": bot_id, "u": person_key(user_id), "id": memory_id}).scalar()
    if not old:
        return None
    sets = [_KEEP_WORDING, "what = :what", "user_edited = TRUE"]
    params: dict[str, Any] = {"what": old["what"], "by": "user", "update": None}
    if old.get("told_at"):  # wordings kept before TASK-4090 have no dates of their own
        sets += ["told_at = CAST(:told AS timestamp)", "follow_up_after = CAST(:follow AS date)",
                 "last_mentioned_at = CAST(:mentioned AS timestamp)"]
        params.update(told=old["told_at"], follow=old["follow_up_after"], mentioned=old["last_mentioned_at"])
    return _changed(conn, bot_id, user_id, memory_id, ", ".join(sets), "status <> 'retired'", **params)


def delete(conn, bot_id: str, user_id: str, memory_id: str, *, now: float) -> list[str] | None:
    """Delete a memory for good. Only one already forgotten; None when there is no such one.

    Returns the wordings it had. Its chats may still be waiting for a nightly
    update, so fingerprints of those stay until they have been read
    (:func:`forget_deleted`), and the update can't write it down again.
    """
    row = conn.execute(text(f"DELETE FROM {TABLE} WHERE bot_id = :b AND user_id = :u AND id = :id"
                            " AND status = 'retired' RETURNING what, old_versions"),
                       {"b": bot_id, "u": person_key(user_id), "id": memory_id}).first()
    if row is None:
        return None
    said = [row.what, *(old["what"] for old in row.old_versions)]
    for what in said:
        salt = str(uuid.uuid4())
        conn.execute(text(f"INSERT INTO {DELETED} (id, bot_id, user_id, deleted_at, words)"
                          " VALUES (:id, :b, :u, :now, CAST(:words AS jsonb))"),
                     {"id": salt, "b": bot_id, "u": person_key(user_id), "now": now,
                      "words": json.dumps(sorted(_fingerprint(what, salt)))})
    return said


def _fingerprint(what: str, salt: str) -> set[str]:
    """What :func:`words` finds, unreadable but still comparable under the same salt."""
    return {hashlib.sha256(f"{salt}:{word}".encode()).hexdigest()[:24] for word in words(what)}


def deleted(conn, bot_id: str, user_id: str) -> list[tuple[str, set[str]]]:
    """``(salt, fingerprint)`` of each wording this person deleted for good, for :func:`like_deleted`."""
    return [(r.id, set(r.words)) for r in conn.execute(text(
        f"SELECT id, words FROM {DELETED} WHERE bot_id = :b AND user_id = :u"),
        {"b": bot_id, "u": person_key(user_id)})]


def like_deleted(what: str, gone: list[tuple[str, set[str]]]) -> float:
    """:func:`alike` for the nearest wording deleted for good."""
    return max((_shared(_fingerprint(what, salt), marks) for salt, marks in gone), default=0.0)


def forget_deleted(conn, bot_id: str, user_id: str, before: float) -> None:
    """Drop the fingerprints of what was deleted by ``before``: every chat until then has been read."""
    conn.execute(text(f"DELETE FROM {DELETED} WHERE bot_id = :b AND user_id = :u AND deleted_at <= :before"),
                 {"b": bot_id, "u": person_key(user_id), "before": before})


def _changed(conn, bot_id: str, user_id: str, memory_id: str, sets: str, where: str,
             **params: Any) -> dict[str, Any] | None:
    """Change one of this person's memories; None when they have no such memory to change."""
    row = conn.execute(text(
        f"UPDATE {TABLE} SET {sets}, updated_at = :now WHERE bot_id = :b AND user_id = :u AND id = :id AND {where}"
        f" RETURNING {_PANEL}"), {"b": bot_id, "u": person_key(user_id), "id": memory_id, "now": utc_now(),
                                    **params}).mappings().first()
    return _labelled(row) if row else None


# ----------------------------------------------------------------------- page

def _labelled(row: Any) -> dict[str, Any]:
    kind = _OLD_KINDS.get(row["kind"], row["kind"])
    return {**row, "kind": kind if kind in KINDS else None}


def for_page(conn, bot_id: str, user_id: str, ids: list[str] | None = None) -> list[dict[str, Any]]:
    """The bot's memories of this person, newest first, retired ones included; or only ``ids``."""
    return [_labelled(r) for r in conn.execute(text(
        f"SELECT {_PANEL} FROM {TABLE} WHERE bot_id = :b AND user_id = :u"
        " AND (CAST(:ids AS text[]) IS NULL OR id = ANY(:ids)) ORDER BY told_at DESC, id"),
        {"b": bot_id, "u": person_key(user_id), "ids": ids}).mappings()]


def sources(conn, bot_id: str, user_id: str, memory_id: str) -> list[dict[str, Any]] | None:
    """The messages this person's memory came from that are still in the history, oldest first.

    None if they have no such memory.
    """
    row = conn.execute(text(f"SELECT source_message_ids AS ids FROM {TABLE}"
                            " WHERE bot_id = :b AND user_id = :u AND id = :id"),
                       {"b": bot_id, "u": person_key(user_id), "id": memory_id}).first()
    if row is None:
        return None
    return [dict(r) for r in conn.execute(text(
        "SELECT id, role, content, timestamp, session_id FROM messages WHERE bot_id = :b AND id = ANY(:ids)"
        f" AND {not_private_sql('messages.session_id')} ORDER BY timestamp, id LIMIT :n"),
        {"b": sanitize_table_name(bot_id), "ids": row.ids if isinstance(row.ids, list) else [],
         "n": SOURCE_LIMIT}).mappings()]
