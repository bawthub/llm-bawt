"""Bot dreams: the store (TASK-4061).

A dream is an event in one bot's history with one user. It lives in
``bot_dreams``, never in ``messages``: everything that reads conversation
(summaries, memory, unread counts, previews, voice) therefore never sees one,
and every reader that should show dreams asks here and labels them.

One row per quiet stretch carries the claim, the retries and the finished
dream, so publishing a dream and completing its claim is one update. The row
is keyed by the user's last message before the stretch.

A dream is readable while that message is still in the history: clearing or
forgetting it hides the dream, and restoring it brings the dream back.
"""
from __future__ import annotations

import json
import re
import uuid
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from sqlalchemy import text

from ..utils.bot_partition import sanitize_table_name
from .read_scope import not_private_session, owner_sql

TABLE = "bot_dreams"

#: Starts a dream's text wherever the bot reads it.
CONTEXT_MARK = "[Dream. You dreamed this; it did not happen.]"
#: Starts a dream's one-line version, on a summary when the whole dream doesn't fit.
GIST_MARK = "Dream, didn't happen:"

#: Around the text of a dream told on request (TASK-4517). It is saved nowhere:
#: the bot has it in the turn that asked, and later turns only see that there was one.
#: The stub says it was real, or the bot reads a missing text as no dream and
#: tells the user it made that one up.
TOLD_START, TOLD_END = "[Dream on request]", "[End of dream]"
_TOLD = re.compile(f"{re.escape(TOLD_START)}.*?(?:{re.escape(TOLD_END)}|\\Z)", re.DOTALL)
TOLD_STUB = "[You really had this dream and told it in your reply to this. Only its text is left out here.]"

LEASE_SECONDS = 30 * 60
MAX_ATTEMPTS = 5
RETRY_BASE_SECONDS = 15 * 60
#: Dreams a prompt may carry; the token budget usually bounds them first.
CONTEXT_LIMIT = 20

# What the user said themselves. Deliveries from other bots are user-role rows
# too; older rows have no author.
SAID_BY_USER = "m.role = 'user' AND COALESCE(NULLIF(m.author_entity_type, ''), 'user') = 'user'"

# A row left by a worker that died, or due for another try. NULL retry_at: never.
_CLAIMABLE = """((d.status = 'claimed' AND d.lease_expires_at <= :now AND d.attempts < :tries)
                 OR (d.status = 'waiting' AND d.retry_at <= :now))"""

# Dreams a history read of the ``:bots`` may show; ``:user`` NULL means every
# user's, for searches that span them. ``a`` is the message each one followed.
VISIBLE = f"""
    FROM {TABLE} d
    JOIN unnest(CAST(:bots AS text[]), CAST(:partitions AS text[])) AS p(bot_id, partition)
         ON p.bot_id = d.bot_id
    JOIN sessions s ON s.id = d.session_id AND s.bot_id = d.bot_id AND s.user_id = d.user_id
         AND {not_private_session()}
    JOIN messages a ON a.bot_id = p.partition AND a.id = d.anchor_message_id
    WHERE d.status = 'done' AND (CAST(:user AS text) IS NULL OR d.user_id = :user)
"""


@dataclass(frozen=True)
class Claim:
    """This worker's hold on one quiet stretch."""

    id: str
    token: str
    bot_id: str
    user_id: str
    anchor_message_id: str
    anchor_at: float
    dreamed_at: float
    attempts: int


@dataclass(frozen=True)
class Dream:
    id: str
    at: float
    session_id: str
    anchor_message_id: str
    content: str
    gist: str
    #: The summary that now stands for its stretch; None while the stretch is raw.
    summary_id: str | None = None
    #: When it happened, as the user's clock says it; set for the bot's context.
    when: str = ""


def context_text(dream: Dream) -> str:
    dreamed = f"Dreamed {dream.when}.\n" if dream.when else ""
    return f"{CONTEXT_MARK}\n{dreamed}{dream.content}"


def gist_line(dream: Dream) -> str:
    dreamed = f" (dreamed {dream.when})" if dream.when else ""
    return f"{GIST_MARK} {dream.gist}{dreamed}"


def told(dream: str) -> str:
    return f"{TOLD_START}\n{dream}\n{TOLD_END}"


def without_told(tool_results: str) -> str:
    """Tool results as later turns may read them, without any dream told on request."""
    return _TOLD.sub(TOLD_STUB, tool_results)


def _scope(bot_id: str, user_id: str) -> dict[str, Any]:
    partition = sanitize_table_name(bot_id)
    return {"bot": bot_id, "user": user_id, "partition": partition,
            "bots": [bot_id], "partitions": [partition]}


# ----------------------------------------------------------------------- claim

def quiet_users(conn, bot_id: str, *, quiet_seconds: float, now: float) -> list[dict[str, Any]]:
    """The users who went quiet and have had no dream since, the most recent talker first.

    Each row is the user's last message, with ``dreamed_at`` of their last dream.
    """
    params = {"bot": bot_id, "partition": sanitize_table_name(bot_id), "now": now,
              "cutoff": now - quiet_seconds, "tries": MAX_ATTEMPTS}
    rows = conn.execute(text(f"""
        SELECT last.*, (SELECT max(d.dreamed_at) FROM {TABLE} d WHERE d.bot_id = :bot
                        AND d.user_id = last.user_id AND d.status = 'done') AS dreamed_at
        FROM (
            SELECT DISTINCT ON (s.user_id) s.user_id, m.id, m.session_id, m.timestamp AS at
            FROM messages m JOIN sessions s ON s.id = m.session_id AND s.bot_id = :bot
                 AND {not_private_session()}
            WHERE m.bot_id = :partition AND {SAID_BY_USER} AND s.user_id IS NOT NULL
              AND COALESCE(m.recalled_history, FALSE) = FALSE
            ORDER BY s.user_id, m.timestamp DESC, m.id DESC
        ) last
        WHERE last.at <= :cutoff
          AND NOT EXISTS (SELECT 1 FROM {TABLE} d WHERE d.bot_id = :bot AND d.user_id = last.user_id
                          AND d.status = 'done' AND d.dreamed_at > last.at)
          AND NOT EXISTS (SELECT 1 FROM {TABLE} d WHERE d.bot_id = :bot AND d.user_id = last.user_id
                          AND d.anchor_message_id = last.id AND NOT COALESCE({_CLAIMABLE}, FALSE))
        ORDER BY last.at DESC
    """), params).mappings()
    return [dict(r) for r in rows]


def claim(conn, bot_id: str, last: dict[str, Any], *, now: float) -> Claim | None:
    """Take the stretch after ``last`` (a :func:`quiet_users` row), or None if another worker has it."""
    row = conn.execute(text(f"""
        INSERT INTO {TABLE} AS d (id, bot_id, user_id, anchor_message_id, anchor_at, session_id,
            status, claim_token, lease_expires_at, attempts, dreamed_at)
        VALUES (:id, :bot, :user, :anchor, :anchor_at, :session, 'claimed', :token, :lease, 1, :now)
        ON CONFLICT (bot_id, user_id, anchor_message_id) DO UPDATE SET
            status = 'claimed', claim_token = :token, lease_expires_at = :lease,
            attempts = d.attempts + 1, dreamed_at = :now, retry_at = NULL, updated_at = now()
        WHERE {_CLAIMABLE}
        RETURNING id, attempts
    """), {"id": str(uuid.uuid4()), "bot": bot_id, "user": last["user_id"], "anchor": last["id"],
           "anchor_at": float(last["at"]), "session": last["session_id"],
           "token": (token := str(uuid.uuid4())), "lease": now + LEASE_SECONDS, "now": now,
           "tries": MAX_ATTEMPTS}).first()
    if row is None:
        return None
    return Claim(row.id, token, bot_id, last["user_id"], last["id"], float(last["at"]), now, row.attempts)


def sources(conn, bot_id: str, message_ids: Iterable[str], dream_ids: list[str]) -> list[str] | None:
    """Every message behind a new dream, or None if anything it was made with is gone.

    A summary counts as the messages it covers too, since it can be rewritten
    under another id. The rows stay locked until the dream is saved, so a wipe
    either comes first and is seen here, or waits and then finds the dream.
    They are locked in the order a wipe deletes them.
    """
    wanted = set(message_ids)
    rows = conn.execute(text(
        "SELECT id, role, CAST(summary_metadata AS jsonb)->'message_ids' AS covers FROM messages "
        "WHERE bot_id = :partition AND id = ANY(:ids) ORDER BY role = 'summary', id FOR KEY SHARE"),
        {"partition": sanitize_table_name(bot_id), "ids": list(wanted)}).all()
    seen = conn.execute(text(f"SELECT id FROM {TABLE} WHERE id = ANY(:ids) ORDER BY id FOR KEY SHARE"),
                        {"ids": dream_ids}).all()
    if len(rows) != len(wanted) or len(seen) != len(set(dream_ids)):
        return None
    return sorted(wanted.union(*(r.covers or [] for r in rows if r.role == "summary")))


def publish(conn, held: Claim, *, content: str, gist: str, recipe: dict[str, Any], now: float) -> bool:
    """Save the dream and complete its claim, unless the stretch ended meanwhile.

    One statement checks that this worker still holds the claim, that the user
    hasn't spoken since, and that the message it follows still exists. The
    dream is dated to when it was claimed, so a message arriving as it is saved
    still comes after it.
    """
    done = conn.execute(text(f"""
        UPDATE {TABLE} d SET status = 'done', content = :content, gist = :gist,
            recipe = CAST(:recipe AS jsonb), claim_token = NULL, lease_expires_at = NULL,
            last_error = NULL, updated_at = now()
        WHERE d.id = :id AND d.status = 'claimed' AND d.claim_token = :token
          AND d.lease_expires_at > :now
          AND EXISTS (SELECT 1 FROM messages a WHERE a.bot_id = :partition AND a.id = d.anchor_message_id)
          AND NOT EXISTS (
              SELECT 1 FROM messages m JOIN sessions s ON s.id = m.session_id
              WHERE m.bot_id = :partition AND s.bot_id = d.bot_id AND s.user_id = d.user_id
                AND {SAID_BY_USER} AND m.id <> d.anchor_message_id AND m.timestamp > d.anchor_at)
    """), {"id": held.id, "token": held.token, "now": now, "content": content, "gist": gist,
           "recipe": json.dumps(recipe), "partition": sanitize_table_name(held.bot_id)}).rowcount
    if done:
        return True
    _release(conn, held, retry_at=None, error="the user came back, or the claim or its message is gone")
    return False


def give_up(conn, held: Claim, error: str, *, now: float) -> None:
    """Let the stretch be tried again later, waiting longer each time, up to :data:`MAX_ATTEMPTS`."""
    retry = None if held.attempts >= MAX_ATTEMPTS else now + RETRY_BASE_SECONDS * 2 ** (held.attempts - 1)
    _release(conn, held, retry_at=retry, error=error)


def _release(conn, held: Claim, *, retry_at: float | None, error: str) -> None:
    conn.execute(text(f"""
        UPDATE {TABLE} SET status = 'waiting', retry_at = :retry, last_error = :error,
            claim_token = NULL, lease_expires_at = NULL, updated_at = now()
        WHERE id = :id AND status = 'claimed' AND claim_token = :token
    """), {"id": held.id, "token": held.token, "retry": retry_at, "error": error[:500]})


# ------------------------------------------------------------------------ read

def _dream(row) -> Dream:
    return Dream(row.id, float(row.dreamed_at), row.session_id, row.anchor_message_id, row.content,
                 row.gist, getattr(row, "summary_id", None))


def for_context(conn, bot_id: str, user_id: str, *, session_ids: list[str] | None = None,
                limit: int = CONTEXT_LIMIT) -> list[Dream]:
    """The newest dreams, oldest first, each with the summary that stands for its stretch.

    That is the summary made from the user's first message after the dream, in
    the dream's own thread, or in any thread while they haven't come back to
    that one. Until that message is summarized the dream stays whole, whatever
    other threads' summaries are dated. Working it out here means a rewritten
    summary keeps its dream, and no summary text ever holds one.
    Dreams of ``session_ids``, when given, come before any other thread's.
    """
    rows = conn.execute(text(f"""
        SELECT d.*, (
            SELECT sm.id FROM (
                SELECT m.id, m.timestamp FROM messages m
                WHERE m.bot_id = :partition AND {SAID_BY_USER} AND m.timestamp > d.dreamed_at
                  AND COALESCE(m.recalled_history, FALSE) = FALSE
                  AND {owner_sql("m.session_id", bot="bot", user="user")}
                ORDER BY m.session_id = d.session_id DESC, m.timestamp, m.id LIMIT 1
            ) next
            JOIN messages sm ON sm.bot_id = :partition AND sm.role = 'summary'
                 AND sm.timestamp >= next.timestamp
                 AND CAST(sm.summary_metadata AS jsonb)->'message_ids' ? next.id
            ORDER BY sm.timestamp, sm.id LIMIT 1) AS summary_id
        {VISIBLE}
        ORDER BY d.session_id = ANY(CAST(:sessions AS text[])) DESC, d.dreamed_at DESC LIMIT :limit
    """), {**_scope(bot_id, user_id), "sessions": session_ids or [], "limit": limit}).all()
    return sorted(map(_dream, rows), key=lambda d: d.at)


def between(conn, bot_id: str, user_id: str, *, since: float | None = None, before: float | None = None,
            session_id: str | None = None) -> list[Dream]:
    """Dreams in ``[since, before)``, oldest first."""
    rows = conn.execute(text(f"""
        SELECT d.* {VISIBLE}
          AND (CAST(:session AS text) IS NULL OR d.session_id = :session)
          AND (CAST(:since AS double precision) IS NULL OR d.dreamed_at >= :since)
          AND (CAST(:before AS double precision) IS NULL OR d.dreamed_at < :before)
        ORDER BY d.dreamed_at
    """), {**_scope(bot_id, user_id), "session": session_id, "since": since, "before": before}).all()
    return [_dream(r) for r in rows]


def following(conn, bot_id: str, user_id: str, message_ids: list[str]) -> list[Dream]:
    """The dreams that followed any of these messages, oldest first: a chat page's own."""
    rows = conn.execute(text(f"SELECT d.* {VISIBLE} AND d.anchor_message_id = ANY(:ids) ORDER BY d.dreamed_at"),
                        {**_scope(bot_id, user_id), "ids": message_ids}).all()
    return [_dream(r) for r in rows]


def by_id(conn, bot_id: str, user_id: str, dream_id: str) -> Dream | None:
    """One dream by its id, or by a prefix of at least 8 characters."""
    if len(dream_id) < 8:
        return None
    row = conn.execute(text(f"SELECT d.* {VISIBLE} AND starts_with(d.id, :id) ORDER BY d.dreamed_at DESC LIMIT 1"),
                       {**_scope(bot_id, user_id), "id": dream_id}).first()
    return _dream(row) if row else None


def for_chat(dream: Dream) -> dict[str, Any]:
    """A dream as the chat page gets it, from history or the live event."""
    return {"id": dream.id, "at": dream.at, "session_id": dream.session_id,
            "anchor_message_id": dream.anchor_message_id, "content": dream.content}


def as_row(dream: Dream) -> dict[str, Any]:
    """A dream as a labelled history row, for tools that list messages."""
    return {"id": dream.id, "role": "dream", "content": context_text(dream), "timestamp": dream.at,
            "session_id": dream.session_id}


def among(conn, rows: list[dict[str, Any]], bot_id: str, user_id: str, *,
          session_id: str | None = None, before: float | None = None) -> list[dict[str, Any]]:
    """``rows`` (oldest first) with the dreams dated from the first one on, each in its place."""
    if not rows:
        return rows
    dreams = between(conn, bot_id, user_id, since=float(rows[0]["timestamp"]), before=before,
                     session_id=session_id)
    return sorted([*rows, *map(as_row, dreams)], key=lambda r: float(r["timestamp"]))


def any_dream(conn, bot_id: str, user_id: str) -> bool:
    return conn.execute(text(f"SELECT 1 {VISIBLE} LIMIT 1"), _scope(bot_id, user_id)).first() is not None


def recent(conn, bot_id: str, user_id: str, limit: int) -> list[dict[str, Any]]:
    """The newest dreams' recipes and one-line versions, so the next one is different."""
    return [{"id": r.id, "recipe": r.recipe or {}, "gist": r.gist} for r in conn.execute(text(
        f"SELECT id, recipe, gist FROM {TABLE} WHERE bot_id = :b AND user_id = :u AND status = 'done' "
        "ORDER BY dreamed_at DESC LIMIT :n"), {"b": bot_id, "u": user_id, "n": limit})]


# ---------------------------------------------------------------------- delete

def wipe_for_messages(conn, bot_ids: Iterable[str], message_ids: list[str]) -> int:
    """Delete the dreams that followed, or were dreamed with, permanently wiped messages.

    So do the dreams written with a deleted dream's one-line version in view, and
    the ones written with theirs: a detail can pass from each to the next. Every
    step is its own statement so it sees a dream saved while the last one waited.
    """
    bots = list(bot_ids)
    gone = [r.id for r in conn.execute(text(
        f"DELETE FROM {TABLE} WHERE bot_id = ANY(:bots) AND (anchor_message_id = ANY(:ids)"
        " OR (jsonb_typeof(recipe->'source_message_ids') = 'array'"
        "     AND recipe->'source_message_ids' ?| CAST(:ids AS text[]))) RETURNING id"),
        {"bots": bots, "ids": message_ids})]
    wiped = len(gone)
    while gone:
        gone = [r.id for r in conn.execute(text(
            f"DELETE FROM {TABLE} WHERE bot_id = ANY(:bots) AND jsonb_typeof(recipe->'recent_dream_ids') = 'array'"
            " AND recipe->'recent_dream_ids' ?| CAST(:gone AS text[]) RETURNING id"), {"bots": bots, "gone": gone})]
        wiped += len(gone)
    return wiped
