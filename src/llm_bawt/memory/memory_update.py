"""The nightly memory update: which messages it covers, and what it may change.

A chat bot goes over its conversation with one person a day at a time, days
turning over at :data:`NIGHT` on that person's clock. Each stretch is one row of
``companion_memory_updates``: its claim, its retries and, once done, which
memories it touched. The next stretch starts where the last finished one ended,
so a night the computer was off, or one that failed, is simply still due.

The model proposes; :func:`apply` decides. It never touches a memory the user
edited or muted, or one newer than the messages being read. When one day would
change too much (:func:`too_much`) it applies nothing and keeps the changes
on hold, for the user to apply exactly those or discard them (:func:`decide`).
"""
from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from datetime import time as clock
from typing import Any
from zoneinfo import ZoneInfo

from sqlalchemy import text

from ..content_provenance import ContentProvenanceStore
from ..prompts.text import prompt_text
from ..utils.bot_partition import sanitize_table_name
from . import companion_memories as memories
from . import memory_pauses
from .cut_off_text import as_model_reads
from ..message_authorship import not_bawthub_sql
from .dreams import SAID_BY_USER
from .speaker_attribution import live_voice_label
from .read_scope import not_private_session, owner_sql
from .summarization import _extract_json_object

TABLE = "companion_memory_updates"
PROMPT_KEY = "companion.nightly_update"

NIGHT = clock(3)
FIRST_DAYS = 30
LEASE_SECONDS = 30 * 60
RETRY_BASE_SECONDS = 15 * 60
RETRY_MAX_SECONDS = 6 * 3600
#: Failing from one night into the next. Under a day, as a night's retry can come early.
TWO_NIGHTS_SECONDS = 20 * 3600
DAY_SECONDS = 86400

MAX_STRETCH_CHARS = 80_000
MAX_MESSAGE_CHARS = 6_000
#: Room for the memories shown to the bot, the most important first.
MAX_SHOWN_CHARS = 40_000
#: A day may always change this many, or a bot with few memories could never correct one.
FREE_CHANGES = 3
#: This long after it was first told, a memory may be reworded or merged without using that up.
NEW_DAYS = 3
#: Two texts of one reply that say the same thing, and when they also cite the same message.
SAME = 0.6
SAME_FROM_SAME_MESSAGE = 0.34
#: A new memory that is an existing one over again.
ALREADY_KEPT = 0.85


class UpdateFailed(RuntimeError):
    """No usable update came back. The message never quotes the conversation."""


@dataclass(frozen=True)
class Stretch:
    """The messages one update reads: after ``from_ts``, through ``through_ts``."""

    from_ts: float
    through_ts: float
    day: date
    zone: str
    #: ``(message id, who, text)``, oldest first.
    lines: list[tuple[str, str, str]]
    #: The bot's replies that may repeat a page, an email or a file it had read. No memory rests on these alone.
    outside: frozenset[str] = frozenset()

    @property
    def messages(self) -> int:
        return len(self.lines)

    @property
    def ends(self) -> datetime:
        return datetime.fromtimestamp(self.through_ts, tz=UTC).replace(tzinfo=None)

    @property
    def told_at(self) -> datetime:
        """When its memories date from: the middle of its day, so late talk doesn't read as tomorrow's."""
        noon = datetime.combine(self.day, clock(12), ZoneInfo(self.zone)).astimezone(UTC)
        return min(noon.replace(tzinfo=None), self.ends)


@dataclass(frozen=True)
class Claim:
    id: str
    token: str
    bot_id: str
    user_id: str
    stretch: Stretch
    attempts: int


@dataclass
class Changes:
    """The ids of the memories an update added, changed or let go."""

    added: list[str] = field(default_factory=list)
    revised: list[str] = field(default_factory=list)
    retired: list[str] = field(default_factory=list)
    #: Why nothing was applied.
    refused: str = ""

    @property
    def ids(self) -> list[str]:
        return [*self.added, *self.revised, *self.retired]


# --------------------------------------------------------------- what to read

def last_night(now: float, zone: str) -> float:
    """The latest :data:`NIGHT` that has passed on the person's clock."""
    tz = ZoneInfo(zone)
    today = datetime.fromtimestamp(now, tz).date()
    start = datetime.combine(today, NIGHT, tz).timestamp()
    return start if start <= now else datetime.combine(today - timedelta(days=1), NIGHT, tz).timestamp()


def _night_after(moment: float, zone: str) -> tuple[float, date]:
    """When the day holding ``moment`` ends, and its date: 1 AM still belongs to the day before."""
    tz = ZoneInfo(zone)
    day = datetime.fromtimestamp(last_night(moment, zone), tz).date()
    return datetime.combine(day + timedelta(days=1), NIGHT, tz).timestamp(), day


def people(conn, bot_id: str) -> list[str]:
    """Everyone with a conversation with this bot that may be read."""
    return list(conn.execute(text(
        f"SELECT DISTINCT s.user_id FROM sessions s WHERE s.bot_id = :b AND s.user_id IS NOT NULL"
        f" AND {not_private_session()} ORDER BY 1"), {"b": bot_id}).scalars())


def read_through(conn, bot_id: str, user_id: str) -> float | None:
    """Where the last finished update ended; None before the first."""
    return conn.execute(text(f"SELECT max(through_ts) FROM {TABLE} WHERE bot_id = :b AND user_id = :u"
                             " AND status = 'done'"), {"b": bot_id, "u": user_id}).scalar()


def _in_scope() -> str:
    return (f"m.bot_id = :partition AND {owner_sql('m.session_id', bot='b', user='u')}"
            " AND COALESCE(m.recalled_history, FALSE) = FALSE AND m.timestamp > :after AND m.timestamp <= :until"
            f" AND {memory_pauses.not_paused('m.timestamp')}")


_READ = f"(({SAID_BY_USER}) OR (m.role = 'assistant' AND {not_bawthub_sql('m')}))"


def next_said(conn, bot_id: str, user_id: str, after: float, until: float) -> float | None:
    """When this person first said something in ``(after, until]``."""
    return conn.execute(text(f"SELECT min(m.timestamp) FROM messages m WHERE {_in_scope()} AND {SAID_BY_USER}"),
                        {"b": bot_id, "u": user_id, "partition": sanitize_table_name(bot_id),
                         "after": after, "until": until}).scalar()


def is_due(conn, bot_id: str, user_id: str, *, until: float, now: float) -> bool:
    """Whether they talked in time for an update that may be tried now."""
    after = read_through(conn, bot_id, user_id)
    start = after if after is not None else until - FIRST_DAYS * DAY_SECONDS
    if next_said(conn, bot_id, user_id, start, until) is None:
        return False
    return conn.execute(text(
        f"SELECT 1 FROM {TABLE} u WHERE bot_id = :b AND user_id = :u AND from_ts = :f AND NOT {_CLAIMABLE}"),
        {"b": bot_id, "u": user_id, "f": after or 0.0, "now": now, "force": False}).first() is None


def next_stretch(conn, bot_id: str, user_id: str, *, until: float, zone: str,
                 max_chars: int = MAX_STRETCH_CHARS) -> Stretch | None:
    """The oldest stretch not gone over yet, or None when there is nothing said to read.

    A day too long for one reading is cut, and its rest is the next stretch. A
    person's first is empty: it only marks where reading starts.
    """
    after = read_through(conn, bot_id, user_id)
    if after is None:
        start = until - FIRST_DAYS * DAY_SECONDS
        return Stretch(0.0, start, _night_after(start, zone)[1], zone, [])
    first = next_said(conn, bot_id, user_id, after, until)
    if first is None:
        return None
    end, day = _night_after(first, zone)
    end = min(end, until)
    rows = conn.execute(text(
        f"SELECT m.id, m.role, m.content, m.timestamp AS at FROM messages m WHERE {_in_scope()}"
        f" AND {_READ} ORDER BY m.timestamp, m.id"),
        {"b": bot_id, "u": user_id, "partition": sanitize_table_name(bot_id), "after": after, "until": end}).all()
    outside = ContentProvenanceStore.replies_after_outside_content(
        conn, bot_id, [row.id for row in rows if row.role == "assistant"])
    lines, size = [], 0
    for n, row in enumerate(rows):
        said = _as_said(as_model_reads(row.role, row.content or ""), outside=row.id in outside)
        size += len(said)
        if lines and size > max_chars and row.at > rows[n - 1].at:
            end = rows[n - 1].at
            break
        if said:
            lines.append((row.id, row.role, said))
    return Stretch(after, end, day, zone, lines, outside)


_FENCE = re.compile(r"```.*?(?:```|\Z)", re.DOTALL)
_QUOTE = re.compile(r"(?:^[ \t]*>.*(?:\n|\Z))+", re.MULTILINE)


def _as_said(content: str, *, outside: bool = False) -> str:
    """A message with what it quotes marked as somebody else's words, cut to a readable length.

    ``outside`` marks all of it: the reply may repeat something the bot had read (TASK-5106).
    """
    def mark(match: re.Match[str]) -> str:
        quoted = re.sub(r"^[ \t]*>[ \t]?", "", match.group().strip().strip("`"), flags=re.MULTILINE).strip()
        return f"[quoted, not their own words: {quoted}]\n" if quoted else ""

    def cut(said: str) -> str:
        return said if len(said) <= MAX_MESSAGE_CHARS else said[:MAX_MESSAGE_CHARS].rstrip() + " [cut short]"

    if outside:
        # Its own brackets could end the mark early, or pass for the next numbered message.
        said = cut(content.strip().replace("[", "(").replace("]", ")"))
        return f"[quoted, not their own words: {said}]" if said else ""
    return cut(_QUOTE.sub(mark, _FENCE.sub(mark, content)).strip())


# ------------------------------------------------------------- claim and retry

_CLAIMABLE = """((u.status = 'claimed' AND u.lease_expires_at <= :now)
                 OR (u.status IN ('waiting', 'refused') AND (:force OR u.retry_at <= :now)))"""


def claim(conn, bot_id: str, user_id: str, stretch: Stretch, *, now: float, force: bool = False,
          run_id: str | None = None) -> Claim | None:
    """Take the stretch, or None while another worker has it or its next try isn't due.

    ``force`` is the user asking now: a waiting retry doesn't hold them back.
    Reading a day again drops what it had on hold.
    """
    token = str(uuid.uuid4())
    row = conn.execute(text(f"""
        INSERT INTO {TABLE} AS u (id, bot_id, user_id, from_ts, through_ts, day, status, claim_token,
            lease_expires_at, attempts, tried_at, run_id)
        VALUES (:id, :b, :u, :from, :through, :day, 'claimed', :token, :lease, 1, :now, :run)
        ON CONFLICT (bot_id, user_id, from_ts) DO UPDATE SET status = 'claimed', claim_token = :token,
            lease_expires_at = :lease, attempts = u.attempts + 1, tried_at = :now, retry_at = NULL,
            through_ts = :through, day = :day, run_id = :run, held = NULL
        WHERE {_CLAIMABLE}
        RETURNING id, attempts
    """), {"id": str(uuid.uuid4()), "b": bot_id, "u": user_id, "from": stretch.from_ts,
           "through": stretch.through_ts, "day": stretch.day, "token": token, "lease": now + LEASE_SECONDS,
           "now": now, "force": force, "run": run_id}).first()
    return Claim(row.id, token, bot_id, user_id, stretch, row.attempts) if row else None


def give_up(conn, held: Claim, error: str, *, now: float) -> None:
    """Leave the stretch for later, waiting longer each time. It is never dropped."""
    wait = min(RETRY_BASE_SECONDS * 2 ** min(held.attempts - 1, 10), RETRY_MAX_SECONDS)
    _release(conn, held, "waiting", error, now=now, retry_at=now + wait)


def _release(conn, held: Claim, status: str, error: str, *, now: float, retry_at: float,
             plan: dict[str, Any] | None = None) -> None:
    conn.execute(text(f"""
        UPDATE {TABLE} SET status = :status, last_error = :error, retry_at = :retry, claim_token = NULL,
            lease_expires_at = NULL, failing_since = COALESCE(failing_since, :now),
            messages_read = :read, held = CAST(:held AS jsonb)
        WHERE id = :id AND status = 'claimed' AND claim_token = :token
    """), {"id": held.id, "token": held.token, "status": status, "error": error[:500], "retry": retry_at,
           "now": now, "read": held.stretch.messages, "held": json.dumps(plan) if plan else None})


# --------------------------------------------------------- ask and read a reply

def shown(kept: list[dict[str, Any]], max_chars: int = MAX_SHOWN_CHARS) -> list[dict[str, Any]]:
    """The memories the bot gets to see, oldest first; a reply numbers them from 1."""
    top, size = [], 0
    for memory in sorted(kept, key=lambda m: (m["significance"], m["told_at"]), reverse=True):
        size += len(memory["what"]) + 40
        if size > max_chars:
            break
        top.append(memory)
    return sorted(top, key=lambda m: (m["told_at"], m["id"]))


def is_locked(memory: dict[str, Any], stretch: Stretch) -> bool:
    """The user's own wording or mute stands, and an old day can't undo what came after it."""
    return memory["user_edited"] or memory["status"] != "active" or memory["told_at"] > stretch.ends


def build_prompt(bot_id: str, user_name: str, stretch: Stretch, known: list[dict[str, Any]]) -> str:
    listed = "\n".join(
        f"{n}. ({memories.day_told(m, stretch.zone)}) {m['what']}" + (" [leave as it is]" if is_locked(m, stretch) else "")
        for n, m in enumerate(known, 1)) or "(none yet)"
    names = {"user": user_name, "assistant": "you"}
    said = "\n".join(f"[{n}] {live_voice_label(mid, who, user=user_name) or names[who]}: {what}"
                     for n, (mid, who, what) in enumerate(stretch.lines, 1))
    return prompt_text(PROMPT_KEY, bot_id, {
        "user": user_name, "today": f"{stretch.day:%A, %B} {stretch.day.day}, {stretch.day.year}",
        "known": listed, "conversation": said})


def parse(raw: str | None) -> dict[str, list[dict[str, Any]]]:
    """The reply's three lists. All must be there: one cut short is a failed call, not a quiet day."""
    if not (raw or "").strip():
        raise UpdateFailed("the model sent a blank reply")
    doc = _extract_json_object(raw)
    if not isinstance(doc, dict) or not all(isinstance(doc.get(k), list) for k in ("add", "revise", "drop")):
        raise UpdateFailed("the model's reply wasn't the list of changes it was asked for")
    return {k: [item for item in doc[k] if isinstance(item, dict)] for k in ("add", "revise", "drop")}


def _tidy(value: Any) -> str:
    said = " ".join(value.split()) if isinstance(value, str) else ""
    if len(said) <= memories.MAX_CHARS:
        return said
    cut = said[:memories.MAX_CHARS]
    return cut[:cut.rfind(" ")] + "…" if " " in cut else cut


def _number(value: Any) -> int | None:
    try:
        return int(str(value).strip().strip("[]#"))
    except ValueError:
        return None


def _cited(value: Any, stretch: Stretch) -> set[int]:
    """The messages a memory comes from. A reply that may repeat a page or an email is no source for one."""
    listed = value if isinstance(value, list) else [value]
    return {n for n in map(_number, listed) if n is not None and 1 <= n <= len(stretch.lines)
            and stretch.lines[n - 1][0] not in stretch.outside}


def _importance(value: Any, default: int) -> int:
    number = _number(value)
    return default if number is None else max(1, min(10, number))


def _day(value: Any, stretch: Stretch) -> date | None:
    """A follow-up date still ahead of the day being read."""
    try:
        when = date.fromisoformat(value.strip()[:10]) if isinstance(value, str) else None
    except ValueError:
        return None
    return when if when and when > stretch.day else None


def too_much(revised: set[str], retired: set[str], new: set[str], of: int) -> bool:
    """Whether one day would change too many of ``of`` memories.

    A quarter of them, but always a few; ``new`` ones are still settling and
    don't count. Never more than half may be retired, new or not.
    """
    settled = (revised | retired) - new
    return len(settled) > max(FREE_CHANGES, of // 4) or len(retired) > max(1, of // 2)


# ---------------------------------------------------------------------- apply

def apply(conn, held: Claim, reply: dict[str, list[dict[str, Any]]], known: list[dict[str, Any]], *,
          now: float, next_try: float) -> Changes | None:
    """Make the reply's changes and finish the stretch, all in the caller's transaction.

    ``known`` is what the bot was shown, in order. A memory changed since then
    is left alone. None when the claim was lost meanwhile. A refused day changes
    no memory: its changes are kept on hold for :func:`decide`, and it is read
    again at ``next_try``.
    """
    stretch = held.stretch
    if conn.execute(text(f"SELECT 1 FROM {TABLE} WHERE id = :id AND status = 'claimed' AND claim_token = :token"
                         " FOR UPDATE"), {"id": held.id, "token": held.token}).first() is None:
        return None
    current = {m["id"]: m for m in memories.kept(conn, held.bot_id, held.user_id, lock=True)}
    plan = _plan(stretch, reply, known, current)

    earlier = _changed_that_day(conn, held)
    revised = earlier["revised"] | {c["id"] for c in plan["revise"]}
    retired = earlier["retired"] | {c["id"] for c in plan["drop"]}
    touched, of = len(revised | retired), len(current.keys() | earlier["retired"])
    if (plan["revise"] or plan["drop"]) and too_much(revised, retired, _new(conn, held, revised | retired), of):
        changes = Changes(refused=f"It would have changed or retired {touched} of {of} memories in one day,"
                                  " too many at once, so nothing was applied.")
        _release(conn, held, "refused", changes.refused, now=now, retry_at=next_try,
                 plan={**plan, "touched": touched, "of": of})
        return changes

    changes = _carry_out(conn, held.id, held.bot_id, held.user_id, plan, current)
    _finish(conn, held.id, changes, now=now, messages_read=stretch.messages)
    _forget_deleted(conn, held.bot_id, held.user_id)
    return changes


def decide(conn, bot_id: str, user_id: str, update_id: str, *, go_ahead: bool, now: float) -> Changes | None:
    """The user's word on an update on hold: make exactly the changes they saw, or none.

    Either way its day is done. A memory changed since is left alone. None when
    nothing of theirs is on hold under that id.
    """
    row = conn.execute(text(f"SELECT user_id, held, messages_read FROM {TABLE} WHERE id = :id AND bot_id = :b"
                            " AND lower(user_id) = :u AND status = 'refused' AND held IS NOT NULL FOR UPDATE"),
                       {"id": update_id, "b": bot_id, "u": memories.person_key(user_id)}).first()
    if row is None:
        return None
    changes = Changes()
    if go_ahead:
        current = {m["id"]: m for m in memories.kept(conn, bot_id, row.user_id, lock=True)}
        changes = _carry_out(conn, update_id, bot_id, row.user_id, row.held, current)
    _finish(conn, update_id, changes, now=now, messages_read=row.messages_read, discarded=not go_ahead)
    _forget_deleted(conn, bot_id, row.user_id)
    return changes


def _plan(stretch: Stretch, reply: dict[str, list[dict[str, Any]]], known: list[dict[str, Any]],
          current: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """The reply's usable changes, spelled out so they can wait for the user (JSON)."""
    def pick(item: dict[str, Any]) -> dict[str, Any] | None:
        n = _number(item.get("memory"))
        seen = known[n - 1] if n and 1 <= n <= len(known) else None
        now_held = current.get(seen["id"]) if seen else None
        if now_held is None or now_held["what"] != seen["what"] or is_locked(now_held, stretch):
            return None
        return now_held

    def worded(item: dict[str, Any], importance: int) -> dict[str, Any] | None:
        what, cited = _tidy(item.get("text")), _cited(item.get("from"), stretch)
        if not what or not cited:  # nothing said, nothing kept
            return None
        due = _day(item.get("bring_up_after"), stretch)
        kind = item.get("kind")
        return {"what": what, "importance": _importance(item.get("importance"), importance),
                "follow_up_after": due and due.isoformat(), "sources": _message_ids(cited, stretch),
                "kind": kind if kind in memories.KINDS else None}

    revise: dict[str, dict[str, Any]] = {}
    drop: dict[str, dict[str, Any]] = {}
    for item in reply["revise"]:
        memory = pick(item)
        new = memory and worded(item, memory["significance"])
        if new and new["what"] != memory["what"]:
            revise.setdefault(memory["id"], {"id": memory["id"], "before": memory["what"], **new})
    for item in reply["drop"]:
        memory = pick(item)
        if memory and memory["id"] not in revise:
            drop.setdefault(memory["id"], {"id": memory["id"], "before": memory["what"],
                                           "why": _tidy(item.get("why")) or None})
    return {"told_at": stretch.told_at.isoformat(), "revise": list(revise.values()), "drop": list(drop.values()),
            "add": [new for item in reply["add"] if (new := worded(item, 5))]}


def _carry_out(conn, update_id: str, bot_id: str, user_id: str, plan: dict[str, Any],
               current: dict[str, dict[str, Any]]) -> Changes:
    """Make a plan's changes to the ``current`` memories that still read as they did when it was made."""
    told_at = datetime.fromisoformat(plan["told_at"])

    def untouched(change: dict[str, Any]) -> bool:
        memory = current.get(change["id"])
        return (memory is not None and memory["what"] == change["before"] and memory["status"] == "active"
                and not memory["user_edited"])

    def saved_as(change: dict[str, Any]) -> dict[str, Any]:
        due = change["follow_up_after"]
        return {"told_at": told_at, "importance": change["importance"], "kind": change["kind"],
                "follow_up_after": due and date.fromisoformat(due), "source_message_ids": change["sources"]}

    changes = Changes()
    revisions = [c for c in plan["revise"] if untouched(c)]
    for change in revisions:
        memories.revise(conn, bot_id, change["id"], change["what"], update_id=update_id, **saved_as(change))
        changes.revised.append(change["id"])
    for change in filter(untouched, plan["drop"]):
        memories.retire(conn, bot_id, user_id, change["id"], by="bot", why=change["why"])
        changes.retired.append(change["id"])

    taken = [m["what"] for m in current.values() if m["id"] not in changes.revised]
    # In this order: a memory being deleted right now shows up in one or the other.
    taken += _taken_back(conn, bot_id, user_id)
    gone = memories.deleted(conn, bot_id, user_id)
    for new in plan["add"]:
        if memories.like_deleted(new["what"], gone) >= ALREADY_KEPT:
            continue
        # A changed fact is one memory, not a revised one and a new one.
        if any(memories.alike(new["what"], t) >= ALREADY_KEPT for t in taken) or any(
                memories.alike(new["what"], c["what"])
                >= (SAME_FROM_SAME_MESSAGE if set(new["sources"]) & set(c["sources"]) else SAME) for c in revisions):
            continue
        changes.added.append(memories.insert(conn, bot_id, user_id, new["what"], origin="nightly", **saved_as(new)))
        taken.append(new["what"])
    return changes


def _finish(conn, update_id: str, changes: Changes, *, now: float, messages_read: int | None,
            discarded: bool = False) -> None:
    conn.execute(text(f"""
        UPDATE {TABLE} SET status = 'done', claim_token = NULL, lease_expires_at = NULL, retry_at = NULL,
            failing_since = NULL, last_error = NULL, finished_at = :now, added = CAST(:added AS jsonb),
            revised = CAST(:revised AS jsonb), retired = CAST(:retired AS jsonb), held = NULL,
            messages_read = :read, discarded = :discarded
        WHERE id = :id
    """), {"id": update_id, "now": now, "added": json.dumps(changes.added), "read": messages_read,
           "revised": json.dumps(changes.revised), "retired": json.dumps(changes.retired),
           "discarded": discarded})


def drop_from_held(conn, bot_id: str, user_id: str, memory_id: str, said: list[str]) -> None:
    """A memory deleted for good leaves none of its wordings (``said``) behind in an update on hold."""
    def stays(change: dict[str, Any]) -> bool:
        return change.get("id") != memory_id and not (
            "id" not in change and any(memories.alike(change["what"], s) >= ALREADY_KEPT for s in said))

    for row in conn.execute(text(f"SELECT id, held FROM {TABLE} WHERE bot_id = :b AND lower(user_id) = :u"
                                 " AND held IS NOT NULL FOR UPDATE"),
                            {"b": bot_id, "u": memories.person_key(user_id)}).all():
        left = {k: [c for c in v if stays(c)] if k in ("revise", "drop", "add") else v
                for k, v in row.held.items()}
        if left != row.held:
            conn.execute(text(f"UPDATE {TABLE} SET held = CAST(:held AS jsonb) WHERE id = :id"),
                         {"id": row.id, "held": json.dumps(left)})


def _forget_deleted(conn, bot_id: str, user_id: str) -> None:
    """Let go of what was deleted for good once every chat from before then has been read."""
    key = memories.person_key(user_id)
    read = [read_through(conn, bot_id, user) or 0.0 for user in people(conn, bot_id)
            if memories.person_key(user) == key]
    if read:
        memories.forget_deleted(conn, bot_id, user_id, min(read))


def _message_ids(cited: set[int], stretch: Stretch) -> list[str]:
    return [stretch.lines[n - 1][0] for n in sorted(cited)]


def _changed_that_day(conn, held: Claim) -> dict[str, set[str]]:
    """What earlier parts of the same long day already changed."""
    out: dict[str, set[str]] = {"revised": set(), "retired": set()}
    for row in conn.execute(text(f"SELECT revised, retired FROM {TABLE} WHERE bot_id = :b AND user_id = :u"
                                 " AND day = :day AND status = 'done'"),
                            {"b": held.bot_id, "u": held.user_id, "day": held.stretch.day}):
        out["revised"] |= set(row.revised)
        out["retired"] |= set(row.retired)
    return out


def _new(conn, held: Claim, ids: set[str]) -> set[str]:
    """Those of ``ids`` first kept within :data:`NEW_DAYS` of the day being read, however often reworded since."""
    since = held.stretch.ends - timedelta(days=NEW_DAYS)
    rows = conn.execute(text(f"SELECT id, told_at, old_versions -> 0 AS first FROM {memories.TABLE}"
                             " WHERE bot_id = :b AND user_id = :u AND id = ANY(:ids)"),
                        {"b": held.bot_id, "u": memories.person_key(held.user_id), "ids": list(ids)})
    # Wordings kept before TASK-4090 have no date: those memories aren't new.
    first_told = {r.id: r.told_at if r.first is None else r.first.get("told_at") for r in rows}
    return {i for i, told in first_told.items()
            if told and (datetime.fromisoformat(told) if isinstance(told, str) else told) >= since}


def _taken_back(conn,bot_id: str, user_id: str) -> list[str]:
    """What the user had the bot forget or corrected, in every wording it had. It isn't written down again."""
    rows = conn.execute(text(
        f"SELECT what, old_versions FROM {memories.TABLE} WHERE bot_id = :b AND user_id = :u"
        " AND (user_edited OR (status = 'retired' AND retired_by = 'user'))"),
        {"b": bot_id, "u": memories.person_key(user_id)})
    return [said for row in rows for said in (row.what, *(old["what"] for old in row.old_versions))]


# --------------------------------------------------------------------- status

def recent(conn, bot_id: str, user_id: str, limit: int = 60) -> list[dict[str, Any]]:
    """This person's newest updates for the Memories page: what each changed, or why it didn't."""
    return [dict(r) for r in conn.execute(text(
        f"SELECT id, user_id, day, status, attempts, tried_at, retry_at, failing_since, last_error,"
        f" added, revised, retired, finished_at, run_id, messages_read, held, discarded"
        f" FROM {TABLE} WHERE bot_id = :b AND lower(user_id) = :u AND NOT"
        "  (status = 'done' AND from_ts = 0 AND added = '[]'::jsonb)"
        " ORDER BY tried_at DESC, from_ts DESC LIMIT :n"),
        {"b": bot_id, "u": memories.person_key(user_id), "n": limit}).mappings()]


def waiting(conn, bot_id: str, user_id: str, *, now: float) -> dict[str, int]:
    """What the next update has to read: every message, and how many of them the person sent."""
    after = read_through(conn, bot_id, user_id)
    row = conn.execute(text(
        f"SELECT count(*) AS messages, count(*) FILTER (WHERE {SAID_BY_USER}) AS from_you"
        f" FROM messages m WHERE {_in_scope()} AND {_READ}"),
        {"b": bot_id, "u": user_id, "partition": sanitize_table_name(bot_id), "until": now,
         "after": after if after is not None else now - FIRST_DAYS * DAY_SECONDS}).one()
    return {"messages": row.messages, "from_you": row.from_you}


def first_progress(conn, bot_id: str, user_id: str) -> dict[str, int] | None:
    """Which day of the first :data:`FIRST_DAYS` is next, while the first update isn't through them."""
    start = conn.execute(text(f"SELECT through_ts FROM {TABLE} WHERE bot_id = :b AND user_id = :u"
                              " AND from_ts = 0"), {"b": bot_id, "u": user_id}).scalar()
    if start is None:
        return None
    read = read_through(conn, bot_id, user_id)
    ahead = next_said(conn, bot_id, user_id, read if read is not None else start, start + FIRST_DAYS * DAY_SECONDS)
    return None if ahead is None else {"day": min(int((ahead - start) // DAY_SECONDS) + 1, FIRST_DAYS),
                                       "days": FIRST_DAYS}


def last_saved(conn, bot_id: str, user_id: str) -> float | None:
    """When the bot last put something about this person in its memory, at night or when told to."""
    return conn.execute(text(f"""
        SELECT greatest(
            (SELECT max(finished_at) FROM {TABLE} WHERE bot_id = :b AND lower(user_id) = :u AND status = 'done'
                AND NOT (added = '[]'::jsonb AND revised = '[]'::jsonb AND retired = '[]'::jsonb)),
            (SELECT EXTRACT(EPOCH FROM max(created_at)) FROM {memories.TABLE} WHERE bot_id = :b AND user_id = :u))
    """), {"b": bot_id, "u": memories.person_key(user_id)}).scalar()


def nights_failed(update: dict[str, Any]) -> int:
    """How many nights running an unfinished update has failed; 2 as soon as :func:`failing` counts it."""
    lasted = float(update["tried_at"]) - float(update["failing_since"] or update["tried_at"])
    return 1 + int((lasted + DAY_SECONDS - TWO_NIGHTS_SECONDS) // DAY_SECONDS)


def take_alert(conn, update_id: str, *, now: float) -> str | None:
    """Mark that the user is being told about two failed nights. Its status, or None when that isn't due."""
    return conn.execute(text(
        f"UPDATE {TABLE} SET alerted_at = :now WHERE id = :id AND alerted_at IS NULL"
        " AND status IN ('waiting', 'refused') AND tried_at - failing_since >= :nights RETURNING status"),
        {"id": update_id, "now": now, "nights": TWO_NIGHTS_SECONDS}).scalar()


def alert_unsent(conn, update_id: str) -> None:
    conn.execute(text(f"UPDATE {TABLE} SET alerted_at = NULL WHERE id = :id"), {"id": update_id})


def failing(conn, *, now: float) -> list[dict[str, Any]]:
    """Updates that failed or were refused on two nights running, and are still being tried."""
    return [dict(r) for r in conn.execute(text(
        f"SELECT bot_id, user_id, status, last_error, failing_since FROM {TABLE}"
        " WHERE failing_since IS NOT NULL AND status <> 'done' AND tried_at - failing_since >= :nights"
        " AND tried_at >= :now - 2 * :day ORDER BY bot_id, user_id"),
        {"nights": TWO_NIGHTS_SECONDS, "now": now, "day": DAY_SECONDS}).mappings()]
