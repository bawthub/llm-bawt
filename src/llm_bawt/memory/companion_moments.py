"""Companion memory layer 3: significant moments (TASK-2725 step 4).

A moment is an episode a close friend would still remember a year later: a
loss, a milestone, a struggle, a joy, a disclosure, or a thread left open. It
carries when it happened and how it felt. Moments belong to one companion bot
and the one person who told it (``user_id``, lower case), and never write to the user's profile: an episode is not a defining trait.

Extraction runs on each summarization job run, reading the turns since the
bot's last pass (TASK-2935; it used to wait for a new summary, which a light
chat bot rarely produces). Recall into the prompt is companion_recall.

The same model call also names lasting facts about the user (a pet's name,
their job). Those are not moments: they go to the user's profile as
candidates, and profile curation decides what becomes live (TASK-2935).
"""
from __future__ import annotations

import json
import logging
import re
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any

from sqlalchemy import inspect, text

from ..utils.bot_partition import sanitize_table_name, storage_id_sql

logger = logging.getLogger(__name__)

TABLE = "companion_moments"
PROMPT_KEY = "companion.moments.extract"
KINDS = ("life_event", "loss", "milestone", "struggle", "joy", "disclosure", "open_thread")
SENSITIVITY = ("normal", "tender")
MIN_SIGNIFICANCE = 6  # proposal 3.2: a moment a friend remembers a year later
MAX_PER_SUMMARY = 5
MAX_TRANSCRIPT_CHARS = 24000
# TASK-2935: where each bot's extraction pass got to.
CURSOR_TABLE = "companion_moment_cursors"
FIRST_PASS_LOOKBACK = timedelta(days=7)
MAX_WINDOWS_PER_RUN = 8
# A user turn still unread this long after it was said means extraction stopped.
EXTRACTION_GRACE = timedelta(hours=3)
# Profile candidates from the same call (TASK-2935).
PROFILE_CATEGORIES = ("fact", "preference", "interest", "communication")
PROFILE_KEY = re.compile(r"^[a-z][a-z0-9_]{0,59}$")
MIN_PROFILE_CONFIDENCE = 0.6
MAX_PROFILE_PER_WINDOW = 5
# Moments already held, shown to the model so a told moment isn't kept twice.
MAX_KNOWN = 20


@dataclass(frozen=True)
class ProfileFact:
    category: str
    key: str
    value: str
    confidence: float


@dataclass(frozen=True)
class Moment:
    what: str
    kind: str
    significance: int
    valence: float
    arousal: float
    sensitivity: str
    when_happened: date | None
    follow_up_after: date | None


def _date(value: Any) -> date | None:
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value.strip()):
        return None
    try:
        return date.fromisoformat(value.strip())
    except ValueError:
        return None


def _clamp(value: Any, low: float, high: float, default: float) -> float:
    try:
        return max(low, min(high, float(value)))
    except (TypeError, ValueError):
        return default


def parse_moments(raw: str | None) -> list[Moment]:
    """Validate the model's JSON. Anything malformed or insignificant is dropped."""
    from .summarization import _extract_json_object

    doc = _extract_json_object(raw or "")
    items = doc.get("moments") if isinstance(doc, dict) else None
    if not isinstance(items, list):
        return []
    moments: list[Moment] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        what = " ".join(str(item.get("what") or "").split())
        kind = str(item.get("kind") or "").strip().lower()
        significance = int(_clamp(item.get("significance"), 1, 10, 0))
        if not what or kind not in KINDS or significance < MIN_SIGNIFICANCE:
            continue
        sensitivity = str(item.get("sensitivity") or "normal").strip().lower()
        moments.append(Moment(
            what=what[:500],
            kind=kind,
            significance=significance,
            valence=_clamp(item.get("valence"), -1.0, 1.0, 0.0),
            arousal=_clamp(item.get("arousal"), 0.0, 1.0, 0.5),
            sensitivity=sensitivity if sensitivity in SENSITIVITY else "normal",
            when_happened=_date(item.get("when_happened")),
            follow_up_after=_date(item.get("follow_up_after")),
        ))
    moments.sort(key=lambda m: -m.significance)
    return moments[:MAX_PER_SUMMARY]


def answered(raw: str | None) -> bool:
    """Whether the model replied with the extraction object the prompt asks for.

    That needs a ``moments`` list (empty is a real "nothing here") and, when
    present, a ``profile`` list. Any other object, such as an error payload,
    is a failed call.
    """
    from .summarization import _extract_json_object

    doc = _extract_json_object(raw or "")
    return (isinstance(doc, dict) and isinstance(doc.get("moments"), list)
            and isinstance(doc.get("profile", []), list))


def parse_profile(raw: str | None) -> list[ProfileFact]:
    """Lasting user facts from the same reply. Malformed or unsure ones are dropped."""
    from .summarization import _extract_json_object

    doc = _extract_json_object(raw or "")
    items = doc.get("profile") if isinstance(doc, dict) else None
    if not isinstance(items, list):
        return []
    facts: list[ProfileFact] = []
    seen: set[tuple[str, str]] = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        category = str(item.get("category") or "").strip().lower()
        key = str(item.get("key") or "").strip().lower()
        value = " ".join(str(item.get("value") or "").split())
        confidence = _clamp(item.get("confidence"), 0.0, 1.0, 0.0)
        if (category not in PROFILE_CATEGORIES or not PROFILE_KEY.match(key) or not value
                or confidence < MIN_PROFILE_CONFIDENCE or (key, value.lower()) in seen):
            continue
        seen.add((key, value.lower()))
        facts.append(ProfileFact(category, key, value[:300], confidence))
    facts.sort(key=lambda f: -f.confidence)
    return facts[:MAX_PROFILE_PER_WINDOW]


def known_lines(conn, bot_id: str, user_id: str) -> str:
    """The most recent active moments this person told the bot, one per line, for the prompt."""
    rows = conn.execute(text(
        f"SELECT what FROM {TABLE} WHERE bot_id=:b AND user_id=:u AND status='active' "
        "ORDER BY told_at DESC LIMIT :n"), {"b": bot_id, "u": user_id, "n": MAX_KNOWN}).all()
    return "\n".join(f"- {row[0]}" for row in rows) or "(none yet)"


def _key(what: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", what.lower()).strip()


# --------------------------------------------------------------------------- store

def ensure_schema(conn) -> None:
    conn.execute(text(f"""
        CREATE TABLE IF NOT EXISTS {TABLE} (
            bot_id VARCHAR(64) NOT NULL,
            id VARCHAR(36) NOT NULL,
            user_id VARCHAR(100),
            what TEXT NOT NULL,
            kind VARCHAR(16) NOT NULL,
            when_happened DATE,
            told_at TIMESTAMP NOT NULL,
            significance SMALLINT NOT NULL,
            valence REAL NOT NULL DEFAULT 0,
            arousal REAL NOT NULL DEFAULT 0.5,
            sensitivity VARCHAR(8) NOT NULL DEFAULT 'normal',
            follow_up_after DATE,
            last_mentioned_at TIMESTAMP,
            mention_count INTEGER NOT NULL DEFAULT 0,
            status VARCHAR(8) NOT NULL DEFAULT 'active',
            source_summary_id VARCHAR(36),
            source_message_ids JSONB,
            origin VARCHAR(8) NOT NULL DEFAULT 'summary',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (bot_id, id)
        )
    """))
    # Catalog-checked so restarts take no SHARE/ACCESS EXCLUSIVE lock (TASK-3320).
    from ..utils.schema import ensure_columns, ensure_relations
    index_ddl = f"CREATE INDEX IF NOT EXISTS idx_{TABLE}_bot_status ON {TABLE}(bot_id, status, significance)"
    if conn.dialect.name == "postgresql":
        ensure_relations(conn, {f"idx_{TABLE}_bot_status": index_ddl})
    else:
        conn.execute(text(index_ddl))
    conn.execute(text(f"""
        CREATE TABLE IF NOT EXISTS {CURSOR_TABLE} (
            bot_id VARCHAR(64) PRIMARY KEY,
            through_ts DOUBLE PRECISION NOT NULL,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """))
    # TASK-2873: "told" = saved on purpose by the bot's remember tool; older
    # tables gain the column here.
    if conn.dialect.name == "postgresql":
        added = ensure_columns(conn, TABLE, {"origin": ("VARCHAR(8) NOT NULL DEFAULT 'summary'", None),
                                             "user_id": ("VARCHAR(100)", None)})
        if any("user_id" in ddl for ddl in added):
            _assign_users(conn)


def _assign_users(conn) -> None:
    """Give moments kept before ``user_id`` to the person talking when they were told.

    One whose person can't be found stays NULL: no conversation recalls it,
    and the Memories panel still lists it.
    """
    conn.execute(text(f"""
        UPDATE {TABLE} c SET user_id = (
            SELECT lower(COALESCE(CASE WHEN m.author_entity_type='user' THEN m.author_entity_id END, s.user_id))
            FROM messages m LEFT JOIN sessions s ON s.id = m.session_id
            WHERE m.bot_id = {storage_id_sql('c.bot_id')} AND m.role = 'user'
              AND COALESCE(m.author_entity_type, '') <> 'bot'
              AND m.timestamp <= EXTRACT(EPOCH FROM c.told_at AT TIME ZONE 'UTC') + 1
            ORDER BY m.timestamp DESC LIMIT 1)
        WHERE c.user_id IS NULL AND NOT EXISTS (
            -- a window that mixed two people belongs to neither
            SELECT 1 FROM messages m WHERE m.bot_id = {storage_id_sql('c.bot_id')} AND m.role = 'user'
              AND m.author_entity_type = 'user'
              AND m.id IN (SELECT jsonb_array_elements_text(
                  CASE WHEN jsonb_typeof(c.source_message_ids) = 'array'
                       THEN c.source_message_ids ELSE '[]'::jsonb END))
            HAVING count(DISTINCT lower(m.author_entity_id)) > 1)
    """))


def load(conn, bot_id: str) -> list[dict[str, Any]]:
    return [dict(r) for r in conn.execute(text(
        f"SELECT * FROM {TABLE} WHERE bot_id=:b ORDER BY told_at"), {"b": bot_id}).mappings()]


def store(conn, bot_id: str, user_id: str, moments: list[Moment], *, told_at: datetime,
          source_summary_id: str | None, source_message_ids: list[str]) -> int:
    """Insert moments not already held for this bot and person (same summary or same wording)."""
    existing = conn.execute(text(
        f"SELECT what, source_summary_id FROM {TABLE} WHERE bot_id=:b AND user_id=:u"),
        {"b": bot_id, "u": user_id}).all()
    if source_summary_id and any(row[1] == source_summary_id for row in existing):
        return 0
    seen = {_key(row[0]) for row in existing}
    written = 0
    for m in moments:
        if _key(m.what) in seen:
            continue
        seen.add(_key(m.what))
        conn.execute(text(f"""
            INSERT INTO {TABLE} (bot_id, id, user_id, what, kind, when_happened, told_at, significance,
                valence, arousal, sensitivity, follow_up_after, source_summary_id, source_message_ids)
            VALUES (:b, :id, :u, :what, :kind, :when, :told, :sig, :val, :aro, :sens, :fup, :sid, :mids)
        """), {"b": bot_id, "id": str(uuid.uuid4()), "u": user_id, "what": m.what, "kind": m.kind,
               "when": m.when_happened, "told": told_at, "sig": m.significance,
               "val": m.valence, "aro": m.arousal, "sens": m.sensitivity,
               "fup": m.follow_up_after, "sid": source_summary_id,
               "mids": json.dumps(source_message_ids)})
        written += 1
    return written


TOLD_SIGNIFICANCE = 7  # told on purpose: kept, but below a loss or milestone


def remember(conn, bot_id: str, user_id: str, moment: Moment, *, told_at: datetime) -> tuple[str, bool]:
    """Save a moment the bot was told to keep (TASK-2873). Returns (id, created).

    A moment with the same wording already held (any status) is returned as is,
    so a repeated "remember this" never doubles a row or revives a muted one.
    """
    key = _key(moment.what)
    for row in conn.execute(text(f"SELECT id, what FROM {TABLE} WHERE bot_id=:b AND user_id=:u"),
                            {"b": bot_id, "u": user_id}).all():
        if _key(row[1]) == key:
            return row[0], False
    moment_id = str(uuid.uuid4())
    conn.execute(text(f"""
        INSERT INTO {TABLE} (bot_id, id, user_id, what, kind, when_happened, told_at, significance,
            valence, arousal, sensitivity, follow_up_after, origin)
        VALUES (:b, :id, :u, :what, :kind, :when, :told, :sig, :val, :aro, :sens, :fup, 'told')
    """), {"b": bot_id, "id": moment_id, "u": user_id, "what": moment.what, "kind": moment.kind,
           "when": moment.when_happened, "told": told_at, "sig": moment.significance,
           "val": moment.valence, "aro": moment.arousal, "sens": moment.sensitivity,
           "fup": moment.follow_up_after})
    return moment_id, True


# --------------------------------------------------------------------------- manage (step 7)

STATUSES = ("active", "muted", "resolved")
LIST_COLUMNS = ("id", "what", "kind", "when_happened", "told_at", "significance", "sensitivity",
                "follow_up_after", "last_mentioned_at", "mention_count", "status")


def list_for_panel(conn, bot_id: str) -> list[dict[str, Any]]:
    """Every moment this bot holds, newest told first, for the Memories panel."""
    if conn.execute(text("SELECT to_regclass(:t)"), {"t": TABLE}).scalar() is None:
        return []
    return [dict(r) for r in conn.execute(text(
        f"SELECT {', '.join(LIST_COLUMNS)} FROM {TABLE} WHERE bot_id=:b "
        "ORDER BY told_at DESC, id"), {"b": bot_id}).mappings()]


def update(conn, bot_id: str, moment_id: str, *, what: str | None = None,
           status: str | None = None) -> dict[str, Any] | None:
    """Edit a moment's wording and/or status. Returns the updated row, or None if absent."""
    sets, params = ["updated_at=CURRENT_TIMESTAMP"], {"b": bot_id, "id": moment_id}
    if what is not None:
        sets.append("what=:what")
        params["what"] = what
    if status is not None:
        sets.append("status=:status")
        params["status"] = status
    row = conn.execute(text(
        f"UPDATE {TABLE} SET {', '.join(sets)} WHERE bot_id=:b AND id=:id "
        f"RETURNING {', '.join(LIST_COLUMNS)}"), params).mappings().first()
    return dict(row) if row else None


def forget(conn, bot_id: str, moment_id: str) -> bool:
    return conn.execute(text(f"DELETE FROM {TABLE} WHERE bot_id=:b AND id=:id"),
                        {"b": bot_id, "id": moment_id}).rowcount > 0


def _new_turns(conn, messages_table: str, bot_id: str, after: float) -> list[dict[str, Any]]:
    """The user's and the bot's turns after ``after``, oldest first.

    ``user_id`` on each is the person in that conversation: a user turn's
    author, and for a reply whoever last spoke in the same session.
    Recalled rows and messages another bot sent in the user's place are not
    the user talking, so they never become the user's moments.
    """
    turns = [dict(r) for r in conn.execute(text(
        "SELECT m.id, m.role, m.content, m.timestamp, m.session_id, s.user_id, "
        "CASE WHEN m.role='user' AND m.author_entity_type='user' THEN m.author_entity_id END AS author "
        f"FROM {messages_table} m LEFT JOIN sessions s ON s.id = m.session_id "
        "WHERE m.bot_id=:b AND m.timestamp > :after AND m.role IN ('user', 'assistant') "
        "AND NOT COALESCE(m.recalled_history, FALSE) "
        "AND NOT (m.role='user' AND COALESCE(m.author_entity_type, '')='bot') "
        "ORDER BY m.timestamp, m.id"), {"b": sanitize_table_name(bot_id), "after": after}).mappings()]
    speakers: dict[Any, str | None] = {}
    for turn in turns:
        session, person = turn["session_id"], person_key(turn.pop("author"))
        if person is None:
            person = speakers.get(session) or person_key(turn["user_id"])
        speakers[session] = turn["user_id"] = person
    return turns


def person_key(user_id: Any) -> str | None:
    """How a person is stored on companion memories; None when unknown."""
    return str(user_id or "").strip().lower() or None


def _chunks(turns: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Split turns into consecutive one-person windows that fit one extraction prompt."""
    chunks: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    size = 0
    for turn in turns:
        cost = len(_line(turn)) + 1
        if current and (size + cost > MAX_TRANSCRIPT_CHARS
                        or turn["user_id"] != current[-1]["user_id"]):
            chunks.append(current)
            current, size = [], 0
        current.append(turn)
        size += cost
    if current:
        chunks.append(current)
    return chunks


def _line(turn: dict[str, Any]) -> str:
    return f"{turn['role']}: {(turn['content'] or '').strip()}"[:MAX_TRANSCRIPT_CHARS]


def lagging_bots(conn, *, now: datetime, grace: timedelta = EXTRACTION_GRACE) -> list[dict[str, Any]]:
    """Companion bots whose user turns have waited past ``grace`` unread (TASK-2935).

    A user turn the extraction pass should have read by now means moments
    stopped being kept: the job isn't running, the model keeps failing, or the
    pass broke. Served on the maintenance health endpoint so it rings the bell.
    """
    from .message_store import MESSAGES_PARENT

    tables = inspect(conn)
    if not tables.has_table("runtime_settings"):
        return []
    bots = [row[0] for row in conn.execute(text(
        "SELECT scope_id FROM runtime_settings WHERE scope_type='bot' "
        "AND key='companion_memory' AND CAST(value_json AS TEXT)='true'"))]
    if not bots:
        return []
    has_cursors = tables.has_table(CURSOR_TABLE)
    cutoff = now.timestamp() - grace.total_seconds()
    lagging = []
    for bot_id in sorted(bots):
        cursor = get_cursor(conn, bot_id) if has_cursors else None
        waiting = conn.execute(text(
            f"SELECT min(timestamp) FROM {MESSAGES_PARENT} WHERE bot_id=:b AND role='user' "
            "AND NOT COALESCE(recalled_history, FALSE) AND COALESCE(author_entity_type, '')<>'bot' "
            "AND timestamp > :after AND timestamp < :cutoff"),
            {"b": sanitize_table_name(bot_id), "after": max(cursor or 0.0, now.timestamp() - FIRST_PASS_LOOKBACK.total_seconds()),
             "cutoff": cutoff}).scalar()
        if waiting is not None:
            lagging.append({"bot_id": bot_id, "oldest_unread": datetime.fromtimestamp(
                float(waiting), tz=UTC).isoformat(timespec="seconds"), "cursor": cursor})
    return lagging


def has_unread(conn, bot_id: str) -> bool:
    """Whether a bot's moment pass has turns left to read past its cursor.

    The summarization job only runs on fresh conversation, so a window kept
    after a failed call, or a backlog past MAX_WINDOWS_PER_RUN, would wait
    for the user's next message without this. A bot with no cursor yet has
    never had a pass; its first pass stores its lower bound as the cursor.
    """
    from .message_store import MESSAGES_PARENT

    if not inspect(conn).has_table(CURSOR_TABLE):
        return False
    cursor = get_cursor(conn, bot_id)
    if cursor is None:
        return False
    return conn.execute(text(
        f"SELECT 1 FROM {MESSAGES_PARENT} WHERE bot_id=:b AND timestamp > :after "
        "AND role IN ('user', 'assistant') AND NOT COALESCE(recalled_history, FALSE) "
        "AND NOT (role='user' AND COALESCE(author_entity_type, '')='bot') LIMIT 1"),
        {"b": sanitize_table_name(bot_id), "after": float(cursor)}).first() is not None


def get_cursor(conn, bot_id: str) -> float | None:
    return conn.execute(text(f"SELECT through_ts FROM {CURSOR_TABLE} WHERE bot_id=:b"),
                        {"b": bot_id}).scalar()


def _set_cursor(conn, bot_id: str, through: float) -> None:
    conn.execute(text(f"DELETE FROM {CURSOR_TABLE} WHERE bot_id=:b"), {"b": bot_id})
    conn.execute(text(f"INSERT INTO {CURSOR_TABLE} (bot_id, through_ts) VALUES (:b, :t)"),
                 {"b": bot_id, "t": through})


# --------------------------------------------------------------------------- LLM

def ask_model(client: Any, config: Any, bot_id: str, transcript: str, told_on: date,
              known: str = "(none yet)") -> str | None:
    from ..models.message import Message
    from ..prompt_registry import PromptResolver
    from ..prompt_text import prompt_text

    prompt = PromptResolver(config).render(
        key=PROMPT_KEY, variables={"today": told_on.isoformat(), "conversation": transcript,
                                   "known": known},
        scope_type="bot", scope_id=bot_id)
    try:
        return client.query(
            messages=[Message(role="system", content=prompt_text("companion.moments.system", config=config)),
                      Message(role="user", content=prompt)],
            max_tokens=1200, temperature=0.2, plaintext_output=True, stream=False,
        )
    except Exception as e:  # noqa: BLE001
        logger.error("Companion moment extraction failed for %s: %s", bot_id, e)
        return None


def extract_new_turns(engine: Any, messages_table: str, bot_id: str,
                      ask: Callable[[str, date, str], str | None], *, now: datetime,
                      add_profile: Callable[[str, list[ProfileFact], str], int] | None = None,
                      ) -> dict[str, Any]:
    """Extract moments from the turns since this bot's last pass (TASK-2935).

    Runs on every summarization job run that sees new conversation, so a
    moment is kept within one job interval instead of waiting until its turns
    overflow the context and get summarized. A bot's first pass reads back
    FIRST_PASS_LOOKBACK. The cursor advances one window at a time, only after
    the model answered, so a failed call is retried on the next run.

    ``add_profile(user_id, facts, source_message_id)`` records the lasting
    user facts the same reply named. Turns whose person isn't known are
    passed over: a memory nobody owns could never be recalled.
    """
    stats: dict[str, Any] = {"windows": 0, "moments": 0, "profile": 0, "failed": 0}
    with engine.connect() as conn:
        ensure_schema(conn)
        conn.commit()
        cursor = get_cursor(conn, bot_id)
        if cursor is None:
            # Persist the first pass's lower bound, so a first window that
            # fails still shows as unread and wakes the next run.
            cursor = now.timestamp() - FIRST_PASS_LOOKBACK.total_seconds()
            _set_cursor(conn, bot_id, cursor)
            conn.commit()
        turns = _new_turns(conn, messages_table, bot_id, float(cursor))
    for window in _chunks(turns)[:MAX_WINDOWS_PER_RUN]:
        user_id = window[0]["user_id"]
        if user_id is None:
            with engine.begin() as conn:
                _set_cursor(conn, bot_id, float(window[-1]["timestamp"]))
            continue
        told_at = datetime.fromtimestamp(float(window[-1]["timestamp"]), tz=UTC)
        with engine.connect() as conn:
            known = known_lines(conn, bot_id, user_id)
        raw = ask("\n".join(_line(t) for t in window), told_at.date(), known)
        # An empty or non-JSON reply is a failed call, not "nothing here":
        # advancing past it would lose the window for good.
        if not answered(raw):
            stats["failed"] += 1
            logger.warning("Companion moment extraction for %s got no JSON reply; "
                           "window kept for the next run", bot_id)
            break
        moments = parse_moments(raw)
        stats["windows"] += 1
        facts = parse_profile(raw)
        if facts and add_profile is not None:
            # A failed profile write is logged and skipped; it never holds
            # the moment cursor back.
            try:
                stats["profile"] += add_profile(user_id, facts, str(window[-1]["id"]))
            except Exception as e:  # noqa: BLE001
                logger.warning("Companion profile candidates failed for %s: %s", bot_id, e)
        with engine.connect() as conn:
            if moments:
                stats["moments"] += store(conn, bot_id, user_id, moments, told_at=told_at.replace(tzinfo=None),
                                          source_summary_id=None,
                                          source_message_ids=[str(t["id"]) for t in window])
            _set_cursor(conn, bot_id, float(window[-1]["timestamp"]))
            conn.commit()
    with engine.connect() as conn:
        through = get_cursor(conn, bot_id)
    if through is not None:
        stats["through"] = datetime.fromtimestamp(float(through), tz=UTC).isoformat()
    return stats
