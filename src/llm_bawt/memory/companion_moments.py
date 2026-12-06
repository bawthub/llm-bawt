"""Companion memory layer 3: significant moments (TASK-2725 step 4).

A moment is an episode a close friend would still remember a year later: a
loss, a milestone, a struggle, a joy, a disclosure, or a thread left open. It
carries when it happened and how it felt. Moments belong to one companion bot
and never write to the user's profile: an episode is not a defining trait.

Extraction runs after the summarization job writes a new summary, reading the
summary's source turns. Recall into the prompt is a later step.
"""
from __future__ import annotations

import json
import logging
import re
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any

from sqlalchemy import text

logger = logging.getLogger(__name__)

TABLE = "companion_moments"
PROMPT_KEY = "companion.moments.extract"
KINDS = ("life_event", "loss", "milestone", "struggle", "joy", "disclosure", "open_thread")
SENSITIVITY = ("normal", "tender")
MIN_SIGNIFICANCE = 6  # proposal 3.2: a moment a friend remembers a year later
MAX_PER_SUMMARY = 5
MAX_TRANSCRIPT_CHARS = 24000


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


def _key(what: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", what.lower()).strip()


# --------------------------------------------------------------------------- store

def ensure_schema(conn) -> None:
    conn.execute(text(f"""
        CREATE TABLE IF NOT EXISTS {TABLE} (
            bot_id VARCHAR(64) NOT NULL,
            id VARCHAR(36) NOT NULL,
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
    conn.execute(text(
        f"CREATE INDEX IF NOT EXISTS idx_{TABLE}_bot_status ON {TABLE}(bot_id, status, significance)"))
    # TASK-2873: "told" = saved on purpose by the bot's remember tool; older
    # tables gain the column here.
    if conn.dialect.name == "postgresql":
        conn.execute(text(
            f"ALTER TABLE {TABLE} ADD COLUMN IF NOT EXISTS origin VARCHAR(8) NOT NULL DEFAULT 'summary'"))


def load(conn, bot_id: str) -> list[dict[str, Any]]:
    return [dict(r) for r in conn.execute(text(
        f"SELECT * FROM {TABLE} WHERE bot_id=:b ORDER BY told_at"), {"b": bot_id}).mappings()]


def store(conn, bot_id: str, moments: list[Moment], *, told_at: datetime,
          source_summary_id: str | None, source_message_ids: list[str]) -> int:
    """Insert moments not already held for this bot (same summary or same wording)."""
    existing = conn.execute(text(
        f"SELECT what, source_summary_id FROM {TABLE} WHERE bot_id=:b"), {"b": bot_id}).all()
    if source_summary_id and any(row[1] == source_summary_id for row in existing):
        return 0
    seen = {_key(row[0]) for row in existing}
    written = 0
    for m in moments:
        if _key(m.what) in seen:
            continue
        seen.add(_key(m.what))
        conn.execute(text(f"""
            INSERT INTO {TABLE} (bot_id, id, what, kind, when_happened, told_at, significance,
                valence, arousal, sensitivity, follow_up_after, source_summary_id, source_message_ids)
            VALUES (:b, :id, :what, :kind, :when, :told, :sig, :val, :aro, :sens, :fup, :sid, :mids)
        """), {"b": bot_id, "id": str(uuid.uuid4()), "what": m.what, "kind": m.kind,
               "when": m.when_happened, "told": told_at, "sig": m.significance,
               "val": m.valence, "aro": m.arousal, "sens": m.sensitivity,
               "fup": m.follow_up_after, "sid": source_summary_id,
               "mids": json.dumps(source_message_ids)})
        written += 1
    return written


TOLD_SIGNIFICANCE = 7  # told on purpose: kept, but below a loss or milestone


def remember(conn, bot_id: str, moment: Moment, *, told_at: datetime) -> tuple[str, bool]:
    """Save a moment the bot was told to keep (TASK-2873). Returns (id, created).

    A moment with the same wording already held (any status) is returned as is,
    so a repeated "remember this" never doubles a row or revives a muted one.
    """
    key = _key(moment.what)
    for row in conn.execute(text(f"SELECT id, what FROM {TABLE} WHERE bot_id=:b"),
                            {"b": bot_id}).all():
        if _key(row[1]) == key:
            return row[0], False
    moment_id = str(uuid.uuid4())
    conn.execute(text(f"""
        INSERT INTO {TABLE} (bot_id, id, what, kind, when_happened, told_at, significance,
            valence, arousal, sensitivity, follow_up_after, origin)
        VALUES (:b, :id, :what, :kind, :when, :told, :sig, :val, :aro, :sens, :fup, 'told')
    """), {"b": bot_id, "id": moment_id, "what": moment.what, "kind": moment.kind,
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


def _transcript(conn, messages_table: str, message_ids: list[str]) -> str:
    if not message_ids:
        return ""
    rows = conn.execute(text(
        f"SELECT role, content, timestamp FROM {messages_table} "
        "WHERE id = ANY(:ids) AND role IN ('user', 'assistant') ORDER BY timestamp"),
        {"ids": list(message_ids)}).mappings()
    lines = [f"{r['role']}: {(r['content'] or '').strip()}" for r in rows]
    return "\n".join(lines)[-MAX_TRANSCRIPT_CHARS:]


# --------------------------------------------------------------------------- LLM

def ask_model(client: Any, config: Any, bot_id: str, transcript: str, told_on: date) -> str | None:
    from ..models.message import Message
    from ..prompt_registry import PromptResolver

    prompt = PromptResolver(config).render(
        key=PROMPT_KEY, variables={"today": told_on.isoformat(), "conversation": transcript},
        scope_type="bot", scope_id=bot_id)
    try:
        return client.query(
            messages=[Message(role="system", content="You return only valid JSON."),
                      Message(role="user", content=prompt)],
            max_tokens=800, temperature=0.2, plaintext_output=True, stream=False,
        )
    except Exception as e:  # noqa: BLE001
        logger.error("Companion moment extraction failed for %s: %s", bot_id, e)
        return None


def extract_from_summaries(engine: Any, messages_table: str, bot_id: str,
                           results: list[dict], ask: Callable[[str, date], str | None]) -> dict[str, int]:
    """Extract moments from each newly created summary's source turns."""
    stats = {"summaries": 0, "moments": 0}
    with engine.connect() as conn:
        ensure_schema(conn)
        conn.commit()
    for result in results:
        if not result.get("created") or not result.get("message_ids"):
            continue
        with engine.connect() as conn:
            transcript = _transcript(conn, messages_table, result["message_ids"])
        if not transcript:
            continue
        told_at = datetime.fromtimestamp(float(result.get("session_end") or 0), tz=UTC)
        moments = parse_moments(ask(transcript, told_at.date()))
        stats["summaries"] += 1
        if not moments:
            continue
        with engine.connect() as conn:
            stats["moments"] += store(conn, bot_id, moments, told_at=told_at.replace(tzinfo=None),
                                      source_summary_id=result.get("summary_id"),
                                      source_message_ids=[str(i) for i in result["message_ids"]])
            conn.commit()
    return stats
