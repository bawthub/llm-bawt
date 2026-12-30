"""The one side chat beside a bot's main conversation (TASK-3887).

A side chat is an ordinary archived ``sessions`` row whose metadata names the
main session it was opened from (:data:`SIDE_OF`). Its turns run in the side
lane (``turn_admission.SIDE_LANE``), so they never queue behind, steer or stop
the main conversation. Its first turn forks the main session's provider
transcript; later turns resume the side's own. Queued deliveries, wake-ups and
``/new`` belong to main and never bind a side session.
"""
from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from sqlalchemy import bindparam, text

from ..delivery.turn_admission import SIDE_LANE, classify_target
from ..memory.cut_off_text import as_model_reads
from ..memory.speaker_attribution import TOOL, named_label, speaker_of
from ..utils.bot_lock import lock_target
from ..utils.temporal import iso_utc
from ..prompts.text import prompt_text

logger = logging.getLogger(__name__)

#: ``sessions.session_metadata`` keys.
SIDE_OF = "side_of"
SIDE_ENDED_AT = "side_ended_at"
#: Set at the end: main may still lack what was said (see ``session_lifecycle.side_chat_carry``).
SIDE_OWED = "side_owed"
_PIN = "system_prompt_pin"

SIDE_NOTICE_KEY = "agents.side_chat_notice"


class SideChatRefused(ValueError):
    """A side chat request that cannot run now; ``str()`` is the reason code."""

    status_code = 409


def metadata_of(value: Any) -> dict:
    """Session metadata as a dict (a JSON string on SQLite)."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return {}
    return dict(value) if isinstance(value, Mapping) else {}


def side_state(conn, session_id: str | None) -> str | None:
    """``"open"`` or ``"ended"`` for a side session, None for any other."""
    if not session_id:
        return None
    meta = metadata_of(conn.execute(
        text("SELECT session_metadata FROM sessions WHERE id=:id"), {"id": session_id},
    ).scalar_one_or_none())
    if not meta.get(SIDE_OF):
        return None
    return "ended" if meta.get(SIDE_ENDED_AT) else "open"


def read_side_state(engine, session_id: str | None) -> str | None:
    """:func:`side_state` on its own connection."""
    if engine is None or not (session_id or "").strip():
        return None
    with engine.connect() as conn:
        return side_state(conn, session_id.strip())


_SIDE_IDS = text(
    "SELECT id, session_metadata FROM sessions WHERE id IN :ids"
).bindparams(bindparam("ids", expanding=True))


def side_session_ids(conn, session_ids: Iterable[str | None]) -> set[str]:
    """Which of these sessions are side chats."""
    ids = sorted({str(i) for i in session_ids if i})
    if not ids:
        return set()
    return {str(row["id"]) for row in conn.execute(_SIDE_IDS, {"ids": ids}).mappings()
            if metadata_of(row["session_metadata"]).get(SIDE_OF)}


def read_side_ids(engine, session_ids: Iterable[str | None]) -> set[str]:
    """:func:`side_session_ids` for display reads: a failure labels nothing."""
    ids = [i for i in session_ids if i]
    if engine is None or not ids:
        return set()
    try:
        with engine.connect() as conn:
            return side_session_ids(conn, ids)
    except Exception:
        logger.warning("side chat labels unavailable", exc_info=True)
        return set()


def _sides(conn, bot_id: str, user_id: str) -> list[dict]:
    pattern = "session_metadata ->> 'side_of' IS NOT NULL" if conn.dialect.name == "postgresql" \
        else "session_metadata LIKE '%side_of%'"
    rows = conn.execute(text(f"""
        SELECT id, bot_id, user_id, started_at, session_metadata FROM sessions
        WHERE bot_id=:bot AND user_id=:user AND status <> 'deleted' AND {pattern}
        ORDER BY started_at DESC, id DESC LIMIT 20
    """), {"bot": bot_id, "user": user_id}).mappings().all()
    return [{**row, "meta": metadata_of(row["session_metadata"])} for row in rows]


def _open_row(conn, bot_id: str, user_id: str) -> dict | None:
    return next((row for row in _sides(conn, bot_id, user_id)
                 if not row["meta"].get(SIDE_ENDED_AT)), None)


def side_running(conn, bot_id: str) -> bool:
    return not classify_target(conn, bot_id, exclude_turn_id=None, lane=SIDE_LANE).idle


def _view(row: Mapping[str, Any], *, running: bool) -> dict:
    ended = row["meta"].get(SIDE_ENDED_AT)
    return {
        "session_id": str(row["id"]), "bot_id": row["bot_id"], "user_id": row["user_id"],
        "status": "ended" if ended else "open", "running": running and not ended,
        "parent_session_id": row["meta"].get(SIDE_OF),
        "started_at": iso_utc(row["started_at"]), "ended_at": ended or None,
    }


def get_side(engine, bot_id: str, user_id: str) -> dict | None:
    """The open side chat, or None."""
    with engine.connect() as conn:
        row = _open_row(conn, bot_id, user_id)
        return _view(row, running=side_running(conn, bot_id)) if row else None


def recent_sides(engine, bot_id: str, user_id: str) -> list[dict]:
    """The newest ended side chats, newest first."""
    with engine.connect() as conn:
        return [_view(row, running=False) for row in _sides(conn, bot_id, user_id)
                if row["meta"].get(SIDE_ENDED_AT)]


def _main_session(conn, bot_id: str, user_id: str) -> str:
    read = text("""
        SELECT id FROM sessions WHERE bot_id=:bot AND user_id=:user
          AND status='active' AND ended_at IS NULL ORDER BY started_at DESC LIMIT 1
    """)
    owner = {"bot": bot_id, "user": user_id}
    found = conn.execute(read, owner).scalar_one_or_none()
    if found:
        return str(found)
    # A bot nobody has written to yet: its first main turn adopts this row.
    conn.execute(text("""
        INSERT INTO sessions (id, bot_id, user_id, started_at, status)
        VALUES (:id, :bot, :user, CURRENT_TIMESTAMP, 'active') ON CONFLICT DO NOTHING
    """), {**owner, "id": str(uuid4())})
    return str(conn.execute(read, owner).scalar_one())


def open_side(engine, bot_id: str, user_id: str) -> tuple[dict, bool]:
    """The bot's side chat and whether this call created it. Runs no model."""
    from ..memory.postgresql_short_term import PostgreSQLShortTermManager

    with engine.begin() as conn:
        lock_target(conn, bot_id)
        row = _open_row(conn, bot_id, user_id)
        created = row is None
        if created:
            parent = _main_session(conn, bot_id, user_id)
            PostgreSQLShortTermManager.create_inactive_session_row(
                conn, bot_id=bot_id, user_id=user_id, session_metadata={SIDE_OF: parent},
            )
            row = _open_row(conn, bot_id, user_id)
        return _view(row, running=side_running(conn, bot_id)), created


def _merge(conn, session_id: str, values: dict) -> None:
    if conn.dialect.name == "postgresql":
        conn.execute(text("""
            UPDATE sessions SET session_metadata =
                COALESCE(session_metadata, '{}'::jsonb) || CAST(:values AS jsonb)
            WHERE id=:id
        """), {"id": session_id, "values": json.dumps(values)})
        return
    current = metadata_of(conn.execute(
        text("SELECT session_metadata FROM sessions WHERE id=:id"), {"id": session_id},
    ).scalar_one_or_none())
    conn.execute(text("UPDATE sessions SET session_metadata=:meta WHERE id=:id"),
                 {"id": session_id, "meta": json.dumps({**current, **values})})


def end_side_locked(conn, bot_id: str, user_id: str) -> dict | None:
    """End the open side chat under the caller's target lock; refuse a running one."""
    row = _open_row(conn, bot_id, user_id)
    if side_running(conn, bot_id):
        raise SideChatRefused("side_running")
    if row is None:
        return None
    ended = datetime.now(timezone.utc).isoformat()
    _merge(conn, row["id"], {SIDE_ENDED_AT: ended, SIDE_OWED: True})
    row["meta"][SIDE_ENDED_AT] = ended
    return _view(row, running=False)


def end_side(engine, bot_id: str, user_id: str) -> dict | None:
    with engine.begin() as conn:
        lock_target(conn, bot_id)
        return end_side_locked(conn, bot_id, user_id)


def request_side(engine, request: Any, *, claimed: bool, user_prompt: str) -> bool:
    """Whether this turn runs in the side lane; raises when it may not run.

    A claimed (queued) turn pinned to a side session is moved to main: a wake-up
    or reply asked for in the side chat still belongs to the bot's own
    conversation, and the queue only ever runs that one.
    """
    session_id = getattr(request, "session_id", None)
    if engine is None or not isinstance(session_id, str) or not session_id.strip():
        return False
    with engine.connect() as conn:
        state = side_state(conn, session_id.strip())
    if state is None:
        return False
    if claimed:
        logger.info("queued turn pinned to side chat %s runs in main", session_id)
        request.session_id = None
        return False
    if state == "ended":
        raise SideChatRefused("side_ended")
    from agent_bridge.maintenance import is_new_command

    if is_new_command(user_prompt):
        raise SideChatRefused("side_new_unsupported")
    return True


def fork_binding(binding: dict, backend_name: str, parent: Mapping[str, Any] | None,
                 model: str | None, *, place: str | None = None) -> None:
    """Complete a side session's binding: its lane and, before it has a provider
    session of its own, the main session it starts from."""
    binding["lane"] = SIDE_LANE
    if binding.get("thread_resume_id"):
        return
    from .agent_session_key import resolve_agent_session_key

    key = resolve_agent_session_key(
        metadata_of((parent or {}).get("session_metadata")), backend_name, model, place=place,
    )
    if key and backend_name == "claude-code":
        binding["thread_resume_id"] = key
        binding["fork_session"] = True


def latest_message_id(engine, bot_id: str, session_id: str) -> str | None:
    """The newest stored message of a session, where a history-seeded fork cuts."""
    if engine is None:
        return None
    from ..utils.bot_partition import sanitize_table_name

    with engine.connect() as conn:
        found = conn.execute(text("""
            SELECT id FROM messages
            WHERE bot_id=:bot AND session_id=:sid AND role IN ('user', 'assistant')
            ORDER BY timestamp DESC LIMIT 1
        """), {"bot": sanitize_table_name(bot_id), "sid": session_id}).scalar_one_or_none()
    return str(found) if found else None


def side_text(message: Any) -> str | None:
    """What a side chat row says, or None for one that isn't the user or the bot speaking."""
    if speaker_of(message).kind == TOOL:
        return None
    content = as_model_reads(message.role, message.content or "").strip()
    if not content and (files := getattr(message, "attachments", None)):
        return f"(sent {len(files)} file{'s' if len(files) != 1 else ''})"
    return content or None


def side_line(message: Any, content: str) -> str:
    return f"{named_label(message) or ('User' if message.role == 'user' else 'You')}: {content}"


def side_turns(engine, bot_id: str, session_ids: Iterable[str], *, limit: int = 20) -> dict[str, str]:
    """Per side chat, the ids of its newest turns that used tools, oldest first."""
    ids = sorted({str(i) for i in session_ids})
    if engine is None or not ids:
        return {}
    from ..utils.bot_partition import sanitize_table_name

    found: dict[str, list[str]] = {}
    try:
        with engine.connect() as conn:
            for row in conn.execute(text("""
                SELECT m.session_id, t.id, count(*) AS calls FROM messages m
                JOIN turn_logs t ON t.trigger_message_id = m.id AND t.bot_id = :slug
                JOIN tool_call_records r ON r.turn_id = t.id
                WHERE m.bot_id = :bot AND m.session_id IN :ids AND m.role = 'user'
                GROUP BY m.session_id, t.id, t.created_at ORDER BY t.created_at DESC
            """).bindparams(bindparam("ids", expanding=True)),
                    {"slug": bot_id, "bot": sanitize_table_name(bot_id), "ids": ids}).mappings():
                found.setdefault(str(row["session_id"]), []).append(
                    f"{row['id']} ({row['calls']} calls)")
    except Exception:
        logger.warning("side chat turns unavailable", exc_info=True)
        return {}
    return {sid: ", ".join([*(["older ones left out"] if len(turns) > limit else []),
                            *reversed(turns[:limit])]) for sid, turns in found.items()}


def side_blocks(rows: list[tuple[Any, str]], side_ids: set[str],
                turns: Mapping[str, str] | None = None) -> list[tuple[Any, str]]:
    """Seed rows with each side chat folded into one labelled block.

    ``rows`` pairs a history message with the content the seed carries for it.
    A side chat overlapped the main conversation, so its lines left in time
    order would read as answers to the wrong questions. The block sits where
    the side chat last spoke; its summaries are only labelled.
    """
    from copy import copy

    if not side_ids:
        return rows
    lines: dict[str, list[str]] = {}
    last: dict[str, int] = {}
    for index, (message, content) in enumerate(rows):
        sid = str(getattr(message, "session_id", None) or "")
        if sid in side_ids and message.role in ("user", "assistant") and side_text(message):
            lines.setdefault(sid, []).append(side_line(message, content or side_text(message)))
            last[sid] = index
    folded: list[tuple[Any, str]] = []
    for index, (message, content) in enumerate(rows):
        sid = str(getattr(message, "session_id", None) or "")
        if sid not in side_ids:
            folded.append((message, content))
        elif message.role == "summary":
            folded.append((message, f"[Side chat summary] {content}"))
        elif message.role not in ("user", "assistant"):
            folded.append((message, content))
        elif last.get(sid) == index:
            block = copy(message)
            block.role = "user"
            block.content = prompt_text(
                "chat.side_chat_block", variables={
                    "messages": "\n\n".join(lines[sid]), "session_id": sid,
                    "turns": (turns or {}).get(sid, "none")})
            folded.append((block, block.content))
    return folded


def adopt_parent_pin(engine, side_id: str) -> None:
    """Start a forked side chat on main's exact system prompt.

    The fork resumes main's transcript, so a freshly rendered prompt would
    neither reach the harness nor match the provider's cached prefix.
    """
    if engine is None:
        return
    with engine.begin() as conn:
        meta = metadata_of(conn.execute(
            text("SELECT session_metadata FROM sessions WHERE id=:id"), {"id": side_id},
        ).scalar_one_or_none())
        if meta.get(_PIN) or not meta.get(SIDE_OF):
            return
        pin = metadata_of(conn.execute(
            text("SELECT session_metadata FROM sessions WHERE id=:id"), {"id": meta[SIDE_OF]},
        ).scalar_one_or_none()).get(_PIN)
        if pin:
            _merge(conn, side_id, {_PIN: pin})


def with_side_notice(note: str | None, binding: Mapping[str, Any] | None,
                     bot_id: str | None) -> str | None:
    """The turn's model-only prefix, with the side notice while the side chat
    has no provider session of its own yet (its first message)."""
    bound = binding or {}
    if bound.get("lane") != SIDE_LANE or (
            bound.get("thread_resume_id") and not bound.get("fork_session")):
        return note
    return "\n\n".join(part for part in (render_side_notice(bot_id), note) if part)


def render_side_notice(bot_id: str | None) -> str:
    from ..prompts.text import prompt_text

    return prompt_text(SIDE_NOTICE_KEY, bot_id, {})


def side_event(bot_id: str, user_id: str, side: dict | None) -> dict:
    return {"_type": "side_chat", "bot_id": bot_id, "user_id": user_id, "side": side}


async def publish_side_ended_by_new(service: Any, bot_id: str, user_id: str, prompt: str) -> None:
    """An accepted ``/new`` ended any open side chat: tell the windows none is open."""
    from agent_bridge.maintenance import is_new_command

    if is_new_command(prompt):
        await publish_side(service, bot_id, user_id, None)


async def publish_side(service: Any, bot_id: str, user_id: str, side: dict | None) -> None:
    """Tell every open window the side chat's current state; best effort."""
    subscriber = service._redis_subscriber
    if subscriber is None:
        return
    try:
        await subscriber.publish_tool_event(bot_id, user_id, side_event(bot_id, user_id, side))
    except Exception:
        logger.warning("side_chat publish failed for %s/%s", bot_id, user_id, exc_info=True)
