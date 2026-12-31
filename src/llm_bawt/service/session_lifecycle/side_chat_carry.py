"""Tell a bot's main conversation what an ended side chat said (TASK-4904).

Main keeps its own provider transcript, so it never sees the side chat's
messages. The first main turn after the side chat ends gets them on its user
message: outbound only, so the visible chat and the cached prefix stay as they
are. A main conversation that starts fresh meanwhile usually carries the side
chat so far in its seed; it is then owed only what the seed didn't have.

What main has is kept on the side session's metadata, as the ``created_at`` of
the newest message it was given. A turn that failed before the bot took its
input gave it nothing, so the next one carries the same messages again.

A message sent into the running turn carries them too (:func:`carry_into_running_turn`).
The bridge may accept it and still never run it, because the user cancelled it,
stopped the turn, or the turn ended first. So it counts only once its own
``started`` arrives (:func:`settle_running_message`), which is before its turn
ends; until then the next turn is still owed.
"""
from __future__ import annotations

import logging
import threading
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

from sqlalchemy import text

from ...prompts.text import prompt_text
from ...statuses import TURN_UNSUCCESSFUL
from ...utils.bot_partition import sanitize_table_name
from ...utils.token_estimate import CHARS_PER_TOKEN, estimate_message_tokens
from ..side_chat import (
    SIDE_ENDED_AT, SIDE_OWED, _merge, _sides, metadata_of, side_line, side_text, side_turns,
)

log = logging.getLogger(__name__)

#: ``sessions.session_metadata`` keys: what main has, and a hand-over whose
#: turn has not been seen to take it yet (``{"turn", "through"}``, and ``message``
#: when it rode a message sent into that turn).
SIDE_TOLD = "side_told"
SIDE_TELLING = "side_telling"

_SUMMARY_SECONDS = 8.0


@dataclass(frozen=True)
class OwedSide:
    session_id: str
    told: str | None
    rows: list[SimpleNamespace]
    through: str | None


def _took_input(conn, turn_id: str) -> bool:
    """False only for a turn that failed with no sign the bot read its input."""
    row = conn.execute(text("""
        SELECT status, COALESCE(response_text, '') <> '' OR EXISTS (
            SELECT 1 FROM tool_call_records r WHERE r.turn_id = turn_logs.id) AS acted
        FROM turn_logs WHERE id=:id
    """), {"id": turn_id}).mappings().first()
    return row is None or row["acted"] or row["status"] not in TURN_UNSUCCESSFUL


def owed_sides(engine, *, bot_id: str, user_id: str, session_id: str, turn_id: str,
               message_id: str | None = None) -> list[OwedSide]:
    """Ended side chats the active main conversation ``session_id`` still lacks, oldest first.

    ``message_id`` asks for a message going into the running ``turn_id``: what the
    turn itself carried is known, and what another waiting message carries is taken.
    """
    with engine.connect() as conn:
        sides = [row for row in _sides(conn, bot_id, user_id) if row["meta"].get(SIDE_OWED)]
        if not sides:
            return []
        # Another thread the user reopened, or a job's own session, is not main.
        if conn.execute(text("SELECT status FROM sessions WHERE id=:id AND user_id=:user"),
                        {"id": session_id, "user": user_id}).scalar_one_or_none() != "active":
            return []
        owed = []
        for side in reversed(sides):
            told, telling = side["meta"].get(SIDE_TOLD), side["meta"].get(SIDE_TELLING) or {}
            if telling.get("message"):
                if message_id and telling["turn"] == turn_id and telling["message"] != message_id:
                    continue
            elif telling and (message_id or telling["turn"] != turn_id) and _took_input(conn, telling["turn"]):
                told = telling["through"]
            rows = conn.execute(text("""
                SELECT id, role, content, timestamp, created_at, attachments,
                       author_entity_type, author_entity_id
                FROM messages
                WHERE bot_id=:bot AND session_id=:sid AND role IN ('user', 'assistant')
                  AND COALESCE(recalled_history, FALSE) = FALSE
                  AND (CAST(:told AS timestamp) IS NULL OR created_at > CAST(:told AS timestamp))
                ORDER BY created_at, timestamp
            """), {"bot": sanitize_table_name(bot_id), "sid": side["id"], "told": told}).mappings().all()
            owed.append(OwedSide(
                str(side["id"]), told, [SimpleNamespace(**row) for row in rows],
                rows[-1]["created_at"].isoformat() if rows else None))
        return owed


def mark_told(engine, owed: Iterable[OwedSide], turn_id: str, *, message_id: str | None = None) -> None:
    """Record that ``turn_id`` (or ``message_id`` in it) carries these; one with nothing left is settled."""
    message = {"message": message_id} if message_id else {}
    with engine.begin() as conn:
        for side in owed:
            _merge(conn, side.session_id, {
                SIDE_TOLD: side.told,
                SIDE_TELLING: {"turn": turn_id, "through": side.through, **message} if side.through else None,
                SIDE_OWED: bool(side.through),
            })


def _summary(service: Any, bot_id: str, session_id: str, rows: list[SimpleNamespace]) -> str:
    """What ``rows`` said, briefly. Stores nothing; a slow or missing model gets the plain template."""
    from ...memory.summarization import (
        Session, split_session_into_chunks, summarize_session_heuristic, summarize_session_with_client,
    )

    chunks = split_session_into_chunks(Session(
        start_timestamp=rows[0].timestamp, end_timestamp=rows[-1].timestamp,
        messages=[vars(row) for row in rows], message_ids=[row.id for row in rows], session_id=session_id))
    parts = [summarize_session_heuristic(chunk) for chunk in chunks]

    def write() -> None:
        try:
            from ..history_summarizer import build_history_summarizer

            client = build_history_summarizer(
                service, bot_id, job="session_seed_summary", heuristic_fallback=True,
                selects_sessions=False, template_on_outage=True).client

            def one(index: int) -> None:
                found = summarize_session_with_client(chunks[index], client, service.config, bot_id=bot_id)
                parts[index] = found or parts[index]

            with ThreadPoolExecutor(4) as pool:
                list(pool.map(one, range(len(chunks))))
        except Exception:
            log.warning("side chat summary for %s fell back to the template", session_id, exc_info=True)

    worker = threading.Thread(target=write, daemon=True, name=f"side-summary-{bot_id}")
    worker.start()
    worker.join(_SUMMARY_SECONDS)
    return "\n\n".join(list(parts))


def render_side(service: Any, engine, bot_id: str, side: OwedSide, *, tokens: int, cap: int) -> str | None:
    """One side chat's block within ``tokens``: all of it, or a summary and the latest messages."""
    from ..history_seed import cap_seed_contents

    cap = min(cap, tokens * CHARS_PER_TOKEN) if cap > 0 else tokens * CHARS_PER_TOKEN
    said = [(row, content) for row in side.rows if (content := side_text(row))]
    if not said:
        return None
    contents, _ = cap_seed_contents(
        [(row.role, content) for row, content in said], cap, [row.id for row, _ in said])
    lines = [side_line(row, content) for (row, _), content in zip(said, contents)]
    costs = [estimate_message_tokens(line) for line in lines]
    first = 0
    if sum(costs) > tokens:
        # A quarter of the room is for the summary of what doesn't fit.
        room, first = tokens * 3 // 4, len(lines) - 1
        used = costs[first]
        while first and used + costs[first - 1] <= room:
            first -= 1
            used += costs[first]
    if first:
        summary = _summary(service, bot_id, side.session_id, [row for row, _ in said[:first]])
        lines = [prompt_text("chat.side_chat_summary", bot_id, {
            "count": first, "summary": summary[:tokens * CHARS_PER_TOKEN // 4]}), *lines[first:]]
    return prompt_text("chat.side_chat_block", bot_id, {
        "messages": "\n\n".join(lines), "session_id": side.session_id,
        "turns": side_turns(engine, bot_id, [side.session_id]).get(side.session_id, "none")})


def _notice(service: Any, engine, resolver: Any, bot_id: str, owed: list[OwedSide]) -> str | None:
    """What ``owed`` said, within the bot's fresh-start limits; None when nobody said anything."""
    def setting(key: str) -> int:
        return int(resolver.resolve_scalar(key).value or 0)

    # 0 means "as much as fits" for a seed; a running conversation gets the default.
    tokens = setting("history_tokens")
    if tokens <= 0:
        from ...setting_definitions import SETTING_DEFINITIONS

        tokens = int(SETTING_DEFINITIONS["history_tokens"].default)
    tokens //= max(1, sum(bool(side.rows) for side in owed))
    blocks = [block for side in owed if (block := render_side(
        service, engine, bot_id, side, tokens=tokens, cap=setting("seed_message_max_chars")))]
    return prompt_text("chat.side_chat_ended", bot_id, {"side_chats": "\n\n".join(blocks)}) if blocks else None


def apply_ended_sides(ctx: Any, llm_bawt: Any, messages: list) -> list:
    """``messages`` with what ended side chats said that main lacks. Never raises."""
    from ...working_memory.turn import append_to_last_user, is_maintenance_command
    from ..quota_fallback_digest import _fallback_of

    try:
        engine = ctx.svc._turn_log_store.engine
        binding = getattr(ctx, "thread_binding", None) or {}
        session_id = str(binding.get("thread_session_id") or "").strip()
        # A usage-limit follow-up runs in its own transcript, not in main's.
        if (engine is None or not session_id or binding.get("lane")
                or is_maintenance_command(ctx.user_prompt) or _fallback_of(ctx)):
            return messages
        owed = owed_sides(engine, bot_id=ctx.bot_id, user_id=str(ctx.user_id or ""),
                          session_id=session_id, turn_id=ctx.turn_log_id)
        if not owed:
            return messages

        notice = _notice(ctx.svc, engine, llm_bawt.config_resolver, ctx.bot_id, owed)
        if notice:
            messages = append_to_last_user(messages, notice)
        mark_told(engine, owed, ctx.turn_log_id)
        return messages
    except Exception:
        log.warning("ended side chat not carried into %s", ctx.turn_log_id, exc_info=True)
        return messages


def _is_usage_fallback(engine, turn_id: str) -> bool:
    """A usage-limit follow-up runs in its own transcript, not in main's."""
    from ..quota_fallback import METADATA_KEY

    with engine.connect() as conn:
        return conn.execute(text(
            f"SELECT 1 FROM inter_bot_deliveries WHERE turn_id=:id AND metadata_json ? '{METADATA_KEY}'"),
            {"id": turn_id}).first() is not None


def carry_into_running_turn(service: Any, *, bot_id: str, user_id: str, session_id: str,
                            turn_id: str, message_id: str) -> str | None:
    """What a message about to go into the running ``turn_id`` must tell main. Never raises."""
    try:
        engine = service._turn_log_store.engine
        owed = [side for side in owed_sides(
            engine, bot_id=bot_id, user_id=user_id, session_id=session_id,
            turn_id=turn_id, message_id=message_id) if side.rows]
        if not owed or _is_usage_fallback(engine, turn_id):
            return None
        from ...bots import BotManager
        from ...config_resolver import ConfigResolver

        resolver = ConfigResolver(service.config, bot=BotManager(service.config).get_bot(bot_id), bot_id=bot_id)
        notice = _notice(service, engine, resolver, bot_id, owed)
        if notice:
            mark_told(engine, owed, turn_id, message_id=message_id)
        return notice
    except Exception:
        log.warning("ended side chat not carried by message %s into %s", message_id, turn_id, exc_info=True)
        return None


def settle_running_message(engine, *, bot_id: str, user_id: str, message_id: str, started: bool) -> None:
    """Main has what ``message_id`` carried once it started; one that never will gives it back."""
    with engine.begin() as conn:
        for side in _sides(conn, bot_id, user_id):
            telling = side["meta"].get(SIDE_TELLING) or {}
            if telling.get("message") == message_id:
                _merge(conn, str(side["id"]), {
                    SIDE_TELLING: None, **({SIDE_TOLD: telling["through"]} if started else {})})


def started_fresh(service: Any, llm_bawt: Any, bot_id: str, binding: dict | None, seed: list[dict] | None) -> None:
    """Record what a main conversation starting fresh has of the side chats.

    That is what ``seed`` carries, as messages or in a summary; a side chat it had
    no room for stays owed. None is a start that leaves history behind on purpose:
    everything said so far counts as given.
    """
    user_id = getattr(llm_bawt, "user_id", None)
    engine = None if (binding or {}).get("lane") else getattr(
        getattr(service, "_turn_log_store", None), "engine", None)
    if engine is None or not user_id:
        return
    params = {"bot": sanitize_table_name(bot_id)}
    if seed is not None:
        params["ids"] = [str(message["source_id"]) for message in seed if message.get("source_id")]
    try:
        with engine.begin() as conn:
            for side in _sides(conn, bot_id, user_id):
                if side["meta"].get(SIDE_ENDED_AT) and not side["meta"].get(SIDE_OWED):
                    continue
                session_id = str(side["id"])
                through = conn.execute(text(f"""
                    SELECT max(created_at) FROM messages
                    WHERE bot_id=:bot AND session_id=:sid AND role IN ('user', 'assistant', 'summary')
                      {'AND id = ANY(:ids)' if seed is not None else ''}
                """), {**params, "sid": session_id}).scalar_one_or_none()
                if through is None:
                    continue
                meta = metadata_of(conn.execute(
                    text("SELECT session_metadata FROM sessions WHERE id=:id FOR UPDATE"),
                    {"id": session_id}).scalar_one_or_none())
                _merge(conn, session_id, {
                    SIDE_TOLD: max(through.isoformat(), meta.get(SIDE_TOLD) or ""), SIDE_TELLING: None})
    except Exception:
        log.warning("side chats not settled for a fresh start of %s", bot_id, exc_info=True)
