"""Calls answered by a live speech model, with the bot doing the work (TASK-4246).

A bot whose ``live_voice_model`` runtime setting names a model is answered on
calls by that model: it talks, and hands anything it can't answer to the bot as
an ordinary turn. The voice backend runs the call; this module gives it what to
say it is, keeps the lines the live voice spoke itself, and charges the time.

Such a line is stored as an ordinary message with an id starting ``lv-``, which
is how :func:`add_call_lines` finds what an agent's own transcript never saw.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any

from sqlalchemy import text

from ..prompts.text import prompt_text
from ..utils.bot_partition import sanitize_table_name

log = logging.getLogger(__name__)

SETTING_KEY = "live_voice_model"
INSTRUCTIONS_KEY = "chat.live_voice"
NOTICE_KEY = "agents.live_voice_notice"
LINE_ID = r"^lv-[0-9a-f]{32}$"

#: US dollars per active minute. A model missing here is charged as unpriced.
USD_PER_MINUTE = {"gpt-live-1.2": Decimal("0.05")}
ACCESS_PATH = "openai-api"

HISTORY_LINES = 20
HISTORY_LINE_CHARS = 600
PERSONALITY_CHARS = 3000
NOTICE_LINES = 40

# Only the lines since the bot last wrote something itself.
_CALL_LINES = text("""
    SELECT role, content FROM (
        SELECT m.role, m.content, m.timestamp FROM messages m
        WHERE m.bot_id = :partition AND m.session_id = :session AND m.id LIKE 'lv-%'
          AND m.timestamp > COALESCE((
              SELECT max(own.timestamp) FROM messages own
              WHERE own.bot_id = :partition AND own.session_id = :session
                AND own.role = 'assistant' AND own.id NOT LIKE 'lv-%'), 0)
        ORDER BY m.timestamp DESC LIMIT :limit
    ) recent ORDER BY timestamp
""")


def _clip(content: str, limit: int) -> str:
    content = content.strip()
    return content if len(content) <= limit else content[:limit].rstrip() + "…"


def _field(row: Any, name: str) -> Any:
    return row.get(name) if isinstance(row, dict) else getattr(row, name, None)


def recent_lines(rows: list[Any]) -> list[dict[str, str]]:
    """The end of the user's own conversation with the bot, for the live voice."""
    out = []
    for row in rows:
        role, content = _field(row, "role"), _field(row, "content") or ""
        author = _field(row, "author") or {}
        kind = _field(author, "entity_type") or _field(row, "author_entity_type")
        if role not in ("user", "assistant") or not content.strip():
            continue
        if role == "user" and kind not in (None, "user"):
            continue  # another bot's message, not the caller's
        out.append({"role": role, "content": _clip(content, HISTORY_LINE_CHARS)})
    return out[-HISTORY_LINES:]


def start_info(service, *, bot_id: str, user_id: str, session_id: str | None) -> dict[str, Any] | None:
    """What a live voice needs to answer as this bot, or None when it isn't switched on."""
    from ..bots import BotManager
    from ..runtime_settings import RuntimeSettingsResolver
    from ..sessions.persistence import PRIVATE_HISTORY, is_private_session

    model = RuntimeSettingsResolver(service.config, bot_id=bot_id).resolve(SETTING_KEY)
    bot = BotManager(service.config).get_bot(bot_id)
    if bot is None or not isinstance(model, str) or not model.strip():
        return None
    if is_private_session(session_id):
        rows = PRIVATE_HISTORY.owned_messages(session_id, bot_id, user_id) or []
    else:
        client = service.get_memory_client(bot_id, user_id)
        thread = session_id or client.get_short_term_manager().get_or_create_active_session()
        rows = client.get_messages(limit=HISTORY_LINES * 2, session_id=thread)
    history = recent_lines(rows)
    while history and history[-1]["role"] == "user":
        # The voice answers a waiting message the moment the call starts. The bot itself has it.
        history.pop()
    return {
        "model": model.strip(),
        "instructions": prompt_text(INSTRUCTIONS_KEY, bot_id, {
            "bot_name": bot.name,
            "personality": _clip(bot.system_prompt or bot.description or "", PERSONALITY_CHARS),
        }),
        "history": history,
    }


def save_line(service, *, bot_id: str, user_id: str, session_id: str | None, message_id: str,
              role: str, content: str, timestamp: float, after: str | None = None) -> str:
    """Keep one line of the call that no turn saved. Repeating an id changes nothing.

    ``after`` is a message this line follows. A turn's message is timed when the
    bot takes it, which can be later than the "let me check" said meanwhile.
    """
    from ..sessions.persistence import persistence_for_session

    client = service.get_memory_client(bot_id, user_id)
    if client is None:
        raise RuntimeError("Memory client unavailable")
    if after:
        with service._turn_log_store.engine.connect() as conn:
            asked = conn.execute(text("SELECT timestamp FROM messages WHERE id = :id AND bot_id = :partition"),
                                 {"id": after, "partition": sanitize_table_name(bot_id)}).scalar()
        timestamp = max(timestamp, float(asked) + 0.001) if asked is not None else timestamp
    author = ("user", user_id) if role == "user" else ("bot", bot_id)
    return persistence_for_session(session_id).add_memory_message(
        client, role, content, session_id, timestamp, message_id, None, None, *author)


def add_call_lines(messages, engine, *, bot_id: str, session_id: str | None, user_prompt: str | None):
    """``messages``, with what was said on a live-voice call since the agent last answered."""
    from ..working_memory.turn import append_to_last_user, is_maintenance_command

    if engine is None or not session_id or is_maintenance_command(user_prompt):
        return messages
    try:
        with engine.connect() as conn:
            rows = conn.execute(_CALL_LINES, {
                "partition": sanitize_table_name(bot_id), "session": session_id, "limit": NOTICE_LINES}).all()
    except Exception as error:  # noqa: BLE001 - the user's message matters more
        log.warning("Live-voice lines unavailable: %s", type(error).__name__)
        return messages
    if not rows:
        return messages
    lines = "\n".join(f"{'User' if role == 'user' else 'You'}: {_clip(content, HISTORY_LINE_CHARS)}"
                      for role, content in rows)
    return append_to_last_user(messages, prompt_text(NOTICE_KEY, bot_id, {"lines": lines}))


def call_cost(model: str, seconds: float) -> Decimal | None:
    from .usage.balance import _CENT_FRACTION

    rate = USD_PER_MINUTE.get(model)
    return None if rate is None else (rate * Decimal(str(seconds)) / 60).quantize(_CENT_FRACTION)


def charge_call(engine, *, call_id: str, model: str, seconds: float, started_at: float) -> Decimal | None:
    """Charge a call's running total; each report replaces the last, so repeats are safe."""
    from ..utils.commit_wake import notify_in_transaction
    from .usage.balance import SOURCE_MAINTENANCE, balance_adapter_for_path, charge_ledger_entry

    cost = call_cost(model, seconds)
    adapter = balance_adapter_for_path(ACCESS_PATH)
    if adapter is None or engine is None or engine.dialect.name != "postgresql":
        return cost
    with engine.begin() as conn:
        # Reports of one call can overlap; the total only ever grows.
        conn.execute(text("SELECT pg_advisory_xact_lock(hashtext(:k))"), {"k": f"live_voice:{call_id}"})
        charged = conn.execute(text("SELECT cost_usd FROM api_balance_ledger WHERE turn_id = :t"),
                               {"t": f"live:{call_id}"}).scalar()
        if cost is not None and charged is not None and charged >= cost:
            return charged
        charge_ledger_entry(
            conn, entry_id=f"live:{call_id}", adapter=adapter, path=ACCESS_PATH,
            created_at=datetime.fromtimestamp(started_at, timezone.utc), cost=cost,
            # The app pushes a balance moved by a charge outside a turn only for this source.
            source=SOURCE_MAINTENANCE,
            usage_json=json.dumps({"model": model, "kind": "live_voice", "cost_source": "list_price"}),
        )
        notify_in_transaction(conn)
    return cost
