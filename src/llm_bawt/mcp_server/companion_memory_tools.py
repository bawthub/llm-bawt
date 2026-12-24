"""``companion_memory_search``: a bot searches its own companion memory (TASK-2808).

Companion memory (TASK-2725) recalls moments and digests into the prompt on
its own; this tool lets the bot look further on purpose. It reads the caller's
significant moments and its weekly/monthly digests of the user in this turn.

There is no bot or user argument: both come only from the signed turn capability.
The tool answers only when that bot's ``companion_memory`` setting is on (and
the bot keeps memory at all). Muted moments never come back and
forgotten ones are deleted rows. It is read-only: searching does not count as
bringing a moment up and never touches the user's profile.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
from datetime import UTC, date, datetime
from typing import Any, Literal

from sqlalchemy import text

from llm_bawt.memory import companion_digests as digests
from llm_bawt.memory import companion_moments as moments
from llm_bawt.memory.companion_recall import _STOP
from llm_bawt.task_turn_context import TaskTurnContextError

from .registry import mcp
from .tool_access import Access
from .task_association import current_task_turn_context
from mcp.types import ToolAnnotations

logger = logging.getLogger(__name__)

DEFAULT_LIMIT = 8
MAX_LIMIT = 25
# Moments a search returns; "muted" is the panel's "don't bring this up again".
SEARCHABLE_STATUSES = ("active", "resolved")
_DIGEST_CHARS = 1200


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def _error(code: str, message: str) -> str:
    return _dump({"error": code, "message": message})


# Three-letter filler; companion_recall's _STOP covers longer words only.
_SHORT_STOP = frozenset(
    "the and are was for has had his her its our did any can not but who why how all she him you".split())


def _terms(query: str) -> list[str]:
    words = re.findall(r"[a-z0-9][a-z0-9']{2,}", (query or "").lower())
    return list(dict.fromkeys(w for w in words if w not in _STOP and w not in _SHORT_STOP))


def match(terms: list[str], body: str) -> float:
    """Share of the query's words found in ``body`` (5-letter stems count)."""
    if not terms:
        return 1.0
    words = set(re.findall(r"[a-z0-9][a-z0-9']{2,}", (body or "").lower()))
    hits = sum(1 for t in terms if t in words or (
        len(t) >= 5 and any(w.startswith(t[:5]) for w in words)))
    return hits / len(terms)


def _day(value: Any) -> str | None:
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    return str(value)[:10] if value else None


def _table_exists(conn, table: str) -> bool:
    return conn.execute(text("SELECT to_regclass(:t)"), {"t": table}).scalar() is not None


def load_moments(conn, bot_id: str, user_id: str) -> list[dict[str, Any]]:
    """The bot's searchable moments; muted ones stay out, forgotten ones are gone."""
    if not _table_exists(conn, moments.TABLE):
        return []
    return [dict(r) for r in conn.execute(text(
        f"SELECT id, what, kind, when_happened, told_at, significance, sensitivity, "
        f"follow_up_after, status FROM {moments.TABLE} "
        "WHERE bot_id=:b AND user_id=:u AND status = ANY(:s)"),
        {"b": bot_id, "u": moments.person_key(user_id), "s": list(SEARCHABLE_STATUSES)}).mappings()]


def load_digests(conn, bot_id: str, user_id: str) -> list[digests.Digest]:
    return digests.load(conn, bot_id, user_id) if _table_exists(conn, digests.TABLE) else []


def search(conn, bot_id: str, user_id: str, query: str, *, kind: str = "all", since: date | None = None,
           limit: int = DEFAULT_LIMIT) -> dict[str, Any]:
    """Rank the bot's searchable moments and digests against ``query``."""
    terms = _terms(query)
    out: dict[str, Any] = {"query": query, "moments": [], "digests": []}
    if kind in ("all", "moments"):
        found = []
        for r in load_moments(conn, bot_id, user_id):
            if r.get("status") not in SEARCHABLE_STATUSES:
                continue
            when = r["when_happened"] or r["told_at"]
            if since and when and _as_date(when) < since:
                continue
            score = match(terms, r["what"])
            if score > 0:
                found.append((score, int(r["significance"] or 0), _day(r["told_at"]) or "", r))
        found.sort(key=lambda f: f[:3], reverse=True)  # best match, then significance, then newest
        out["moments"] = [{
            "id": r["id"], "what": r["what"], "kind": r["kind"],
            "when": _day(r["when_happened"]), "told": _day(r["told_at"]),
            "significance": r["significance"],
            **({"tender": True} if r["sensitivity"] == "tender" else {}),
            **({"follow_up_after": _day(r["follow_up_after"])} if r["follow_up_after"] else {}),
            **({"status": r["status"]} if r["status"] != "active" else {}),
        } for _, _, _, r in found[:limit]]
    if kind in ("all", "digests"):
        found = []
        for d in load_digests(conn, bot_id, user_id):
            if since and d.period_start < since.replace(day=1):
                continue
            score = match(terms, d.content)
            if score > 0 and d.content.strip():
                found.append((score, d))
        found.sort(key=lambda f: (f[0], f[1].period_start), reverse=True)
        out["digests"] = [{
            "period": d.period, "start": d.period_start.isoformat(),
            "content": " ".join(d.content.split())[:_DIGEST_CHARS],
        } for _, d in found[:limit]]
    return out


def _as_date(value: Any) -> date:
    return value.date() if isinstance(value, datetime) else value


def companion_memory_on(bot_id: str) -> bool:
    """The bot keeps memory and its ``companion_memory`` setting resolves true."""
    from llm_bawt.bots import BotManager, refresh_bots
    from llm_bawt.runtime_settings import RuntimeSettingsResolver
    from llm_bawt.utils.config import Config

    config = Config()
    refresh_bots()
    bot = BotManager(config).get_bot(bot_id)
    if bot is None or not bot.requires_memory:
        return False
    return RuntimeSettingsResolver(config=config, bot=bot, bot_id=bot_id).resolve(
        "companion_memory", False) is True


def _run(bot_id: str, user_id: str, query: str, kind: str, since: date | None, limit: int) -> str:
    if not companion_memory_on(bot_id):
        return _error("companion_memory_off", "companion memory is off for this bot")
    from llm_bawt.utils.config import Config
    from llm_bawt.utils.db import get_shared_engine

    engine = get_shared_engine(Config())
    if engine is None:
        return _error("unavailable", "companion memory store unavailable")
    with engine.connect() as conn:
        return _dump(search(conn, bot_id, user_id, query, kind=kind, since=since, limit=limit))


@mcp.tool(
    name="companion_memory_search",
    access=Access.SELF,  # TASK-2808: signed caller only, gated by companion_memory
    description=(
        "Search your companion memory of this user: significant moments and weekly/monthly "
        "digests. Empty query lists top moments. Read-only."
    ),
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def companion_memory_search(query: str = "",
                                  kind: Literal["all", "moments", "digests"] = "all",
                                  since: str | None = None,
                                  limit: int = DEFAULT_LIMIT) -> str:
    """Search your companion memory of this user: significant moments and weekly/monthly digests.

    An empty query lists the most significant moments. Read-only.

    Args:
        query: words to look for, e.g. "job interview".
        kind: all | moments | digests.
        since: optional YYYY-MM-DD; only memories from then on.
        limit: max results per kind (1-25).
    """
    try:
        context = current_task_turn_context()
    except TaskTurnContextError:
        return _error("unauthorized", "a trusted turn capability is required")
    since_day = None
    if since:
        try:
            since_day = date.fromisoformat(since.strip()[:10])
        except ValueError:
            return _error("invalid_request", "since must be YYYY-MM-DD")
    limit = max(1, min(MAX_LIMIT, int(limit or DEFAULT_LIMIT)))
    try:
        return await asyncio.to_thread(_run, context.bot_id, context.user_id, (query or "").strip()[:300],
                                       kind, since_day, limit)
    except Exception:
        logger.exception("companion_memory_search failed")
        return _error("unavailable", "companion memory unavailable")


# --------------------------------------------------------------------------- remember (TASK-2873)

REMEMBER_KINDS = moments.KINDS


def _remember(bot_id: str, user_id: str, what: str, kind: str, when: date | None, feeling: float,
              tender: bool, follow_up: date | None) -> str:
    if not companion_memory_on(bot_id):
        return _error("companion_memory_off", "companion memory is off for this bot")
    from llm_bawt.utils.config import Config
    from llm_bawt.utils.db import get_shared_engine

    engine = get_shared_engine(Config())
    if engine is None:
        return _error("unavailable", "companion memory store unavailable")
    moment = moments.Moment(
        what=what, kind=kind, significance=moments.TOLD_SIGNIFICANCE,
        valence=feeling, arousal=0.5, sensitivity="tender" if tender else "normal",
        when_happened=when, follow_up_after=follow_up)
    with engine.begin() as conn:
        if not _table_exists(conn, moments.TABLE):
            moments.ensure_schema(conn)
        moment_id, created = moments.remember(
            conn, bot_id, user_id, moment, told_at=datetime.now(UTC).replace(tzinfo=None))
    return _dump({"saved": created, "already_kept": not created, "id": moment_id, "what": what})


def _optional_day(value: str | None, field: str) -> tuple[date | None, str | None]:
    if not value:
        return None, None
    try:
        return date.fromisoformat(value.strip()[:10]), None
    except ValueError:
        return None, _error("invalid_request", f"{field} must be YYYY-MM-DD")


@mcp.tool(
    name="companion_remember",
    access=Access.SELF,  # TASK-2873: signed caller only, gated by companion_memory
    description=(
        "Keep something the user told you in companion memory now (asked to remember, or "
        "worth keeping). One sentence about them; shows in their Memories panel."
    ),
)
async def companion_remember(what: str,
                             kind: Literal["life_event", "loss", "milestone", "struggle", "joy",
                                           "disclosure", "open_thread"] = "disclosure",
                             when: str | None = None,
                             feeling: float = 0.0,
                             tender: bool = False,
                             follow_up_after: str | None = None) -> str:
    """Keep something this user told you, right now, in your companion memory.

    Use it when they ask you to remember something or share something worth
    keeping. It shows in their Memories panel, where they can edit or remove it.

    Args:
        what: one plain sentence about them, e.g. "Their sister moved to Lisbon in May".
        kind: life_event | loss | milestone | struggle | joy | disclosure | open_thread.
        when: optional YYYY-MM-DD it happened.
        feeling: -1 (painful) to 1 (happy); 0 if neutral.
        tender: true for something sensitive to bring up gently.
        follow_up_after: optional YYYY-MM-DD to check in after.
    """
    try:
        context = current_task_turn_context()
    except TaskTurnContextError:
        return _error("unauthorized", "a trusted turn capability is required")
    person = moments.person_key(context.user_id)
    if person is None:
        return _error("unauthorized", "this turn has no user to remember it for")
    text_ = " ".join((what or "").split())[:500]
    if not text_:
        return _error("invalid_request", "what is required")
    if kind not in REMEMBER_KINDS:
        return _error("invalid_request", f"kind must be one of {', '.join(REMEMBER_KINDS)}")
    when_day, err = _optional_day(when, "when")
    if err:
        return err
    follow_day, err = _optional_day(follow_up_after, "follow_up_after")
    if err:
        return err
    try:
        feeling_ = max(-1.0, min(1.0, float(feeling or 0.0)))
    except (TypeError, ValueError):
        feeling_ = 0.0
    try:
        return await asyncio.to_thread(_remember, context.bot_id, person, text_, kind, when_day,
                                       feeling_, bool(tender), follow_day)
    except Exception:
        logger.exception("companion_remember failed")
        return _error("unavailable", "companion memory unavailable")
