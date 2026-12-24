"""The bot discovery tool: who can be messaged, what they run on and what they're doing."""

from __future__ import annotations

import asyncio
import logging
from typing import Annotated, Any, Literal

from mcp.types import ToolAnnotations
from pydantic import Field

from llm_bawt.bot_access import BotAccessError
from llm_bawt.bot_types import normalize_bot_type

from .inter_bot_tools import _policy_resolver
from .registry import mcp
from .tool_access import Access
from .review_provenance import turn_model
from .task_api import api_get

logger = logging.getLogger(__name__)


def _profile_rows() -> list:
    from llm_bawt.runtime_settings import BotProfileStore
    from llm_bawt.utils.config import Config

    try:
        store = BotProfileStore(Config())
        if store.engine is None:
            raise RuntimeError("bot profiles unavailable")
        return store.list_all()
    except Exception:
        raise BotAccessError("policy_unavailable") from None


def _role_capabilities() -> dict[str, tuple[str, ...]]:
    """Each role tag's capability tokens (TASK-1249); an unreadable catalog fails closed."""
    from llm_bawt.bot_tags.store import BotTagStore
    from llm_bawt.runtime_settings import BotProfileStore
    from llm_bawt.utils.config import Config

    try:
        engine = BotProfileStore(Config()).engine
        if engine is None:
            raise RuntimeError("bot profiles unavailable")
        return BotTagStore(engine).capabilities_by_tag()
    except Exception:
        raise BotAccessError("policy_unavailable") from None


def _live_states(profiles: list) -> dict[str, dict]:
    from llm_bawt.bot_live_state import BotIdentity, BotLiveStateReader
    from llm_bawt.utils.config import Config
    from llm_bawt.utils.db import get_shared_engine

    try:
        engine = get_shared_engine(Config())
    except Exception:
        logger.warning("bot live state: database unavailable", exc_info=True)
        engine = None
    return BotLiveStateReader(engine).read(
        BotIdentity(row.slug, row.bot_type, row.agent_backend) for row in profiles
    )


def _steerable(profiles: list) -> dict[str, bool | None]:
    """Whether a new run of each bot accepts a steer (TASK-1328).

    The dispatcher's own answer: ``bot_steer_caps`` of the bot as it loads it
    for a claim. A turn already running keeps the capabilities it bound with.
    A bot that can't be loaded is null (unknown), never false.
    """
    from llm_bawt.bots import BotManager, refresh_bots
    from llm_bawt.steer_capabilities import NEXT, bot_steer_caps
    from llm_bawt.utils.config import Config

    try:
        refresh_bots()
        manager = BotManager(Config())
    except Exception:
        logger.warning("bot steer capabilities: bot registry unavailable", exc_info=True)
        return {row.slug: None for row in profiles}
    out: dict[str, bool | None] = {}
    for row in profiles:
        try:
            bot = manager.get_bot(row.slug)
            out[row.slug] = None if bot is None else NEXT in bot_steer_caps(bot)
        except Exception:
            logger.warning("bot steer capabilities: %s unreadable", row.slug, exc_info=True)
            out[row.slug] = None
    return out


async def _add_task_titles(states: dict[str, dict]) -> None:
    """Fill ``title`` on each resolved turn task from BawtHub; null if unreadable."""
    tasks = [
        turn["task"]
        for state in states.values()
        for key in ("turn", "last_turn")
        if isinstance(turn := state.get(key), dict) and isinstance(turn.get("task"), dict)
    ]
    if not tasks:
        return
    refs = sorted({task["task_ref"] for task in tasks})
    found: dict = {}
    try:
        payload = await api_get("/refs", {"ref": refs})
        found = payload.get("tasks", {}) if isinstance(payload, dict) else {}
    except Exception:
        logger.warning("bot live state: task titles unavailable", exc_info=True)
    for task in tasks:
        match = found.get(task["task_ref"]) if isinstance(found, dict) else None
        if isinstance(match, dict) and match.get("shortId"):
            task["task_ref"] = match["shortId"]
        task["title"] = match.get("title") if isinstance(match, dict) else None


def _discovery_caller() -> tuple[str | None, str | None]:
    """(signed caller bot, its signed turn id) for discovery (TASK-1249).

    No credential is anonymous: (None, None). A supplied but bad or
    mismatched credential raises ``caller_unavailable``, never anonymous.
    """
    from .bot_access_identity import trusted_caller
    from .task_association import current_task_turn_context

    caller = trusted_caller()
    if caller is None:
        return None, None
    if caller.kind != "turn":
        return caller.bot_id, None
    try:
        turn = current_task_turn_context()
    except Exception:
        raise BotAccessError("caller_unavailable") from None
    if (turn.bot_id, turn.user_id) != (caller.bot_id, caller.user_id):
        raise BotAccessError("caller_unavailable")
    return caller.bot_id, turn.turn_id


def _route_facts(profiles: list, caller: str | None, turn_id: str | None
                 ) -> tuple[dict[str, dict], str | None]:
    """Per-bot model/provider/quota facts, plus the caller's provider (TASK-1249).

    The provider is the vendor of the bot's bound endpoint, never a guess from
    ``default_model``. Quota comes from the usage report that owns the
    endpoint's access path, read from cache only. A turn caller's provider is
    the model its signed turn runs on; any other caller's is its profile's.
    """
    from llm_bawt.service.usage import get_cached, usage_adapter_for_access_path
    from llm_bawt.service.usage.quota import QUOTA_UNKNOWN, Quota, quota_state
    from llm_bawt.utils.config import Config

    try:
        catalog = Config().ensure_model_catalog()
    except Exception:
        logger.warning("bot discovery: model catalog unavailable", exc_info=True)
        catalog = None

    def endpoint_of(row):
        if catalog is None or getattr(row, "endpoint_id", None) is None:
            return None
        try:
            return catalog.resolve_endpoint(int(row.endpoint_id))
        except Exception:
            return None

    facts: dict[str, dict] = {}
    caller_endpoint = None
    for row in profiles:
        endpoint = endpoint_of(row)
        if row.slug == caller:
            caller_endpoint = endpoint
        adapter = usage_adapter_for_access_path(endpoint.access_path.key) if endpoint else None
        quota = (quota_state(get_cached(adapter.provider), endpoint.model.key)
                 if adapter is not None else Quota(QUOTA_UNKNOWN))
        facts[row.slug] = {
            "endpoint_id": endpoint.id if endpoint else None,
            "model": endpoint.ref if endpoint else None,
            "provider": endpoint.model.vendor if endpoint else None,
            "quota": quota.state,
            "quota_checked_at": quota.checked_at,
        }
    if turn_id is not None and caller is not None:
        try:
            ref = turn_model(turn_id, caller)
        except Exception:
            logger.warning("bot discovery: turn log unavailable", exc_info=True)
            ref = None
        caller_endpoint = catalog.endpoint_by_ref(ref) if catalog is not None and ref else None
    return facts, caller_endpoint.model.vendor if caller_endpoint else None


#: How much of a failed turn's error text a discovery row carries.
_LAST_ERROR_CHARS = 160


def _last_errors(slugs: list[str]) -> dict[str, dict]:
    """Each bot's last finished turn, when it failed (TASK-2910).

    A bot whose latest ended turn errored is likely still broken (an exhausted
    subscription, a dead credential), so discovery shows the code, a short
    text and when. A later successful turn clears it. Unreadable: empty.
    """
    from sqlalchemy import text

    from llm_bawt.utils.config import Config
    from llm_bawt.utils.db import get_shared_engine

    try:
        with get_shared_engine(Config()).connect() as conn:
            rows = conn.execute(text(
                "SELECT p.slug, t.error_code, t.error_text, t.ended_at"
                " FROM unnest(CAST(:slugs AS text[])) AS p(slug)"
                " JOIN LATERAL (SELECT status, error_code, error_text, ended_at FROM turn_logs"
                "  WHERE bot_id = p.slug AND ended_at IS NOT NULL"
                "  ORDER BY created_at DESC LIMIT 1) t ON t.status = 'error'"
            ), {"slugs": slugs}).all()
    except Exception:
        logger.warning("bot discovery: last turn errors unavailable", exc_info=True)
        return {}
    return {slug: {k: v for k, v in (
        ("code", code),
        ("error", (error or "")[:_LAST_ERROR_CHARS] or None),
        ("at", ended.isoformat() if ended else None)) if v is not None}
        for slug, code, error, ended in rows}


async def _recent_work(slugs: list[str], limit: int) -> dict[str, dict]:
    """Each bot's recent cards and sessions (TASK-3261), refs as short ids; {} if unreadable."""
    from llm_bawt.bot_recent_work import merge_cards, recent_work as read_recent
    from llm_bawt.utils.config import Config
    from llm_bawt.utils.db import get_shared_engine

    def read() -> dict[str, dict]:
        with get_shared_engine(Config()).connect() as conn:
            return read_recent(conn, slugs, limit)

    try:
        work = await asyncio.to_thread(read)
    except Exception:
        logger.warning("bot discovery: recent work unavailable", exc_info=True)
        return {}
    refs = sorted({card["task"] for entry in work.values() for card in entry["cards"]})
    aliases: dict[str, str] = {}
    if refs:
        try:
            payload = await api_get("/refs", {"ref": refs})
            found = payload.get("tasks", {}) if isinstance(payload, dict) else {}
            aliases = {ref: match["shortId"] for ref, match in found.items()
                       if isinstance(match, dict) and match.get("shortId")}
        except Exception:
            logger.warning("bot discovery: recent work refs unresolved", exc_info=True)
    merge_cards(work, aliases, limit)
    return work


def _task_ref(turn: Any) -> str | None:
    task = turn.get("task") if isinstance(turn, dict) else None
    return task.get("task_ref") if isinstance(task, dict) else None


def _compact_bot(entry: dict) -> dict:
    """One short discovery row (TASK-2249); ``detail="full"`` keeps the rest."""
    row: dict[str, Any] = {"slug": entry["slug"], "tags": entry["tags"],
                           "capabilities": entry["capabilities"]}
    if entry.get("model"):
        row["model"] = entry["model"]
        row["endpoint_id"] = entry.get("endpoint_id")
    if entry.get("last_error"):
        row["last_error"] = entry["last_error"]
    if entry.get("provider"):
        row["provider"] = entry["provider"]
    if entry.get("quota") not in (None, "unknown"):
        row["quota"] = entry["quota"]
    state = entry.get("state")
    if not isinstance(state, dict):
        return row
    turn = state.get("turn")
    if isinstance(turn, dict):
        row["turn"] = {k: v for k, v in (("kind", turn.get("kind")), ("task", _task_ref(turn)),
                                         ("started_at", turn.get("started_at"))) if v is not None}
    last = state.get("last_turn")
    if isinstance(last, dict):
        row["last_turn"] = {k: v for k, v in (("ended_at", last.get("ended_at")),
                                              ("task", _task_ref(last))) if v is not None}
    queued = state.get("queued_deliveries")
    if isinstance(queued, dict) and queued.get("count"):
        row["queued"] = queued["count"]
    if state.get("gated") is not False:  # true, or null when unreadable
        row["gated"] = state.get("gated")
        gate = state.get("gate")
        if isinstance(gate, dict):
            row["gate"] = {k: v for k, v in gate.items() if k != "id" and v is not None}
    if state.get("pending_approvals"):
        row["pending_approvals"] = state["pending_approvals"]
    location = state.get("location")
    if isinstance(location, dict):
        row["location"] = location.get("house") or location.get("runtime")
        if location.get("house") and location.get("house_live") is not True:
            status = "down" if location.get("house_live") is False else "lease unknown"
            row["location"] = f'{location.get("runtime")} ({location["house"]} {status})'
    session = state.get("session")
    if isinstance(session, dict) and session.get("prompt_stale"):
        row["prompt_stale"] = True
    if state.get("steerable") is not True:  # false, or null when unknown
        row["steerable"] = state.get("steerable")
    if state.get("unavailable"):
        row["unavailable"] = state["unavailable"]
    return row


@mcp.tool(
    name="bots_list_available",
    access=Access.NOT_HISTORY,
    description=(
        "List inter-bot message targets with tags, model/endpoint_id and live state "
        "(busy/idle turn, queue, gate, approvals, session, last_error when its last turn "
        "failed); tag filters; recent_work=N adds each bot's last N cards with session, "
        "turns, context size and its main session. Private and inactive bots are hidden."
    ),
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def list_available_bots(
    tag: Annotated[str | None, Field(description="Only bots with this tag.")] = None,
    capability: Annotated[str | None, Field(
        description="Only bots whose tags grant this capability."
    )] = None,
    include_state: Annotated[bool, Field(
        description="Add state.turn.kind (idle/reserved/executing/ambiguous) and the other live fields."
    )] = True,
    location: Annotated[str | None, Field(
        description="Only bots on claude-code-bridge, house, hN or app."
    )] = None,
    detail: Annotated[Literal["compact", "full"], Field(
        description='"compact" (default): one short row per bot. "full": every route and state field.'
    )] = "compact",
    recent_work: Annotated[int, Field(
        ge=0, le=10,
        description="Add each bot's last N cards (0 = off): session, last progress, turns, resident context, compactions, and its main session.",
    )] = 0,
) -> list[dict]:
    """List bots available as inter-bot message targets, each with its tags.

    Read in-process (TASK-1329). Private and inactive bots are never listed. An
    unreadable policy or profile table raises ``policy_unavailable``, never an
    unfiltered or partial list. An unknown ``tag`` raises instead of matching
    nothing.

    ``capabilities`` (TASK-1249) is the sorted union of the capability tokens
    of the bot's tags; ``capability`` filters on it. Tokens are operator data
    and opaque here. An unknown ``capability`` raises like an unknown tag.

    Route facts (TASK-1249): ``model`` is the bound endpoint ref and
    ``provider`` its model vendor, null when unbound. ``quota`` is
    available/exhausted/unknown from cached usage for that access path, with
    ``quota_checked_at`` (unix seconds) of the snapshot. A signed caller is
    left out of the list, and ``same_provider_as_caller`` is a bool only when
    both providers are known; an unsigned caller gets null and is not excluded.

    ``state`` (TASK-1400) is an advisory, unlocked read: turn comes from the
    admission classifier, so it matches what a send would see at that moment.
    A source that can't be read is named in ``state.unavailable`` with null
    fields, never reported as idle. Task counts live in BawtHub (``tasks_list``).
    ``state.turn.task``/``state.last_turn.task`` (TASK-1754): the task that turn
    works on, ``{task_ref, title, source}``; source is association, delivery or
    mutation; null when none resolves.
    ``state.location`` (TASK-2116): where the bot's new turns run, resolved like
    the dispatcher (house lease, then the backend's bridge), never from the
    model; see ``llm_bawt.bot_location``. ``location`` filters on it.
    ``state.steerable`` (TASK-1328): whether a message sent while the bot is
    busy can steer its next run instead of queueing as a new turn; the
    dispatcher's own ``bot_steer_caps`` answer, null when unknown.

    ``detail`` (TASK-2249): "compact" (default) projects each bot to
    ``_compact_bot`` (slug, tags, capabilities, provider, non-unknown quota,
    turn/last turn kind, task ref and time, queued, gated/gate, approvals,
    location, prompt_stale, steerable only when not true, unavailable); empty
    and null fields are left out, except ``steerable: null`` (unknown).
    "full" returns every field above.

    ``recent_work`` (TASK-3261): with N > 0 each row gains ``recent_work``:
    ``main`` (the bot's active chat session) and ``cards``, its last N cards
    newest first as ``{task, session, last, turns, resident_k, compactions}``
    over the last 72 hours; see ``llm_bawt.bot_recent_work``. Off by default.
    """
    from llm_bawt.bot_location import location_runtimes, read_locations

    caller, turn_id = _discovery_caller()
    # Policy first: a profile created after the snapshot is unknown, so hidden.
    access = await _policy_resolver().resolve()
    wanted = None
    if tag is not None:
        wanted = tag.strip().lower()
        if wanted not in access.tags.catalog:
            raise ValueError(f"unknown tag {tag!r}")
    by_tag = await asyncio.to_thread(_role_capabilities)

    def capabilities_of(slug: str) -> list[str]:
        return sorted({c for t in access.tags.tags.get(slug, ()) for c in by_tag.get(t, ())})

    wanted_capability = None
    if capability is not None:
        wanted_capability = capability.strip()
        if not any(wanted_capability in caps for caps in by_tag.values()):
            raise ValueError(f"unknown capability {capability!r}")
    every = await asyncio.to_thread(_profile_rows)
    profiles = [
        row for row in every
        if access.tags.excluded_reason(row.slug) is None
        and row.slug != caller
        and (wanted is None or wanted in access.tags.tags.get(row.slug, ()))
        and (wanted_capability is None or wanted_capability in capabilities_of(row.slug))
    ]
    wanted_location = (location or "").strip().lower() or None  # blank = no filter
    locations = await read_locations(profiles) if include_state or wanted_location else {}
    if wanted_location is not None:
        profiles = [row for row in profiles
                    if wanted_location in location_runtimes(locations[row.slug])]
    # The caller's own row may be hidden from the list but still names its route.
    routed = profiles + [row for row in every if row.slug == caller]
    facts, caller_provider = await asyncio.to_thread(_route_facts, routed, caller, turn_id)
    states = await asyncio.to_thread(_live_states, profiles) if include_state and profiles else {}
    steerable = await asyncio.to_thread(_steerable, profiles) if include_state and profiles else {}
    errors = (await asyncio.to_thread(_last_errors, [row.slug for row in profiles])
              if include_state and profiles else {})
    await _add_task_titles(states)
    work = await _recent_work([row.slug for row in profiles], recent_work) if recent_work else {}
    listed = []
    for row in profiles:
        route = facts[row.slug]
        known = caller is not None and None not in (route["provider"], caller_provider)
        same = route["provider"] == caller_provider if known else None
        entry = {
            "slug": row.slug,
            "name": row.name or row.slug,
            "bot_type": normalize_bot_type(row.bot_type, row.agent_backend),
            "description": row.description or "",
            "default_model": row.default_model or "",
            "agent_backend": row.agent_backend,
            "tags": sorted(access.tags.tags.get(row.slug, ())),
            "capabilities": capabilities_of(row.slug),
            **route,
            "same_provider_as_caller": same,
        }
        if include_state:
            entry["state"] = {**states[row.slug], "location": locations[row.slug],
                              "steerable": steerable.get(row.slug)}
            if errors.get(row.slug):
                entry["last_error"] = errors[row.slug]
        row_out = entry if detail == "full" else _compact_bot(entry)
        if row.slug in work:
            row_out["recent_work"] = work[row.slug]
        listed.append(row_out)
    return listed
