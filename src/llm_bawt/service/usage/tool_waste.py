"""Per-bot tool-result waste report (TASK-1614).

Ranks tool x bot rows by estimated token-request exposure so the next fixes
(cache/trim a static payload, prompt guidance against refetches, trim an
oversized payload) can be routed to an owner. Read-only over rows that are
already stored; computed on request, no rollup table.

Only aggregate numbers leave this module: never arguments, results, commands
or hashes.

Definitions (see the TASK-1614 design):

* Epoch: a run of turns sharing one non-null ``turn_logs.agent_session_key``.
  A turn whose ``token_usage_json`` records a successful compaction starts a
  new epoch. A turn with a null key is its own epoch. The window start also
  starts an epoch (earlier turns are not fetched).
* Scope: a call's producing response (``tool_call_records.response_id`` ->
  ``llm_response_records``). ``host_parent`` null = main stream; anything else
  is a worker result, whose exposure/refetch status is unknown and unranked.
* Verified tokens: ``result_accounting`` equals the current producer version.
* Refetch candidate: a later main-stream call in the same epoch with the same
  tool and the same non-null hash.
* Exposure: verified tokens x the number of later main-stream responses in the
  same epoch. Order = (turn created_at, turn id, first_seen_seq, response_id);
  ``first_seen_seq`` is only meaningful within a turn. Epochs with a turn that
  has no response rows, or with an unlinked call, have unknown exposure.
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable, Iterator, Mapping, Sequence

from sqlalchemy import bindparam, text

from agent_bridge.tool_results import TOOL_RESULT_ACCOUNTING_VERSION

from ...sessions.turn_log_schema import CONTEXT_ACTION_SQL

MAX_DAYS = 30
TOP_N = 20
LOW_SAMPLE_CALLS = 20
STATIC_SHARE = 0.8
STATIC_MIN_CALLS = 50
STATIC_MIN_SESSIONS = 5
REFETCH_SHARE = 0.3
OVERSIZED_P95_TOKENS = 8000

# First chip wins the owner, in this order.
CLASS_ORDER = ("oversized", "static", "refetch")
OWNERS = {
    "oversized": "tool coder (payload trim)",
    "static": "tool coder (cache or trim)",
    "refetch": "prompt registry and bot coordinator",
}


def _compacted(token_usage_json: str | None) -> bool:
    try:
        usage = json.loads(token_usage_json) if token_usage_json else None
    except (TypeError, ValueError):
        return False
    return (isinstance(usage, dict) and usage.get("context_action") == "compact"
            and usage.get("context_action_outcome") == "success")


BATCH_ROWS = 2000


def _rows(result) -> Iterator[dict]:
    """Rows as plain dicts, converted a small batch at a time.

    The driver holds the GIL while it converts rows, so one ``fetchall`` of a
    30-day window froze the app's event loop although this runs in a worker
    thread. Waiting for the query itself releases the GIL.
    """
    keys = tuple(result.keys())
    while batch := result.cursor.fetchmany(BATCH_ROWS):
        for row in batch:
            yield dict(zip(keys, row))
    result.close()


def fetch(conn, *, days: int, protected: Sequence[str], now: datetime | None = None
          ) -> tuple[Iterator[dict], Iterator[dict], Iterator[dict]]:
    """Windowed rows for :func:`compute`, protected and bot-less rows excluded in SQL.

    The queries have run when this returns; the rows can be read once, while
    ``conn`` is open.
    """
    days = max(1, min(int(days), MAX_DAYS))
    since = (now or datetime.now(timezone.utc)) - timedelta(days=days)
    # NOT IN needs a value; compute() drops blank bot ids anyway.
    prot = sorted({p.lower() for p in protected}) or [""]
    params = {"since": since, "prot": prot}
    calls = _rows(conn.execute(text("""
        SELECT c.bot_id, c.turn_id, c.tool_name, c.response_id, c.result_total_tokens,
               c.result_accounting, c.result_sha256
        FROM tool_call_records c
        WHERE c.created_at >= :since AND c.bot_id IS NOT NULL
          AND lower(c.bot_id) NOT IN :prot
    """).bindparams(bindparam("prot", expanding=True)), params))
    turns = _rows(conn.execute(text("""
        SELECT t.id, t.bot_id, t.created_at, t.agent_session_key
        FROM turn_logs t
        WHERE t.created_at >= :since AND t.bot_id IS NOT NULL
          AND lower(t.bot_id) NOT IN :prot
    """).bindparams(bindparam("prot", expanding=True)), params))
    # Usage JSON is several KB per turn and only compaction is read from it, so
    # fetch it for the few turns that record a context action (partial index).
    usage = dict(conn.execute(text(f"""
        SELECT id, token_usage_json FROM turn_logs
        WHERE created_at >= :since AND {CONTEXT_ACTION_SQL}
    """), {"since": since}).all())
    responses = _rows(conn.execute(text("""
        SELECT r.turn_id, r.response_id, r.host_parent, r.first_seen_seq
        FROM llm_response_records r JOIN turn_logs t ON t.id = r.turn_id
        WHERE t.created_at >= :since AND t.bot_id IS NOT NULL
          AND lower(t.bot_id) NOT IN :prot
    """).bindparams(bindparam("prot", expanding=True)), params))
    return calls, ({**t, "token_usage_json": usage.get(t["id"])} for t in turns), responses


def _p95(values: list[int]) -> int | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]


@dataclass(slots=True)
class _Group:
    """Running totals for one tool x bot."""

    tool: str
    bot: str
    calls: int = 0
    main_calls: int = 0
    without_tokens: int = 0
    without_hash: int = 0
    unverified_tokens: int = 0
    worker_calls: int = 0
    worker_verified_tokens: int = 0
    refetches: int = 0
    refetch_tokens: int = 0
    known: int = 0
    exposure: int = 0
    verified: list[int] = field(default_factory=list)
    # epoch -> [calls, exposure], until every call has shown which epochs are complete.
    by_epoch: dict[int, list[int]] = field(default_factory=dict)


def _epochs(turns: Iterable[Mapping[str, Any]], prot: set[str]
            ) -> tuple[list[list[str]], dict[str, int], dict[str, str]]:
    """Turn ids per epoch in order, each turn's epoch, and each turn's session."""
    session_of: dict[str, str] = {}
    by_session: dict[str, list[tuple]] = defaultdict(list)
    for t in turns:
        if not t.get("bot_id") or t["bot_id"].lower() in prot:
            continue
        key = t.get("agent_session_key")
        session = session_of[t["id"]] = f"s:{key}" if key else f"t:{t['id']}"
        by_session[session].append((t["created_at"], t["id"], _compacted(t.get("token_usage_json"))))
    epochs: list[list[str]] = []
    epoch_of: dict[str, int] = {}
    for members in by_session.values():
        members.sort()
        for i, (_, turn_id, compacted) in enumerate(members):
            if i == 0 or compacted:
                epochs.append([])
            epochs[-1].append(turn_id)
            epoch_of[turn_id] = len(epochs) - 1
    return epochs, epoch_of, session_of


def _later_responses(responses: Iterable[Mapping[str, Any]], epochs: list[list[str]],
                     epoch_of: Mapping[str, int]) -> dict[str, dict[str, int | None]]:
    """turn -> response -> main responses after it in its epoch; None for a worker response."""
    by_turn: dict[str, dict[str, int | None]] = {}
    for r in responses:
        if r["turn_id"] in epoch_of:
            by_turn.setdefault(r["turn_id"], {})[r["response_id"]] = (
                r["first_seen_seq"] if r.get("host_parent") is None else None)
    for turn_ids in epochs:
        later = 0
        for turn_id in reversed(turn_ids):
            seqs = by_turn.get(turn_id, {})
            main = sorted(((seq, rid) for rid, seq in seqs.items() if seq is not None), reverse=True)
            for _, rid in main:
                seqs[rid] = later
                later += 1
    return by_turn


def compute(calls: Iterable[Mapping[str, Any]], turns: Iterable[Mapping[str, Any]],
            responses: Iterable[Mapping[str, Any]], *, protected: Sequence[str] = ()) -> dict:
    """Per-bot totals and ranked tool x bot rows. Pure; inputs are fetched rows.

    Reads each input once and keeps totals, not rows: hundreds of thousands of
    live row objects make single sorts, frees and garbage collections long
    enough to stall the app's event loop.
    """
    prot = {p.lower() for p in protected}
    epochs, epoch_of, session_of = _epochs(turns, prot)
    later_of = _later_responses(responses, epochs, epoch_of)

    # An epoch is incomplete if any of its turns lacks response rows or a call is unlinked.
    incomplete = {epoch for turn_id, epoch in epoch_of.items() if turn_id not in later_of}

    groups: dict[tuple[str, str], _Group] = {}
    # Refetch candidates: main stream, same epoch + tool + non-null hash, after the first.
    # epoch -> (tool, hash) -> its earliest call so far: (later responses, verified tokens, group).
    firsts: dict[int, dict[tuple, tuple]] = defaultdict(dict)
    hashes: dict[str, Counter] = defaultdict(Counter)
    sessions: dict[str, set] = defaultdict(set)
    for c in calls:
        bot = c.get("bot_id")
        if not bot or bot.lower() in prot:
            continue
        tool = c.get("tool_name") or "unknown"
        g = groups.get((tool, bot))
        if g is None:
            g = groups[(tool, bot)] = _Group(tool, bot)
        g.calls += 1
        tokens, digest, turn_id = c.get("result_total_tokens"), c.get("result_sha256"), c.get("turn_id")
        verified = tokens is not None and c.get("result_accounting") == TOOL_RESULT_ACCOUNTING_VERSION
        if verified:
            g.verified.append(tokens)
        elif tokens is None:
            g.without_tokens += 1
        else:
            g.unverified_tokens += tokens
        if digest is None:
            g.without_hash += 1
        else:
            hashes[tool][digest] += 1
        epoch = epoch_of.get(turn_id)
        if epoch is None:
            continue  # no fetched turn: scope and exposure stay unknown
        sessions[tool].add(session_of[turn_id])
        linked = later_of.get(turn_id, {})
        response_id = c.get("response_id")
        if response_id not in linked:
            incomplete.add(epoch)
            continue
        later = linked[response_id]
        if later is None:
            g.worker_calls += 1
            if verified:
                g.worker_verified_tokens += tokens
            continue
        g.main_calls += 1
        if verified:
            pending = g.by_epoch.setdefault(epoch, [0, 0])
            pending[0] += 1
            pending[1] += tokens * later
        if digest is not None:
            # Count every call, then take each key's earliest one back out below.
            counted = tokens if verified else 0
            g.refetches += 1
            g.refetch_tokens += counted
            first = firsts[epoch].get((tool, digest))
            if first is None or later > first[0]:
                firsts[epoch][(tool, digest)] = (later, counted, g)

    while firsts:
        for _, counted, g in firsts.popitem()[1].values():
            g.refetches -= 1
            g.refetch_tokens -= counted

    bots: dict[str, dict] = {}
    for g in groups.values():
        for epoch, (known, exposure) in g.by_epoch.items():
            if epoch not in incomplete:
                g.known += known
                g.exposure += exposure
        b = bots.setdefault(g.bot, {
            "bot_id": g.bot, "calls": 0, "verified_tokens": 0, "unverified_tokens": 0,
            "calls_without_tokens": 0, "calls_without_hash": 0, "worker_calls": 0,
            "worker_verified_tokens": 0, "refetch_candidates": 0, "refetch_candidate_tokens": 0,
            "exposure_tokens": 0, "exposure_unknown_calls": 0})
        b["calls"] += g.calls
        b["verified_tokens"] += sum(g.verified)
        b["unverified_tokens"] += g.unverified_tokens
        b["calls_without_tokens"] += g.without_tokens
        b["calls_without_hash"] += g.without_hash
        b["worker_calls"] += g.worker_calls
        b["worker_verified_tokens"] += g.worker_verified_tokens
        b["refetch_candidates"] += g.refetches
        b["refetch_candidate_tokens"] += g.refetch_tokens
        b["exposure_tokens"] += g.exposure
        b["exposure_unknown_calls"] += g.calls - g.known

    # Static is a property of the tool across all (visible) bots. Calls without
    # a fetched turn add no session diversity.
    tool_calls: Counter = Counter()
    for g in groups.values():
        tool_calls[g.tool] += g.calls
    static_tools = {
        tool for tool, n in tool_calls.items()
        if n >= STATIC_MIN_CALLS and len(sessions.get(tool, ())) >= STATIC_MIN_SESSIONS
        and tool in hashes and max(hashes[tool].values()) / n >= STATIC_SHARE}

    ranked, low_sample = [], []
    for g in groups.values():
        if not g.known:
            continue  # unverified, worker or unlinked only: never ranked
        p95 = _p95(g.verified)
        row = {"tool_name": g.tool, "bot_id": g.bot, "calls": g.calls, "ranked_calls": g.known,
               "hash_coverage": round((g.calls - g.without_hash) / g.calls, 4),
               "verified_tokens": sum(g.verified),
               "exposure_tokens": g.exposure,
               "refetch_candidates": g.refetches, "p95_verified_tokens": p95,
               "classes": [], "owner": None, "low_sample": g.calls < LOW_SAMPLE_CALLS}
        if row["low_sample"]:
            low_sample.append(row)
            continue
        met = {"oversized": p95 is not None and p95 >= OVERSIZED_P95_TOKENS,
               "static": g.tool in static_tools,
               "refetch": bool(g.main_calls) and g.refetches / g.main_calls >= REFETCH_SHARE}
        row["classes"] = [c for c in CLASS_ORDER if met[c]]
        row["owner"] = OWNERS[row["classes"][0]] if row["classes"] else None
        ranked.append(row)
    order = lambda r: (-r["exposure_tokens"], r["bot_id"], r["tool_name"])  # noqa: E731
    ranked.sort(key=order)
    low_sample.sort(key=order)
    return {"bots": sorted(bots.values(), key=lambda b: (-b["verified_tokens"], b["bot_id"])),
            "ranked": ranked[:TOP_N], "low_sample": low_sample[:TOP_N]}


def report(conn, *, days: int, protected: Sequence[str], now: datetime | None = None) -> dict:
    calls, turns, responses = fetch(conn, days=days, protected=protected, now=now)
    return compute(calls, turns, responses, protected=protected)
