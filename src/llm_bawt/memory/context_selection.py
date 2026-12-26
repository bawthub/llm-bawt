"""Which stored history rows a chat turn or an agent seed carries (TASK-612/3992).

``select_context`` is the one place that decides this. It reads no settings, no
session and no database: ``HistoryManager.build_context_payload`` resolves
those and passes them in, including the reader for a summary's source rows.
"""

from __future__ import annotations

import logging
import time
from copy import copy
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Callable

from ..models.message import Message
from ..persona_markers import is_persona_marker
from ..utils.token_estimate import estimate_message_tokens
from .cut_off_text import as_model_reads

if TYPE_CHECKING:
    from agent_bridge.maintenance import SeedSize

    from .dreams import Dream
    from .session_compaction import CompactionWindow

logger = logging.getLogger(__name__)

# A role='system' row that carries tool-execution evidence rather than the
# persona/system prompt. Detected by content prefix so the two are separable in
# the context payload (chat keeps these; the plain system row is discarded by
# both delivery modes).
# "[Tool Results" also matches the CLI's timestamped "[Tool Results @ ...]" rows.
TOOL_RESULT_PREFIXES = ("[Tool Results]", "[Tool Results @ ", "[Tools used:")


class ContextBudgetError(RuntimeError):
    """The system prompt alone exceeds the physical prompt budget.

    TASK-612: the ONE hard-fail in the allocation ladder. Every other budget
    shortfall degrades and logs (shed summaries, then trim raw, but never below
    the newest complete turn). If the system prompt cannot fit the model's
    prompt budget there is nothing sane to send, so we fail loudly rather than
    ship a silently-truncated system prompt.
    """


@dataclass(frozen=True)
class ContextLimits:
    """The bot's Tier-3 settings that bound what is carried."""

    history_tokens: int
    max_age_hours: int
    summary_count: int
    compact_summaries: bool


@dataclass(frozen=True)
class SeedWindow:
    """A ``/new 1h`` or ``/new 30k`` size (TASK-3395) replacing the raw-history limits.

    ``anchor`` is the reset time a minutes window counts back from. ``ceiling``
    is the compaction target, so a large size can never start a session at its
    compact threshold; None leaves only the prompt budget.
    """

    size: "SeedSize"
    anchor: float
    ceiling: int | None = None

    @property
    def since(self) -> float | None:
        return self.anchor - self.size.minutes * 60 if self.size.minutes else None


@dataclass
class ContextPayload:
    """The rows one conversation carries, for BOTH chat turns and agent seeds.

    Every bucket holds only what was selected. The caller reads the view that
    matches its delivery: ``inline_history`` for a chat turn, ``seed_messages``
    for an agent's cold start.
    """

    system_messages: list = field(default_factory=list)   # plain persona/system rows
    summary_messages: list = field(default_factory=list)
    # TASK-3001: tool evidence + user/assistant rows in their original order.
    conversation_messages: list = field(default_factory=list)
    # TASK-2999: what bounded this selection, for the seed preview and the
    # /new receipt. None without a token budget.
    assembly: dict | None = None

    @property
    def regular_messages(self) -> list:
        return [m for m in self.conversation_messages if not is_tool_result_system(m)]

    @property
    def inline_history(self) -> list:
        """Rows a CHAT turn appends after its own system-prompt builder.

        Summaries first, then the conversation with tool evidence in its
        original place (TASK-3001: hoisting new tool rows to the front changed
        the prompt prefix every turn). The plain persona system row is omitted —
        the chat path builds its own.
        """
        return self.summary_messages + self.conversation_messages

    @property
    def seed_messages(self) -> list:
        """Rows an AGENT cold-start seed carries: summaries + conversation, no
        system rows at all (the SDK injects its own byte-stable system prompt —
        TASK-288).
        """
        return self.summary_messages + self.regular_messages


def is_tool_result_system(msg) -> bool:
    if getattr(msg, "role", "") != "system":
        return False
    content = getattr(msg, "content", "") or ""
    return content.startswith(TOOL_RESULT_PREFIXES)


def estimate_messages_tokens(messages: list) -> int:
    """Estimate total tokens for a list of Message objects.

    Adds a small per-message overhead for role/framing.
    """
    return sum(estimate_message_tokens(m.content) for m in messages)


def raw_history_cap(budget: int, history_tokens: int) -> int:
    """Raw-history token cap for ``budget`` (TASK-2395).

    ``history_tokens`` bounded by the physical budget, or the whole budget when
    ``history_tokens`` <= 0. A bounded read sized by this cap returns
    everything the fill can use.
    """
    return budget if history_tokens <= 0 else min(history_tokens, budget)


# Fewer tokens than the messages behind a summary normally hold. When they hold
# less, HistoryManager reads further back.
_SUMMARY_SOURCE_TOKENS = 100


def summary_read_limit(summary_count: int, raw_cap: int) -> int:
    """How many of the newest summaries a bounded read should return.

    The newest summaries are opened back into their messages while those fit
    ``raw_cap``, and ``summary_count`` counts only the ones left (TASK-2999).
    A read of ``summary_count`` alone would come up short by every one opened.
    """
    return max(0, summary_count) + max(0, raw_cap) // _SUMMARY_SOURCE_TOKENS


def compact_summary(content: str, *, enabled: bool = True) -> str:
    """Reduce summary verbosity for prompt context while preserving key continuity."""
    text = (content or "").strip()
    if not text or not enabled:
        return text

    lines = [line.rstrip() for line in text.splitlines() if line.strip()]
    if not lines:
        return text

    from .summarization import compress_structured_summary_text, extract_summary_sections

    prefix_lines: list[str] = []
    sections = extract_summary_sections(compress_structured_summary_text(text))
    # Only exact empty-section markers are absent, never factual sentences
    # containing words such as "none". Stored summaries stay untouched.
    absent = {"n/a", "na", "none", "none stated", "not applicable", "not stated", "nothing", "-"}

    def optional_section(key: str) -> str:
        value = (sections.get(key) or "").strip()
        marker = value.strip("-*• \t").rstrip(".").strip().casefold()
        return "" if marker in absent else value

    for line in lines:
        lowered = line.lower()
        if lowered.startswith("[historical summary]"):
            continue
        if lowered.startswith(("summary:", "key details:", "intent:", "tone:", "open loops:")):
            # Only metadata preceding the first section is a prefix.
            # Multiline section text (including an N/A marker) is not.
            break
        # Keep non-section metadata prefix lines (legacy lines like "On YYYY-MM-DD...").
        # Exclude bullet lines — they belong to a section (e.g. Key Details) and would
        # otherwise be hoisted to the top AND duplicated inside their section body.
        if ":" not in line and not line.startswith("[") and not line.lstrip().startswith(("-", "*", "•")):
            prefix_lines.append(line)

    compact_lines = prefix_lines[:2]
    section_summary = (sections.get("summary") or "").strip()
    if section_summary:
        compact_lines.append(section_summary)
    # TASK-2725: how the person felt is part of what a companion remembers.
    for label, key in (("Details", "key_details"), ("Intent", "intent"),
                       ("Feeling", "tone"), ("Open", "open_loops")):
        value = optional_section(key)
        if value:
            compact_lines.append(f"{label}: {value}")

    # Legacy fallback: keep as-is if we couldn't identify structured sections.
    return "\n".join(compact_lines).strip() if compact_lines else text


#: Tokens of whole dreams carried between summaries (TASK-4517); the oldest
#: past it keep one line. Fixed, so the same dreams stay whole turn after turn.
WHOLE_DREAM_TOKENS = 4000


def _dream_row(dream: "Dream") -> Message:
    from .dreams import context_text

    return Message(role="assistant", content=context_text(dream), timestamp=dream.at,
                   session_id=dream.session_id, dream=True)


def _with_dreams(rows: list, dreams: "list[Dream]", in_flight=None) -> list:
    """``rows`` with each dream at the time it happened (TASK-4061).

    A dream reads as the bot's own row that says it is one. It always comes
    before ``in_flight``, the message being answered.
    """
    merged = list(rows)
    for dream in dreams:
        at = next((i for i, m in enumerate(merged)
                   if m is in_flight or (m.timestamp and m.timestamp > dream.at)), len(merged))
        merged.insert(at, _dream_row(dream))
    return merged


def _summary_view(msg: Message, compact: bool) -> Message:
    # TASK-3001: an absolute date, not "3 hours ago". A relative age changes
    # between turns and breaks the cached prompt prefix.
    when = "undated"
    if msg.timestamp:
        when = datetime.fromtimestamp(msg.timestamp).astimezone().strftime("%Y-%m-%d %H:%M")
    return Message(
        role="summary",
        content=f"[Previous conversation, {when}]\n{compact_summary(msg.content, enabled=compact)}",
        summary_start=getattr(msg, "summary_start", None),
        timestamp=msg.timestamp,
        db_id=msg.db_id,
        session_id=getattr(msg, "session_id", None),
    )


def _fit_summaries(summaries: list, dreams: "dict[str | None, list[Dream]]",
                   room: int | None) -> tuple[list, int, int]:
    """``(rows, summaries carried, tokens)``: the newest summaries that fit ``room``, with their dreams.

    A dream goes whole, just before the summary that covers its stretch, and
    leaves with it. The summary model never sees one. Summaries are picked with
    every dream as one line, so a dream never costs a summary its place. Then the
    newest dreams go whole while they fit; from the first that doesn't, the line stays.
    ``room`` None is no limit.
    """
    from .dreams import gist_line

    def with_lines(summary: Message, lines: "list[Dream]") -> Message:
        if not lines:
            return summary
        view = copy(summary)
        view.content = "\n".join((summary.content, *map(gist_line, lines)))
        return view

    of = {id(s): dreams.get(s.db_id, []) if s.db_id else [] for s in summaries}
    lined = [with_lines(s, of[id(s)]) for s in summaries]
    fitting, used = (lined, estimate_messages_tokens(lined)) if room is None else _newest_fitting(lined, room)
    carried = summaries[len(summaries) - len(fitting):]

    whole: set[str] = set()
    dream_tokens = 0
    for dream in sorted((d for s in carried for d in of[id(s)]), key=lambda d: d.at, reverse=True):
        cost = estimate_messages_tokens([_dream_row(dream)])
        # Its line is still counted in ``used``, which only leaves a little room over.
        if dream_tokens + cost > WHOLE_DREAM_TOKENS or (room is not None and used + dream_tokens + cost > room):
            break
        whole.add(dream.id)
        dream_tokens += cost

    rows: list = []
    for summary in carried:
        rows += [_dream_row(d) for d in of[id(summary)] if d.id in whole]
        rows.append(with_lines(summary, [d for d in of[id(summary)] if d.id not in whole]))
    return rows, len(carried), estimate_messages_tokens(rows)


def _conversation_view(msg):
    """The model-visible form of a stored row, or None to leave it out (TASK-3394).

    A bare ``/new`` and its reset receipt are bookkeeping, not conversation.
    ``/new <message>`` reads as the message it carried. A cut-off reply reads
    without its note and is marked ``cut_off`` (TASK-4339), and so does a failed one. Same rule for chat
    context and agent seeds, from the one shared /new parser.
    """
    from agent_bridge.maintenance import is_reset_bookkeeping, new_command_follow_up

    role = getattr(msg, "role", None)
    content = getattr(msg, "content", None)
    if role not in ("user", "assistant") or not isinstance(content, str):
        return msg
    if is_reset_bookkeeping(role, content):
        return None
    if role == "user":
        shown = new_command_follow_up(content)
        if shown is None:
            return msg
    else:
        shown = as_model_reads(role, content)
        if shown == content:
            return msg
        if not shown:
            return None  # TASK-4347: only a failure note; the bot said nothing
    view = copy(msg)
    view.content = shown
    view.cut_off = role == "assistant"
    return view


def _sort_rows(messages: list, *, inline: bool, compact: bool,
               dreams: "dict[str | None, list[Dream]]") -> tuple[list, list, list]:
    """``(plain system, summaries, raw)`` in stored order.

    Tool evidence and persona markers are conversation, not persona, so they
    ride the raw stream and its budget. A seed drops every system row, so they
    are left out of it rather than spend its budget on rows it won't carry.
    """
    system, summaries, raw = [], [], []
    last = messages[-1] if messages else None
    for msg in messages:
        if is_tool_result_system(msg) or is_persona_marker(msg):
            if inline:
                raw.append(msg)
        elif msg.role == "system":
            system.append(msg)
        elif msg.role == "summary":
            summaries.append(_summary_view(msg, compact))
        elif msg.role == "user" and not (msg.content or "").strip() and msg is not last:
            # TASK-3212: a stored image-only user row has no text to send,
            # and providers reject an empty earlier message. The in-flight
            # message (last) keeps its slot for this turn's image bytes.
            continue
        elif inline and msg is last:
            # The in-flight message reaches its turn as typed; the /new
            # executors rewrite their own outbound copy.
            raw.append(msg)
        else:
            # TASK-3394: a past /new and its receipt never reach the model.
            view = _conversation_view(msg)
            if view is not None:
                raw.append(view)
    return system, summaries, _with_dreams(raw, dreams.get(None, []), last if inline else None)


def _within_age(raw: list, max_age_hours: int) -> list:
    """TASK-647: drop raw rows older than the bot's age limit; 0 = unlimited.

    Summaries keep their own temporal framing and are bounded by count. Rows
    without a timestamp are kept. If the whole newest turn is older, nothing
    forces it back in: an age limit asks for stale raw context NOT to be carried.
    """
    if max_age_hours <= 0:
        return raw
    cutoff = time.time() - max_age_hours * 3600
    kept = [m for m in raw if not m.timestamp or m.timestamp >= cutoff]
    if len(kept) != len(raw):
        logger.info(
            "history_max_age_hours=%s: dropped %s/%s raw messages older than the cutoff.",
            max_age_hours, len(raw) - len(kept), len(raw),
        )
    return kept


def _raw_caps(
    raw: list, *, history_tokens: int, headroom: int,
    compaction: "CompactionWindow | None", in_flight, session_id: str | None,
) -> tuple[int, int]:
    """The ONE place the raw-history cap is decided: ``(raw_cap, expand_cap)``.

    Rows before the current session are its continuity seed, bounded at
    ``history_tokens`` like every seed (TASK-3394). With turn-end compaction
    (TASK-3189) the current session's own rows grow unchanged up to the
    compact threshold; a new session (typed /new or the idle gap) therefore
    starts back at seed size. Without compaction the window slides at
    ``history_tokens``.
    """
    raw_cap = raw_history_cap(headroom, history_tokens)
    if compaction is None:
        return raw_cap, raw_cap
    current = [
        m for m in raw
        if m is in_flight or (session_id and getattr(m, "session_id", None) == session_id)
    ]
    grown = max(raw_cap, estimate_messages_tokens(current))
    raw_cap = min(grown, compaction.threshold, headroom)
    # Re-expanding summaries only up to the compaction target keeps a
    # fresh compaction from being undone on the next turn.
    return raw_cap, min(compaction.target, raw_cap)


def _expand_summaries(
    raw: list, summaries: list, cap: int, read_source: Callable[[str], list],
    *, since: float | None,
) -> tuple[list, list, int, str | None]:
    """Replace the newest summaries with their source messages while they fit ``cap``.

    Returns ``(raw, summaries, expanded_count, stop)`` (TASK-2999). Stops at
    the first summary whose messages don't fit or can't be read, so the raw
    stream stays contiguous back from the newest row and summaries cover only
    what is older.

    ``since`` (TASK-3395, a /new time window) keeps only source rows from that
    time on; a summary straddling it is replaced by its in-window rows, never
    sent alongside them, and expansion stops there.
    """
    used = estimate_messages_tokens(raw)
    if used >= cap:
        return raw, summaries, 0, "cap"
    older: list = []
    kept = list(summaries)
    expanded, stop = 0, None
    while kept:
        key = kept[-1].db_id
        if not key:
            break
        rows = read_source(key)
        straddles = False
        if since is not None:
            in_window = [m for m in rows if not m.timestamp or m.timestamp >= since]
            straddles = len(in_window) < len(rows)
            rows = in_window
        if not rows:
            stop = "window" if since is not None else None
            break
        cost = estimate_messages_tokens(rows)
        if used + cost > cap:
            stop = "cap"
            break
        older = rows + older
        used += cost
        kept.pop()
        expanded += 1
        if straddles:
            stop = "window"
            break
    return older + raw, kept, expanded, stop


def _newest_fitting(rows: list, room: int) -> tuple[list, int]:
    """The longest newest suffix of ``rows`` within ``room`` tokens, and its cost."""
    start, used = len(rows), 0
    while start:
        cost = estimate_messages_tokens([rows[start - 1]])
        if used + cost > room:
            break
        used += cost
        start -= 1
    return rows[start:], used


def _newest_turn(raw: list) -> list:
    """The newest complete turn: back through the most recent user message."""
    for i in range(len(raw) - 1, -1, -1):
        if raw[i].role == "user":
            return raw[i:]
    return list(raw)


def _unanswered_turn(raw: list) -> list:
    """The in-flight turn (TASK-650): the trailing run from the newest user
    row — user message plus any interleaved tool-evidence rows — provided NO
    assistant reply follows it. Empty when the newest turn is already answered
    (that's prior history, not the current turn)."""
    turn = _newest_turn(raw)
    if not turn or turn[0].role != "user" or any(m.role == "assistant" for m in turn):
        return []
    return turn


def select_context(
    messages: list,
    *,
    limits: ContextLimits,
    default_system: Callable[[], str],
    max_tokens: int = 0,
    inline: bool = True,
    include_history: bool = True,
    include_summaries: bool = True,
    session_id: str | None = None,
    compaction: "CompactionWindow | None" = None,
    seed: SeedWindow | None = None,
    read_source: Callable[[str], list] | None = None,
    dreams: "list[Dream] | None" = None,
    bot_id: str = "",
) -> ContextPayload:
    """Pick the rows to carry under the strict allocation ladder (TASK-612).

    Fill order, highest priority first:
      1. **Plain system** prompt (persona) — always kept. If it alone exceeds
         the physical budget this raises ``ContextBudgetError`` (the ONLY
         hard-fail).
      2. **Raw** unsummarized history — newest-first, bounded by
         ``history_tokens`` *and* by physical headroom. The newest complete
         turn is floored in even when ``history_tokens`` is absurdly small.
      3. **Summaries** — fill the *remaining physical budget*, newest-first,
         capped by ``summary_count`` (0 carries none).

    The raw vs summary partition is the DB ``summarized`` flag, so the two
    buckets are disjoint by construction. Each keeps chronological order.

    Args:
        messages: the loaded pool, oldest first. On inline delivery its last
            row is the message being answered.
        default_system: the persona text to use when the pool has none.
        max_tokens: physical prompt budget; 0 = no budget, carry everything.
        inline: a live chat turn. False builds an agent seed between turns:
            nothing is in flight, and system rows are dropped by the caller,
            so they neither cost budget nor can overflow it (TASK-613).
        include_history: carry PRIOR raw rows. When False they are never
            allocated, so they can't starve summaries, but an inline turn still
            carries the message being answered (TASK-650).
        include_summaries: carry summaries.
        session_id: the current session, when known.
        compaction: the turn-end compaction window of a chat bot (TASK-3189).
        seed: a ``/new`` size replacing the raw limits for prior rows.
        read_source: a summary's source rows by id, oldest first; empty when
            they can't be read. None keeps every summary as it is.
        dreams: the bot's dreams, oldest first (TASK-4061). One whose stretch
            isn't summarized yet rides the raw history; otherwise it goes
            before the summary that covers it (``_fit_summaries``).
    """
    dreams_by_summary: "dict[str | None, list[Dream]]" = {}
    for dream in dreams or ():
        dreams_by_summary.setdefault(dream.summary_id, []).append(dream)
    system, summaries, raw = _sort_rows(messages, inline=inline, compact=limits.compact_summaries,
                                        dreams=dreams_by_summary)
    if not system:
        system.append(Message(role="system", content=default_system()))
    in_flight = messages[-1] if messages and inline else None

    since = seed.since if seed is not None else None
    if since is not None:
        # A live turn's own message and session are exempt from the window. A
        # seed is all prior history, so its window is exact.
        raw = [
            m for m in raw
            if m is in_flight or not m.timestamp or m.timestamp >= since
            or (inline and session_id and getattr(m, "session_id", None) == session_id)
        ]
    elif seed is None:
        raw = _within_age(raw, limits.max_age_hours)

    if max_tokens <= 0:
        if not include_history:
            raw = _unanswered_turn(raw) if inline else []
        carried = _fit_summaries(summaries, dreams_by_summary, None)[0] if include_summaries else []
        return ContextPayload(system, carried, raw)

    # (1) System is non-negotiable when delivered. System-alone-over-budget is
    #     the one unrecoverable state — fail loudly instead of truncating it.
    system_cost = estimate_messages_tokens(system) if inline else 0
    if system_cost > max_tokens:
        raise ContextBudgetError(
            f"System prompt ({system_cost} tokens) exceeds the prompt budget "
            f"({max_tokens} tokens) for bot {bot_id!r}. Raise the model "
            f"context window or shrink the system prompt."
        )
    headroom = max_tokens - system_cost

    # (2) Raw history.
    seed_cap = None
    if seed is not None:
        ceiling = headroom if seed.ceiling is None else max(0, min(seed.ceiling, headroom))
        seed_cap = min(seed.size.tokens or ceiling, ceiling)
    raw_cap, expand_cap = _raw_caps(
        raw, history_tokens=limits.history_tokens if seed_cap is None else seed_cap,
        headroom=headroom, compaction=compaction, in_flight=in_flight, session_id=session_id,
    )
    expanded, expand_stop = 0, None
    if include_history and summaries and read_source is not None and (
            seed is not None or (limits.history_tokens > 0 and limits.max_age_hours <= 0)):
        def source_with_dreams(summary_id: str) -> list:
            rows = [view for m in read_source(summary_id) if (view := _conversation_view(m)) is not None]
            return _with_dreams(rows, dreams_by_summary.get(summary_id, [])) if rows else rows

        raw, summaries, expanded, expand_stop = _expand_summaries(
            raw, summaries, expand_cap, source_with_dreams, since=since,
        )
    picked, raw_used = _newest_fitting(raw, raw_cap) if include_history else ([], 0)

    # Newest-turn floor: the raw cap must never chop the most recent turn in
    # half (TASK-612). A /new size caps prior history exactly, and a scope
    # without history carries none, so there only a live turn's in-flight
    # message is guaranteed (TASK-650, TASK-3395). It is reserved here, before
    # summaries fill, so allocation stays within the physical budget.
    if include_history and seed is None:
        turn = _newest_turn(raw)
    else:
        turn = _unanswered_turn(raw) if inline else []
    if len(turn) > len(picked):
        turn_cost = estimate_messages_tokens(turn)
        picked, raw_used = _newest_fitting(turn, headroom)
        if len(picked) < len(turn):
            logger.warning(
                "Newest turn (%s tokens) exceeds physical headroom (%s); kept %s of %s msgs (degrade).",
                turn_cost, headroom, len(picked), len(turn),
            )
        elif include_history:
            logger.warning(
                "Raw cap %s too small for the newest turn (%s msgs); forcing it in "
                "under the physical budget (%s).", raw_cap, len(turn), max_tokens,
            )

    # (3) Summaries fill what remains.
    candidates: list = []
    if include_summaries and limits.summary_count > 0:
        counted = {id(s) for s in summaries[-limits.summary_count:]}
        # With compaction, the current session's own summaries are its
        # compacted start: only the budget drops them, never the count
        # (TASK-3189). Earlier sessions keep the count (TASK-3394).
        candidates = [
            s for s in summaries
            if id(s) in counted or (
                compaction is not None and session_id
                and getattr(s, "session_id", None) == session_id
            )
        ]
    carried, carried_count, summary_used = _fit_summaries(candidates, dreams_by_summary, headroom - raw_used)

    dropped = len(raw) - len(picked)
    logger.debug(
        "Context ladder: budget=%s system=%s raw=%s (%s msgs, %s dropped, cap=%s) summaries=%s (%s/%s)",
        max_tokens, system_cost, raw_used, len(picked), dropped, raw_cap,
        summary_used, carried_count, len(summaries),
    )
    return ContextPayload(system, carried, picked, {
        "raw_tokens": raw_used,
        "raw_cap": raw_cap,
        "raw_dropped": dropped,
        "expanded_summaries": expanded,
        "expand_stop": expand_stop,
        "summaries_included": carried_count,
        "summaries_available": len(summaries),
        "summary_count": limits.summary_count,
        "summary_tokens": summary_used,
        "compact_threshold": compaction.threshold if compaction is not None else None,
        "compact_target": compaction.target if compaction is not None else None,
        # TASK-3395: the /new size this assembly used, and whether the
        # context limits cut it short of what was asked.
        "seed_size": None if seed is None else {
            "label": seed.size.label,
            "cap_tokens": seed_cap,
            "clamped": bool(
                (dropped or expand_stop == "cap")
                and (seed.size.tokens is None or seed.size.tokens > (seed_cap or 0))
            ),
        },
    })
