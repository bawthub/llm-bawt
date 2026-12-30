"""Shared continuity-seed mechanics for every agent bridge; never contains policy.

The app is the sole seed authority: it selects the messages, resolves the
framing text from its prompt registry and records the payload digest. Bridges
only render that payload into their provider's fresh session and report back.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo

from .maintenance import RESET_CONFIRMATION

# Redis command field carrying the app-resolved ``{briefing, ack}`` framing.
SEED_FRAMING_FIELD = "inject_seed_framing"
# TASK-1750: Redis command field carrying a reset's ``{refs, tokens}`` skill facts.
RESET_SKILLS_FIELD = "reset_injected_skills"


def continuity_digest(messages: list[dict]) -> str:
    """Bind a bridge receipt to exactly the app-selected IDs and rendered text."""
    payload = [(m.get("source_id"), m.get("role"), m.get("content"), m.get("timestamp"))
               for m in messages]
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


class SeedFramingMissing(ValueError):
    """A non-empty seed arrived without the app's registry-resolved framing."""


@dataclass(frozen=True)
class SeedFraming:
    """Registry-owned text around a seed: the briefing header and the reply."""

    briefing: str
    ack: str

    def to_field(self) -> str:
        return json.dumps({"briefing": self.briefing, "ack": self.ack}, ensure_ascii=False)

    @classmethod
    def from_field(cls, raw) -> SeedFraming | None:
        """Decode the command field; anything malformed is absent, never a default."""
        if raw is None or raw == "":
            return None
        try:
            value = json.loads(raw) if isinstance(raw, str) else raw
        except (TypeError, ValueError):
            return None
        if not isinstance(value, dict):
            return None
        briefing, ack = value.get("briefing"), value.get("ack")
        if not (isinstance(briefing, str) and briefing.strip() and isinstance(ack, str) and ack.strip()):
            return None
        return cls(briefing, ack)

    @staticmethod
    def require(framing: SeedFraming | None, messages: list | None) -> SeedFraming | None:
        """Refuse a non-empty seed without framing; bridges hold no fallback text."""
        if messages and framing is None:
            raise SeedFramingMissing("continuity seed arrived without its registry framing")
        return framing


def seed_receipt(messages: list | None) -> dict:
    """The ``new_session_ack`` fields binding a reset to the seed actually applied."""
    applied = list(messages or [])
    return {"seed_digest": continuity_digest(applied), "seeded_count": len(applied)}


def render_seed_briefing(messages: list[dict], briefing: str) -> str:
    """Flatten the seed into one labeled, text-only briefing block.

    Summaries keep their ``[Previous conversation X ago]`` headers; recent
    turns render as a transcript. No tool blocks, so a resumed session never
    wedges on an unmatched call.
    """
    lines = [briefing, ""]
    for m in messages:
        role = m.get("role")
        content = (m.get("content") or "").strip()
        if not content:
            continue
        if role == "summary":
            lines.append(content)
        elif m.get("speaker"):  # neither the user talking to the bot nor the bot itself (TASK-4670)
            lines.append(f"{m['speaker']}: {content}")
        elif role == "user":
            lines.append(f"User: {content}")
        elif role == "assistant":
            lines.append(f"Assistant (you): {content}")
        else:
            lines.append(content)
        lines.append("")
    return "\n".join(lines).strip()


def stats_from_messages(messages: list[dict]) -> dict:
    """Derive /new-ack stats from app-injected seed messages (TASK-501).

    approx_tokens is a cheap char/4 estimate; bridges have no tokenizer.
    """
    summary_count = sum(1 for m in messages if m.get("role") == "summary")
    convo_count = sum(1 for m in messages if m.get("role") in ("user", "assistant"))
    approx_tokens = sum(len(m.get("content") or "") for m in messages) // 4
    ts = [float(m.get("timestamp") or 0.0) for m in messages if m.get("timestamp")]
    return {
        "summary_count": summary_count,
        "message_count": convo_count,
        "total_count": len(messages),
        "approx_tokens": approx_tokens,
        "oldest_timestamp": min(ts) if ts else None,
        "newest_timestamp": max(ts) if ts else None,
    }


def fmt_tokens(n: int | None) -> str:
    """Human-format a token count: 67288 -> '67.3k', 1486 -> '1.5k'."""
    if n is None:
        return "?"
    n = int(n)
    if n < 1000:
        return str(n)
    return f"{n / 1000:.1f}k"


def _count(value) -> int:
    """A positive int count, else 0 (bools, strings and negatives are not counts)."""
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0


def _plural(count: int, noun: str) -> str:
    return f"{count} {noun}{'' if count == 1 else 's'}"


def _seed_span(seed: dict) -> str:
    """`` from Dec 29`` in the user's own days; "" without a recorded zone, never a guess at UTC.

    A year shows only when it isn't the year the seed was captured in. That
    is read from the record, so the same record always gives the same text.
    """
    try:
        zone = ZoneInfo(seed["time_zone"])
        oldest, newest, captured = (
            datetime.fromtimestamp(float(ts), zone)
            for ts in (seed.get("oldest_timestamp"), seed.get("newest_timestamp"),
                       seed.get("captured_at") or seed.get("newest_timestamp")))
    except (KeyError, TypeError, ValueError, OverflowError, OSError):
        return ""
    first, last = (f"{day:%b} {day.day}" + (f", {day.year}" if day.year != captured.year else "")
                   for day in (oldest, newest))
    return f" from {first}" if first == last else f" from {first} to {last}"


def _seed_size_clause(seed: dict) -> str:
    """`` You asked for 1h of history.`` (TASK-3395), noting a cap; "" without a size."""
    settings = seed.get("settings")
    size = settings.get("seed_size") if isinstance(settings, dict) else None
    label = size.get("label") if isinstance(size, dict) else None
    if not isinstance(label, str) or not label:
        return ""
    cap = _count(size.get("cap_tokens"))
    capped = (f"; this bot's context limit allows about {fmt_tokens(cap)} tokens"
              if size.get("clamped") is True and cap else "")
    return f" You asked for {label} of history{capped}."


def _skills_clause(skills) -> str:
    """`` Loaded skills: a, b (about Nk tokens).`` or "" when none/unknown."""
    if not isinstance(skills, dict):
        return ""
    refs = skills.get("refs")
    refs = [r for r in refs if isinstance(r, str) and r] if isinstance(refs, list) else []
    if not refs:
        return ""
    tokens = _count(skills.get("tokens"))
    size = f" (about {fmt_tokens(tokens)} tokens)" if tokens else ""
    return f" Loaded skills: {', '.join(refs)}{size}."


def _working_memory_value(facts) -> dict | None:
    """The validated ``working_memory`` facts (TASK-2892), or None."""
    value = facts.get("working_memory") if isinstance(facts, dict) else None
    if not isinstance(value, dict) or not isinstance(value.get("state"), str):
        return None
    return {"state": value["state"], "items": _count(value.get("items")),
            "tokens": _count(value.get("tokens"))}


def _working_memory_clause(facts) -> str:
    """`` Working memory: N items (about Nk tokens).`` from the section the reset render carried."""
    value = _working_memory_value(facts)
    if value is None:
        return ""
    if value["state"] == "unavailable":
        return " Working memory: couldn't be loaded."
    if not value["items"]:
        return " Working memory: empty."
    size = f" (about {fmt_tokens(value['tokens'])} tokens)" if value["tokens"] else ""
    return f" Working memory: {_plural(value['items'], 'item')}{size}."


def _prompt_clause(facts) -> str:
    """Skills then working memory, each omitted when unknown."""
    return _skills_clause(facts) + _working_memory_clause(facts)


def format_reset_receipt(seed: dict | None, skills: dict | None = None) -> str:
    """The one /new receipt text, shared by the app receipt and bridge acks.

    ``seed`` holds counts of what was actually restored (``summary_count``,
    ``message_count``, ``approx_tokens``, ``oldest_timestamp``,
    ``newest_timestamp``) and the user's ``time_zone``, which the dates need;
    None or no countable bucket is the plain confirmation. Zero buckets are omitted. ``skills`` (TASK-1750) is
    ``{"refs": [...], "tokens": N}`` for the skill bodies the session's
    prompt render carried, plus TASK-2892's optional ``working_memory``
    (``{"state", "items", "tokens"}``) from the same render; None, malformed
    or empty adds nothing. A string ``empty_reason`` (TASK-851) means continuity was on but the seed
    held no prior context (at most a /new exchange); the receipt says so
    instead of claiming a restore.
    """
    seed = seed if isinstance(seed, dict) else {}
    clause = _prompt_clause(skills)
    empty_reason = seed.get("empty_reason")
    if isinstance(empty_reason, str) and empty_reason.strip():
        return f"{RESET_CONFIRMATION} Nothing was carried over: {empty_reason.strip()}.{clause}"
    summaries = _count(seed.get("summary_count"))
    messages = _count(seed.get("message_count"))
    buckets = [*([_plural(messages, "recent message")] if messages else []),
               *([f"{summaries} {'summary' if summaries == 1 else 'summaries'}"] if summaries else [])]
    if not buckets:
        return f"{RESET_CONFIRMATION}{clause}"
    size = fmt_tokens(_count(seed.get("approx_tokens")))
    span = _seed_span(seed)
    return (f"{RESET_CONFIRMATION} Carried over {' and '.join(buckets)}{span} (about {size} tokens)."
            f"{_seed_size_clause(seed)}{clause}")


def reset_skills_field(skills) -> str | None:
    """The :data:`RESET_SKILLS_FIELD` value, or None when there is nothing to claim."""
    if not _prompt_clause(skills):
        return None
    value: dict = {}
    if _skills_clause(skills):
        value = {"refs": [r for r in skills["refs"] if isinstance(r, str) and r],
                 "tokens": _count(skills.get("tokens"))}
    memory = _working_memory_value(skills)
    if memory is not None:
        value["working_memory"] = memory
    return json.dumps(value, ensure_ascii=False)


def reset_skills_from_field(raw) -> dict | None:
    """Decode the command field; anything malformed is absent, never a guess."""
    if not raw:
        return None
    try:
        value = json.loads(raw) if isinstance(raw, str) else raw
    except (TypeError, ValueError):
        return None
    return value if _prompt_clause(value) else None


def reset_skill_tokens(skills: dict | None) -> int:
    """Known injected skill tokens from the validated reset receipt; no refs means unknown."""
    value = reset_skills_from_field(skills)
    return _count(value.get("tokens")) if value and _skills_clause(value) else 0


def format_seed_ack(stats: dict | None, skills: dict | None = None) -> str:
    """Bridge /new acknowledgement; the clean and seeded cases are :func:`format_reset_receipt`.

    ``skills`` is the app's :data:`RESET_SKILLS_FIELD` facts, so the bridge
    ack names the same skills as the app receipt; absent adds nothing.
    """
    if stats is None or stats.get("clean_start"):
        return format_reset_receipt(None, skills)
    if not stats.get("seeded"):
        reason = stats.get("reason", "nothing to seed")
        return f"{RESET_CONFIRMATION} Nothing was carried over: {reason}.{_prompt_clause(skills)}"
    return format_reset_receipt(stats, skills)


async def post_continuity_receipt(app_api_url: str | None, thread_id: str | None,
                                  bot_id: str, messages: list[dict], *, restored: bool,
                                  logger) -> None:
    """Confirm (or fail) the app's continuity manifest for this exact payload."""
    if not thread_id or not app_api_url:
        return
    import httpx
    from agent_bridge.shared_tls import shared_tls

    try:
        async with httpx.AsyncClient(verify=shared_tls(), timeout=5) as client:
            response = await client.post(
                f"{app_api_url}/v1/sessions/{thread_id}/continuity-receipt",
                params={"bot_id": bot_id},
                json={"payload_digest": continuity_digest(messages), "restored": restored},
            )
            response.raise_for_status()
    except Exception:
        logger.warning("Continuity receipt unavailable for %s/%s", bot_id, thread_id, exc_info=True)
