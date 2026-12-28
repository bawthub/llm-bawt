"""Agent self tools: raw history, persona and model.

Imported by server.py to trigger tool registration on startup.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone

from llm_bawt.bot_access import BotAccessError
from mcp.types import ToolAnnotations

from .bot_access_identity import matching_caller
from .bot_profile_api import http_error, read_profile, write_profile
from .history_owner import history_caller_user
from .registry import mcp
from .tool_access import Access
from ..memory.speaker_attribution import live_voice_label, live_voice_speaker
from ..memory.storage import get_storage

logger = logging.getLogger(__name__)

# The raw tail includes only real conversation bubbles, not summaries.
_BUBBLE_ROLES = ("user", "assistant")
# Preserve the bounded transcript used by self_tail, without a model dependency.
_MAX_TAIL_CHARS = 600_000


def _format_bubbles(messages: list[dict]) -> tuple[str, int, bool]:
    """Render raw tail messages into a bounded transcript.

    Returns (transcript_text, used_count, truncated). Drops oldest messages
    first if the char cap is exceeded.
    """
    lines: list[str] = []
    for msg in messages:
        role = live_voice_label(msg.get("id"), msg.get("role")) or (msg.get("role") or "?").upper()
        content = msg.get("content") or ""
        ts = msg.get("timestamp")
        when = ""
        if ts:
            try:
                when = datetime.fromtimestamp(float(ts), tz=timezone.utc).strftime(
                    "%Y-%m-%d %H:%M UTC"
                )
            except (ValueError, OSError, OverflowError):
                when = ""
        header = f"[{role}{(' @ ' + when) if when else ''}]"
        lines.append(f"{header}\n{content}")

    truncated = False
    # Trim from the oldest end until the joined transcript (separators
    # included) fits the cap. Callers keep the newest ``used_count`` messages.
    while lines and sum(len(x) for x in lines) + 2 * (len(lines) - 1) > _MAX_TAIL_CHARS:
        lines.pop(0)
        truncated = True

    return "\n\n".join(lines), len(lines), truncated


async def _tail_bubbles(bot_id: str, count: int) -> tuple[list[dict], int]:
    """Return ``(last `count` real bubbles, total_available)`` for ``bot_id``.

    Retrieval behind ``self_tail``. ``raw=True``
    reads the messages table directly so already-summarized bubbles are still
    visible (the summary-aware manager would hide them) and role='summary' husks
    are excluded. The role filter runs in the query, before its limit, so ``count`` always means N real bubbles.
    """
    count = max(1, int(count))
    # Bot visibility does not grant access to another user's conversation.
    user_id = history_caller_user(bot_id, None)
    storage = get_storage()
    bubbles, total = await asyncio.gather(
        storage.get_messages(bot_id=bot_id, raw=True, user_id=user_id, limit=count, roles=_BUBBLE_ROLES),
        storage.count_messages(bot_id, user_id=user_id, roles=_BUBBLE_ROLES),
    )
    return await storage.admin.with_dreams(bubbles, bot_id, user_id), total


@mcp.tool(
    name="self_tail",
    access=Access.BOT,
    description=(
        "Read your bot_id's last count raw conversation bubbles for context restoration. "
        "Absorb them; do not reprint the transcript unless asked."
    ),
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def self_tail(
    bot_id: str | None = None,
    count: int = 20,
) -> dict:
    """Reload the agent's last N raw conversation bubbles back INTO ITS CONTEXT.

    Returns the most recent raw messages (exactly the user/assistant bubbles
    seen in the app), without inference or summary generation.
    The PURPOSE is context restoration —
    the returned bubbles land in your SDK transcript (a tool result is replayed
    into context on your next turn), so calling this pulls recent conversation
    back into your working memory. Read-only; nothing is persisted.

    BEHAVIOR AFTER CALLING — DO NOT dump the returned messages/transcript back to
    the user. They asked you to *load* this context, not to have it printed at
    them; they can already scroll the same bubbles in the app. Silently absorb the
    content, then reply with a SHORT (1–3 sentence) summary of what you pulled in —
    e.g. how many bubbles, the span/topic, and any obvious open thread — plus a
    forward-moving offer if one is warranted. Only quote a specific bubble
    verbatim if the user explicitly asks to see the raw output.

    role='summary' rows are excluded, so ``count`` always means N real bubbles,
    not N rows that might be old summaries.

    Args:
        bot_id: Bot namespace whose history to tail (pass your own slug).
        count: Number of most-recent bubbles to return (default 20, min 1).

    Returns:
        Dict with: messages (list of {role, content, timestamp}), transcript
        (rendered text), count_returned, total_available, truncated. NOTE: this
        payload is for YOUR context, not for verbatim relay — summarize it back,
        don't reprint it (see BEHAVIOR AFTER CALLING above).
    """
    count = max(1, int(count))
    logger.debug("MCP tool invoked: self_tail bot_id=%s count=%s", bot_id, count)

    tail, total_available = await _tail_bubbles(bot_id, count)

    transcript, used_count, truncated = _format_bubbles(tail)
    # The formatter drops oldest first, so the retained set is the newest
    # ``used_count`` messages; keep both representations to that same set.
    kept = tail[len(tail) - used_count:]
    return {
        "messages": [
            {
                "role": m.get("role"),
                "content": m.get("content"),
                "timestamp": m.get("timestamp"),
                **({"speaker": voice} if (voice := live_voice_speaker(m.get("id"), m.get("role"))) else {}),
            }
            for m in kept
        ],
        "transcript": transcript,
        "count_returned": used_count,
        "total_available": total_available,
        "truncated": truncated,
    }


@mcp.tool(
    name="self_system_prompt",
    access=Access.BOT,
    description=(
        "Read your own durable persona (action=view) or fully replace it (edit, new_prompt). "
        "Use your bot_id; lands next turn, pinned sessions at next boundary; not harness "
        "wrapper."
    ),
)
async def self_system_prompt(
    bot_id: str | None = None,
    action: str = "view",
    new_prompt: str | None = None,
) -> dict:
    """View or edit YOUR OWN persisted system prompt (the bot persona in the DB).

    This is the ``system_prompt`` stored on your ``bot_profiles`` row — the
    personality/instructions the platform sends as your system message on every
    turn (for agent bots it's pushed to the agent as the persona; for chat bots
    it's the LLM system message). It is the SINGLE source of truth for who you
    are, and it is the cacheable prefix of your context, so keep it byte-stable
    between deliberate edits.

    IMPORTANT: this is NOT the ephemeral per-turn harness wrapper (temporal
    lines, tool lists, user-profile injection). It is the durable persona only.

    Editing writes straight through the same path as the admin UI
    (``PATCH /v1/bots/{slug}/profile``): the DB row is upserted, the in-memory
    bot registry is reloaded and per-bot instance caches are invalidated. It
    never rewrites the current in-flight context. Agent backends that pin the prompt per session
    (``pins_system_prompt``, TASK-1318) keep it until the next session
    boundary: /new, reset, model switch, or the first turn after a manual
    /compact. Unpinned bots pick the change up on the next turn. The result's
    ``note`` says which applies to this bot.

    Args:
        bot_id: The bot whose system prompt to act on. Pass YOUR OWN slug
            (e.g. "helper"). An edit of any other bot is refused; use
            bots_profile_patch for that.
        action: "view" (default) to read the current prompt, or "edit" to
            replace it wholesale with ``new_prompt``.
        new_prompt: The full replacement system prompt (required for
            action="edit"). This is a FULL replace, not an append — send the
            complete desired prompt. The prior prompt is not echoed back; read
            it first with action="view" if you want it in your transcript.

    Returns:
        view: {bot_id, action, system_prompt, length, name, bot_type, updated_at}
        edit: {bot_id, action, updated, old_length, new_length, changes,
               name, bot_type, updated_at, note}; ``changes`` counts added and
               removed lines with a few short samples. Neither prompt is
               echoed.
        On failure: {bot_id, action, error, ...}.
    """
    bot_id = (bot_id or "").strip().lower()
    action = (action or "view").strip().lower()
    logger.debug("MCP tool invoked: self_system_prompt bot_id=%s action=%s", bot_id, action)

    if not bot_id:
        return {"bot_id": bot_id, "action": action, "error": "bot_id is required (pass your own slug)."}

    if action not in {"view", "edit"}:
        return {
            "bot_id": bot_id,
            "action": action,
            "error": f"Unknown action '{action}'. Valid: view, edit.",
        }

    # ---- VIEW -------------------------------------------------------------
    if action == "view":
        try:
            profile = await read_profile(bot_id)
        except Exception as e:
            return {"bot_id": bot_id, "action": action, "error": http_error("Could not read profile", e)}

        prompt = profile.get("system_prompt") or ""
        return {
            "bot_id": bot_id,
            "action": action,
            "system_prompt": prompt,
            "length": len(prompt),
            "name": profile.get("name"),
            "bot_type": profile.get("bot_type"),
            "updated_at": profile.get("updated_at"),
        }

    # ---- EDIT -------------------------------------------------------------
    try:
        matching_caller(bot_id=bot_id)
    except BotAccessError:
        return {
            "bot_id": bot_id,
            "action": action,
            "error": "You can edit only your own prompt here. Nothing was changed. "
                     "For another bot use bots_profile_patch, which takes a reason.",
        }
    if new_prompt is None or not str(new_prompt).strip():
        return {
            "bot_id": bot_id,
            "action": action,
            "error": "action='edit' requires a non-empty 'new_prompt' (full replacement text).",
        }

    # Read the current prompt first to report a no-op and the change summary.
    try:
        before = await read_profile(bot_id)
    except Exception as e:
        return {"bot_id": bot_id, "action": action, "error": http_error("Could not read current profile", e)}

    old_prompt = before.get("system_prompt") or ""

    # The PATCH route owns the upsert, registry reload, cache invalidation and SOUL push.
    try:
        after = await write_profile(bot_id, {"system_prompt": new_prompt}, before)
    except Exception as e:
        return {"bot_id": bot_id, "action": action, "error": http_error("Update failed", e)}

    updated_prompt = after.get("system_prompt") or ""
    return {
        "bot_id": bot_id,
        "action": action,
        "updated": updated_prompt != old_prompt,
        "old_length": len(old_prompt),
        "new_length": len(updated_prompt),
        "changes": _prompt_change_summary(old_prompt, updated_prompt),
        "name": after.get("name"),
        "bot_type": after.get("bot_type"),
        "updated_at": after.get("updated_at"),
        "note": _prompt_edit_note({**before, **after}),
    }


_CHANGE_SAMPLES = 3
_SAMPLE_CHARS = 120


def _prompt_change_summary(old: str, new: str) -> dict:
    """Line-level added/removed counts plus a few truncated samples of each."""
    import difflib

    added: list[str] = []
    removed: list[str] = []
    diff = difflib.unified_diff(old.splitlines(), new.splitlines(), lineterm="", n=0)
    for index, line in enumerate(diff):
        # The first two lines are the ---/+++ file headers; content lines may
        # themselves begin with "++" or "--" (markdown rules), so skip by position.
        if index < 2 or line.startswith("@@"):
            continue
        if line.startswith("+"):
            added.append(line[1:])
        elif line.startswith("-"):
            removed.append(line[1:])

    def sample(lines: list[str]) -> list[str]:
        shown = [ln.strip() for ln in lines if ln.strip()][:_CHANGE_SAMPLES]
        return [ln if len(ln) <= _SAMPLE_CHARS else ln[:_SAMPLE_CHARS - 1] + "…" for ln in shown]

    return {"lines_added": len(added), "lines_removed": len(removed),
            "added_sample": sample(added), "removed_sample": sample(removed)}


def _backend_pins_prompt(profile: dict) -> bool:
    """True when the bot's agent backend pins the system prompt per session."""
    if profile.get("bot_type") != "agent":
        return False
    from llm_bawt.agent_backends import list_backends

    cls = list_backends().get(profile.get("agent_backend") or "")
    return bool(getattr(cls, "pins_system_prompt", False))


def _prompt_edit_note(profile: dict) -> str:
    # TASK-1318: pin-enabled backends keep the session's pinned prompt until
    # the next session boundary (service/system_prompt_pin.py).
    if _backend_pins_prompt(profile):
        return (
            "Not this turn. This bot's sessions pin their prompt, so the edit lands at the "
            "next session boundary: /new, reset, model switch, or the first turn after a "
            "manual /compact."
        )
    return "Takes effect on the next turn; the current in-flight context is unchanged."
