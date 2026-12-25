"""Registry framing for an agent continuity seed (TASK-1579).

A fresh agent session opens on a briefing turn built from app-selected history
and one synthetic assistant reply. Both texts are prompts, so they live in the
prompt registry and are resolved here at call time (bot override, then global,
then the registered default). Bridges receive them with the seed and hold no
fallback copy.
"""
from __future__ import annotations

from agent_bridge.continuity import SeedFraming

from .prompts.text import prompt_text

SEED_BRIEFING_KEY = "agents.session_seed_briefing"
SEED_ACK_KEY = "agents.session_seed_ack"


def resolve_seed_framing(messages: list | None, bot_id: str | None) -> SeedFraming | None:
    """Framing for a non-empty seed; ``None`` when there is nothing to frame."""
    if not messages:
        return None
    return SeedFraming(
        briefing=prompt_text(SEED_BRIEFING_KEY, bot_id), ack=prompt_text(SEED_ACK_KEY, bot_id))
