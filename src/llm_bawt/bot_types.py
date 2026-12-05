"""Helpers for normalizing bot kind metadata."""

from __future__ import annotations

from typing import Any

# Harnesses with a durable bridge session: they support queued/steered
# delivery, so ordinary starts must go through the shared delivery outbox.
DURABLE_AGENT_HARNESSES = frozenset({"claude-code", "codex"})


def durable_agent_backend(bot: Any) -> str | None:
    """The bot's durable harness slug, or None when it cannot queue/steer."""
    for value in (getattr(bot, "agent_backend", None), getattr(bot, "harness", None)):
        slug = str(value or "").strip().lower()
        if slug in DURABLE_AGENT_HARNESSES:
            return slug
    return None


def is_chat_bot(bot: Any) -> bool:
    """True for an ordinary chat bot: no agent backend and the plain chat harness."""
    if bot is None or str(getattr(bot, "agent_backend", None) or "").strip():
        return False
    return str(getattr(bot, "harness", None) or "chat").strip().lower() == "chat"


def accepts_delivery(bot: Any) -> bool:
    """Whether a bot can receive inter-bot deliveries and scheduled prompts.

    Agent bots run them in their durable bridge session; chat bots run them as
    an ordinary chat turn in the owner's active conversation (TASK-2817).
    """
    return bool(durable_agent_backend(bot)) or is_chat_bot(bot)


# Delivery metadata marking a turn the app runs in-process (a chat bot). Such a
# run has no bridge request-id dedupe to reattach to, so once it may have
# started it is never replayed (TASK-2817).
NATIVE_TURN = "native_turn"


def is_native_turn(metadata: Any) -> bool:
    if isinstance(metadata, str):
        import json
        try:
            metadata = json.loads(metadata)
        except ValueError:
            return False
    return isinstance(metadata, dict) and metadata.get(NATIVE_TURN) is True


def agent_backend_for_model_def(model_def: dict[str, Any] | None) -> str | None:
    """Map a model-catalog definition to the agent backend it belongs to.

    Single source of truth for "does catalog entry X belong to agent
    backend Y" — used by model resolution (instance_manager), bridge
    config injection (service/core), profile validation (routes/settings)
    and the CLI direct path.

    Catalog shapes (historical accretion):
      * ``type='claude-code'``                          → ``"claude-code"``
      * ``type='codex'`` (pre-normalization)            → ``"codex"``
      * ``type='agent_backend'`` + ``backend=X``        → ``X``
        (``backend`` may live top-level in the merged config dict or
        inside ``extra`` when read straight from a DB row)

    Returns the backend slug or ``None`` for ordinary chat models.
    """
    if not model_def:
        return None
    harness = str(model_def.get("harness") or "").strip().lower()
    if harness == "claude-proxy":
        return "claude-code"
    if harness in DURABLE_AGENT_HARNESSES:
        return harness
    model_type = str(model_def.get("type") or "").strip().lower()
    if model_type == "claude-code":
        return "claude-code"
    if model_type == "codex":
        return "codex"
    if model_type == "agent_backend":
        backend = model_def.get("backend")
        if not backend:
            extra = model_def.get("extra")
            if isinstance(extra, dict):
                backend = extra.get("backend")
        backend = str(backend or "").strip().lower()
        return backend or None
    return None


def normalize_bot_type(bot_type: str | None = None, agent_backend: str | None = None) -> str:
    """Resolve the effective bot type from explicit type + backend fields."""
    normalized_backend = (agent_backend or "").strip().lower()
    normalized_type = (bot_type or "").strip().lower()
    if normalized_type == "agent" or normalized_backend:
        return "agent"
    return "chat"


def format_bot_type(bot_type: str | None = None, agent_backend: str | None = None) -> str:
    """Render a short display label for a bot type."""
    resolved = normalize_bot_type(bot_type, agent_backend)
    normalized_backend = (agent_backend or "").strip().lower()
    if resolved == "agent" and normalized_backend:
        return f"agent/{normalized_backend}"
    return resolved
