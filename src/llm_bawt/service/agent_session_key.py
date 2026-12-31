"""The key an agent backend files a bot's sessions under."""

from __future__ import annotations


def agent_key_name(backend: str) -> str:
    """Canonical ``agent_session_keys`` key for a backend (TASK-252).

    Underscore style per the M1c spec shape: ``claude-code`` → ``claude_code``.
    """
    return (backend or "").strip().replace("-", "_")


def stored_place(meta: dict, backend: str) -> str | None:
    """Where the stored session runs: None for the bridge, as before there was a choice."""
    return (meta.get("agent_session_key_places") or {}).get(agent_key_name(backend)) or None


def resolve_agent_session_key(
    meta: dict, backend: str, current_model: str | None = None, *, place: str | None = None,
) -> str | None:
    """Resolve the SDK session id stored for a thread + backend.

    Reads from ``session_metadata.agent_session_keys[<backend>]``. Claude SDK
    transcripts are model-agnostic, so Claude model metadata is informational
    and never blocks resume. Other backends retain their existing model guard.

    ``place``: where the turn will run. A session's files stay where it began,
    so one stored for another place can't be resumed (TASK-4939).

    A value containing ``:`` is a routing key (legacy bug), never an
    SDK session id.
    """
    meta = meta or {}
    key_name = agent_key_name(backend)
    keys = meta.get("agent_session_keys") or {}
    val = str(keys.get(key_name) or "").strip()
    if not val or ":" in val:
        return None
    if stored_place(meta, backend) != place:
        return None
    if current_model and key_name != "claude_code":
        key_models = meta.get("agent_session_key_models") or {}
        stored_model = str(key_models.get(key_name) or "").strip()
        if not stored_model and str(meta.get("provider") or "").strip() == (
            backend or ""
        ).strip():
            stored_model = str(meta.get("provider_session_model") or "").strip()
        if stored_model and stored_model != current_model:
            return None
    return val
