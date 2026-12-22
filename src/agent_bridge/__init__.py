"""Agent bridge — generic transport shared by all bridge backends.

This package holds the wire-format envelope, event store, Redis
publisher/subscriber, and per-session queue that the Codex, Claude Code
and local-model bridges all use. Backend-specific code (SDK adapters,
process management) lives in its own package (``codex_bridge``,
``claude_code_bridge``, ``local_model_bridge``).
"""

from typing import TYPE_CHECKING, Any

from .approval import (
    ApprovalDecision,
    ApprovalPolicy,
    MatcherType,
    PolicyAction,
    PolicyBundle,
    Severity,
    compute_etag,
    evaluate,
    grant_key,
)
from .events import AgentEvent, AgentEventKind, synthesize_event_id

if TYPE_CHECKING:
    from .session_queue import SessionQueue

__all__ = [
    "AgentEvent",
    "AgentEventKind",
    "ApprovalDecision",
    "ApprovalPolicy",
    "MatcherType",
    "PolicyAction",
    "PolicyBundle",
    "SessionQueue",
    "Severity",
    "compute_etag",
    "evaluate",
    "grant_key",
    "synthesize_event_id",
]


def __getattr__(name: str) -> Any:
    """SessionQueue loads the Redis client, so only on first use: the app's
    config imports this package for one constant (TASK-3831)."""
    if name == "SessionQueue":
        from .session_queue import SessionQueue

        return SessionQueue
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
