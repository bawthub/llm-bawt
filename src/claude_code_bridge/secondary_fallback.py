"""TASK-2836 path B: the one bridge rung for Claude -> Claude quota fallback.

When a turn's primary route reports quota/usage exhaustion, the bridge flips
once to the bot's secondary Claude route and resumes the same SDK session.
Everything here fails closed: any doubt re-raises the original error and the
ordinary failure path runs.

The pre-input checkpoint is the SDK's own transcript file (resume is
file-addressed), never the init message, which arrives only after input.
Before each connect the bridge marks the transcript's byte length. After the
failed attempt's CLI has exited, a user entry appended past that mark means
the prompt (or a tool result) already reached the session, so the retry sends
a short continue nudge; otherwise it resends the original prompt.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

from llm_bawt.usage_exhaustion import PROXY_MARKER, classify

from ._bridge_helpers import _session_transcript_path

logger = logging.getLogger("claude_code_bridge.bridge")

CONTINUE_NUDGE = (
    "[system] The previous model hit its usage limit mid-turn and this turn "
    "now continues on a fallback model. Continue the task from where it "
    "stopped; do not repeat completed tool actions."
)


def is_usage_exhausted(exc: BaseException) -> bool:
    """Classify a terminal SDK error with the one shared classifier."""
    from .send_errors import TerminalSDKResultError

    if not isinstance(exc, TerminalSDKResultError):
        return False
    if exc.credential_error:
        return False
    detail = exc.detail or ""
    return bool(classify(
        status=exc.status,
        message=detail,
        native_claude_result=True,
        marker=PROXY_MARKER in detail,
    ))


@dataclass(frozen=True)
class TranscriptMark:
    session_id: str
    size: int  # bytes present before this attempt's input


def mark_transcript(session_id: str | None) -> TranscriptMark | None:
    """Byte length of the session transcript before connect (0 if absent)."""
    if not session_id:
        return None
    path = _session_transcript_path(session_id)
    try:
        size = path.stat().st_size if path is not None else 0
    except OSError:
        return None
    return TranscriptMark(session_id, size)


def user_entry_after(path: Path, offset: int) -> bool | None:
    """True if a ``type: user`` entry was appended after ``offset``.

    None when the file cannot be read (the caller must not flip).
    """
    try:
        with path.open("rb") as fh:
            fh.seek(offset)
            tail = fh.read()
    except OSError:
        return None
    for line in tail.splitlines():
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if isinstance(entry, dict) and entry.get("type") == "user":
            return True
    return False


@dataclass(frozen=True)
class FlipPlan:
    resume_id: str
    nudge: bool


def plan_flip(
    *, mark: TranscriptMark | None, turn_session_id: str | None, cli_exited: bool | None,
) -> FlipPlan | None:
    """Decide the secondary attempt's resume target and input, or None."""
    if cli_exited is not True:
        logger.warning("Quota fallback skipped: primary CLI exit not confirmed")
        return None
    sid = turn_session_id or (mark.session_id if mark else None)
    if not sid:
        return None
    path = _session_transcript_path(sid)
    if path is None:
        logger.warning("Quota fallback skipped: no transcript for session %s", sid)
        return None
    offset = mark.size if mark is not None and mark.session_id == sid else 0
    persisted = user_entry_after(path, offset)
    if persisted is None:
        return None
    return FlipPlan(resume_id=sid, nudge=persisted)
