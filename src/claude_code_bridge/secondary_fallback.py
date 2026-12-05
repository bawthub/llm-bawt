"""TASK-2836 path B: the one bridge rung for Claude -> Claude quota fallback.

When a turn's primary route reports quota/usage exhaustion, the bridge flips
once to the bot's secondary Claude route and resumes the same SDK session.
Everything here fails closed: any doubt re-raises the original error and the
ordinary failure path runs.

The pre-input checkpoint is the SDK's own transcript file (resume is
file-addressed), never the init message, which arrives only after input.
Before each connect the bridge marks the transcript's byte length. After the
failed attempt's CLI has exited, the current main-thread prompt appended past
that mark means the session already has it, so the retry sends a short
continue nudge; no appended user row means it resends the original prompt.
Anything else is ambiguous and does not flip. After the flip no other retry
rung runs: a further failure is the turn's error.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

from agent_bridge.usage_exhaustion import PROXY_MARKER, classify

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


def egress_domain(proxy_provider: str | None) -> str:
    """Where a route's requests (and its resumed transcript) are sent.

    Native routes (OAuth or API key) all go to Anthropic; proxied routes go
    to their provider. A resumed transcript may only cross a flip inside one
    domain; a cross-domain pair fails closed to the ordinary error.
    """
    return proxy_provider or "anthropic"


@dataclass(frozen=True)
class TranscriptMark:
    session_id: str | None  # None: the attempt starts a new session
    size: int  # bytes present before this attempt's input


def mark_transcript(session_id: str | None) -> TranscriptMark | None:
    """Byte length of the session transcript before connect.

    A fresh session (no resume id) marks offset 0 of whatever session the
    attempt creates. None means the mark could not be taken: no flip.
    """
    if not session_id:
        return TranscriptMark(None, 0)
    path = _session_transcript_path(session_id)
    try:
        size = path.stat().st_size if path is not None else 0
    except OSError:
        return None
    return TranscriptMark(session_id, size)


def prompt_text(content: object) -> str:
    """The text of a user message (a string or a list of content blocks)."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        return "\n".join(
            str(b.get("text", "")) for b in content
            if isinstance(b, dict) and b.get("type") == "text"
        ).strip()
    return ""


def _is_tool_result(content: object) -> bool:
    return isinstance(content, list) and bool(content) and all(
        isinstance(b, dict) and b.get("type") == "tool_result" for b in content
    )


def prompt_persisted_after(path: Path, offset: int, prompt: str) -> bool | None:
    """Whether the current main-thread prompt was appended after ``offset``.

    True: the prompt is there (later tool results are fine). False: no user
    row at all was appended. None (ambiguous, so no flip): unreadable file,
    an unparseable line, or user rows that are not provably this prompt
    (sidechain rows, tool results without the prompt, other text).
    """
    try:
        with path.open("rb") as fh:
            fh.seek(offset)
            tail = fh.read()
    except OSError:
        return None
    other_user_rows = False
    for line in tail.splitlines():
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except ValueError:
            return None
        if not isinstance(entry, dict) or entry.get("type") != "user":
            continue
        message = entry.get("message")
        content = message.get("content") if isinstance(message, dict) else message
        if (
            not entry.get("isSidechain")
            and not _is_tool_result(content)
            and prompt_text(content) == prompt
        ):
            return True
        other_user_rows = True
    return None if other_user_rows else False


@dataclass(frozen=True)
class FlipPlan:
    resume_id: str
    nudge: bool


def plan_flip(
    *, mark: TranscriptMark | None, turn_session_id: str | None,
    cli_exited: bool | None, prompt: str = "",
) -> FlipPlan | None:
    """Decide the secondary attempt's resume target and input, or None."""
    if cli_exited is not True:
        logger.warning("Quota fallback skipped: primary CLI exit not confirmed")
        return None
    if mark is None:
        logger.warning("Quota fallback skipped: no pre-input transcript mark")
        return None
    sid = turn_session_id or mark.session_id
    if not sid:
        return None
    if mark.session_id is not None and mark.session_id != sid:
        logger.warning("Quota fallback skipped: transcript mark is for another session")
        return None
    path = _session_transcript_path(sid)
    if path is None:
        logger.warning("Quota fallback skipped: no transcript for session %s", sid)
        return None
    persisted = prompt_persisted_after(path, mark.size, prompt)
    if persisted is None:
        logger.warning("Quota fallback skipped: transcript evidence is ambiguous")
        return None
    return FlipPlan(resume_id=sid, nudge=persisted)
