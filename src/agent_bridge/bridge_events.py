"""Publishing a bridge's events to the app, shared by every bridge."""
from __future__ import annotations

import logging
from datetime import datetime, timezone

from .changed_file_lifecycle import ChangedFileLifecycleMixin
from .events import AgentEvent, AgentEventKind, synthesize_event_id
from .maintenance import RESET_CONFIRMATION
from .user_scope import session_user

logger = logging.getLogger(__name__)


class BridgeEventMixin(ChangedFileLifecycleMixin):
    """Needs ``_publisher``, ``_backend_name`` and ``_trigger_message_ids``."""

    #: TASK-1689: only shell tool cards get ~ display shortening.
    SHELL_TOOL_NAMES: frozenset[str] = frozenset()

    def _publish_event(
        self,
        request_id: str,
        session_key: str,
        seq: int,
        *,
        kind: AgentEventKind,
        text: str | None = None,
        tool_name: str | None = None,
        tool_arguments: dict | None = None,
        tool_result: str | None = None,
        tool_result_payload: dict | None = None,
        tool_error: bool | None = None,
        model: str | None = None,
        token_usage: dict | None = None,
        tool_use_id: str | None = None,
        parent_tool_use_id: str | None = None,
        attachments: list[dict] | None = None,
        extra_raw: dict | None = None,
    ) -> None:
        # TASK-1689: prose and other tools' args/results round-trip
        # byte-identical. Approval arguments are executable replay payloads,
        # never shortened.
        if tool_name in self.SHELL_TOOL_NAMES:
            tool_result = self._shorten_paths(tool_result)
            if kind != AgentEventKind.APPROVAL_REQUIRED:
                tool_arguments = self._shorten_paths(tool_arguments)
        event = AgentEvent(
            event_id=synthesize_event_id(
                session_key, kind.value, {"text": text, "tool": tool_name, "seq": seq}, seq,
            ),
            session_key=session_key,
            run_id=request_id,
            kind=kind,
            origin="system",
            text=text,
            tool_name=tool_name,
            tool_arguments=tool_arguments,
            tool_result=tool_result,
            tool_result_payload=tool_result_payload,
            tool_error=tool_error,
            model=model,
            seq=seq,
            timestamp=datetime.now(timezone.utc),
            # APPROVAL_REQUIRED stashes policy metadata (policy_id, severity,
            # subject, prompt, grant_key) in raw so the app can persist the
            # request row and the UI can render the Approve/Deny card.
            raw=dict(extra_raw or {}),
            token_usage=token_usage,
            provider=self._backend_name,
            # Inherit from the active run so every event for this request
            # (TOOL_START, TOOL_END, ASSISTANT_*, RUN_*) carries the same
            # originating user-message UUID without each call site needing
            # to remember to thread it through.
            trigger_message_id=self._trigger_message_ids.get(request_id),
            tool_use_id=tool_use_id,
            parent_tool_use_id=parent_tool_use_id,
            attachments=attachments,
        )
        self._publish_run_event_with_changed_file(request_id, event)

    def _publish_session_reset_unified(
        self,
        bot_id: str,
        session_key: str,
        *,
        had_session: bool = False,
        user_id: str | None = None,
    ) -> None:
        """Publish a SESSION_RESET event on the unified SSE stream.

        Deterministic signal for the frontend to clear its visible message
        buffer for ``bot_id``.  Carries the confirmation text so the UI can
        render it as a synthetic assistant message in one place instead of
        racing the HTTP run stream's ASSISTANT_DONE.  See TASK-249.
        """
        if not bot_id:
            return
        user_id = session_user(session_key, user_id)
        if not user_id:
            logger.warning("session_reset for %s has no user; not published", bot_id)
            return
        try:
            self._publisher.publish_unified_event(bot_id, user_id, {
                "_type": "session_reset",
                "bot_id": bot_id,
                "user_id": user_id,
                "session_key": session_key,
                "had_session": bool(had_session),
                "text": RESET_CONFIRMATION,
                "provider": self._backend_name,
                "ts": datetime.now(timezone.utc).timestamp(),
            })
        except Exception:
            logger.exception(
                "Failed to publish unified session_reset for bot=%s session=%s",
                bot_id, session_key,
            )

    @classmethod
    def _shorten_paths(cls, value):
        """Replace the container home dir with ~ in every string of ``value``."""
        if isinstance(value, str):
            return value.replace("/home/bridge/", "~/").replace("/home/bridge", "~")
        if isinstance(value, dict):
            return {key: cls._shorten_paths(item) for key, item in value.items()}
        if isinstance(value, list):
            return [cls._shorten_paths(item) for item in value]
        return value


__all__ = ["BridgeEventMixin"]
