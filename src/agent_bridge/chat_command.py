"""The ``chat.send`` command: the one definition of what the app sends a bridge.

:meth:`ChatSendCommand.to_fields` writes the Redis fields and
:meth:`ChatSendCommand.from_fields` reads them back, for every bridge. A new
field is added here, in both, and nowhere else.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .bot_workspace.users import private_key, workspace_key
from .computer_lock import WORKSPACE, is_locked, state_fields, state_from_fields, turn_place
from .continuity import (
    RESET_SKILLS_FIELD,
    SEED_FRAMING_FIELD,
    SeedFraming,
    reset_skills_field,
    reset_skills_from_field,
)
from .openrouter_routing import parse_openrouter_provider
from .private_home import FIELD as PRIVATE_FIELD
from .private_home import session_digest
from .prompt_cache import normalize_prompt_cache_ttl
from .remote_mcp import FIELD as REMOTE_MCP_FIELD, parse_remote_mcp, remote_mcp_field
from .room_freeze import ROOM_FREEZE_FIELD, ROOM_FREEZE_STATES
from .skill_selection import INJECTED_FIELD, SELECTION_FIELD, ManagedSelection, injected_field
from .tool_policy import decode_disallowed_tools_field
from .transport_policy import normalize_responses_transport
from .user_scope import session_bot

logger = logging.getLogger(__name__)

# TASK-1318: ``system_prompt_delivery`` for a session-pinned prompt on a bridge
# that stores the prompt in thread history (codex). "now": the pin moved this
# turn, deliver it even on a resumed thread. "cold_start": deliver it only when
# the bridge opens a fresh thread. Absent: the historical every-turn delivery.
SYSTEM_PROMPT_DELIVERY_NOW = "now"
SYSTEM_PROMPT_DELIVERY_COLD_START = "cold_start"
SYSTEM_PROMPT_DELIVERY_MODES = frozenset({SYSTEM_PROMPT_DELIVERY_NOW, SYSTEM_PROMPT_DELIVERY_COLD_START})

_ALLOWED_EFFORT = frozenset({"low", "medium", "high", "xhigh", "max"})
_RESET_ACTIONS = frozenset({"reset_only", "reset_follow_up"})
_RESET_BACKENDS = frozenset({"claude-code", "codex"})
_APPLY_PATCH_MODES = frozenset({"freeform", "function"})


@dataclass
class ChatSendCommand:
    """One turn's instructions to a bridge. Attribute names are the wire names."""

    session_key: str
    message: str
    request_id: str
    attachments: list[dict] | None = None
    # Only for a backend that keeps no conversation of its own.
    history: list[dict] | None = None
    system_prompt: str | None = None
    system_prompt_delivery: str | None = None
    model: str | None = None
    backend: str | None = None
    bot_id: str | None = None
    user_id: str | None = None
    # The user message this turn answers; stamped on every emitted event so the
    # frontend files tool activity under it.
    trigger_message_id: str | None = None
    # Per-bot SDK tuning. None = the SDK's own default.
    effort: str | None = None
    max_turns: int | None = None
    # TASK-546: the model Claude Code's background and subagent calls use on
    # proxy-routed turns, where a bare Anthropic id would be refused.
    subagent_model: str | None = None
    # TASK-593: the app's base tool policy; the bridge adds proxy exclusions.
    disallowed_tools: list[str] | None = None
    # TASK-501/1579: the continuity seed for a fresh session. None = not sent,
    # [] = an explicitly empty seed. A non-empty one carries its framing.
    inject_messages: list[dict] | None = None
    inject_seed_framing: SeedFraming | None = None
    bridge_reset_action: str | None = None
    # TASK-1750: the skill facts the app's reset receipt names.
    reset_skills: Mapping | None = None
    # TASK-609: the model's real window, resolved by the app from the catalog.
    context_window: int | None = None
    compact_threshold: int | None = None
    # TASK-896/1915/3052/1966/1976: catalog settings for the proxy's upstream.
    responses_transport: str | None = None
    openrouter_provider: Mapping | None = None
    local_base_url: str | None = None
    responses_strict_tools: bool = False
    responses_apply_patch: str | None = None
    mcp_tool_timeout_ms: int | None = None
    # Absent or invalid reads as 0, which disables the wait: the setting's
    # default belongs to the app.
    question_answer_wait_seconds: int | None = None
    prompt_cache_ttl: str | None = None
    # The app resolves the durable thread and its stored provider session id;
    # the bridge resumes and saves the provider session per thread.
    thread_session_id: str | None = None
    thread_resume_id: str | None = None
    # The user picked this thread in the UI, so "/new" is never read from it.
    explicit_thread: bool = False
    # TASK-3887: thread_resume_id names another thread's session to copy from.
    fork_session: bool = False
    # TASK-701: opaque app-signed authority for this turn. Never opened or logged.
    task_turn_capability: str | None = None
    # TASK-2610: slugs of granted remote MCP servers, reached via the gateway.
    remote_mcp: Sequence[str] | None = None
    # TASK-1295: the catalog endpoint's access-path key. Published whenever it
    # is not None, so a blank or unknown value is refused by the bridge rather
    # than mistaken for a command that names none.
    access_path: str | None = None
    # The proxy provider the app derived from that path; a proxy turn's model
    # prefix must match it.
    access_path_provider: str | None = None
    # TASK-2836: the Claude route used once on quota exhaustion: {model,
    # access_path, access_path_provider, endpoint_id}.
    secondary_route: Mapping | None = None
    # TASK-3002: the private session id; the harness runs in a temporary home.
    private_session: str | None = None
    # TASK-1309/1691: a manifest and refs when sent, the raw field when read.
    # The bridge parses them where it applies them, so a malformed one fails
    # the turn visibly.
    skill_selection: Mapping | str | None = None
    injected_skills: Sequence[str] | str | None = None
    # TASK-1692: "locked"/"asked" while the user is in the room; the git hook reads it.
    room_freeze: str | None = None
    # TASK-4073: only computer_lock.OPEN lets this turn use the computer; unset
    # or any other value keeps it off. Read it through computer_locked.
    computer_access: str | None = None
    # The app recognized a self-service question before adding system notices.
    local_answer_only: bool = False
    # TASK-5002: the name of the bot's files in the workspace, where a locked turn runs.
    workspace_bot: str | None = None
    #: Names of fields that arrived with a value this reader had to drop.
    invalid: frozenset[str] = field(default=frozenset(), repr=False)

    @property
    def bot_slug(self) -> str:
        return self.bot_id or session_bot(self.session_key)

    @property
    def computer_locked(self) -> bool:
        return is_locked(self.computer_access)

    @property
    def place(self) -> str | None:
        """Where this turn runs; see :func:`turn_place`."""
        return turn_place(self.computer_locked)

    @property
    def workspace_key(self) -> str | None:
        """The key of the workspace user this turn runs as, or None in the bridge."""
        if self.place != WORKSPACE:
            return None
        if self.workspace_bot is None:
            raise ValueError("the app named no workspace for this turn; are it and the bridge the same version?")
        key = workspace_key(self.session_key, self.workspace_bot)
        if self.private_session:
            return private_key(key, session_digest(self.bot_slug, self.private_session))
        return key

    def to_fields(self) -> dict[str, str]:
        """The Redis fields for this command. Unset values are left out."""
        fields = {
            "action": "chat.send",
            "session_key": self.session_key,
            "message": self.message,
            "request_id": self.request_id,
        }
        for name in (
            "system_prompt", "model", "backend", "bot_id", "user_id", "trigger_message_id",
            "effort", "subagent_model", "responses_transport", "local_base_url",
            "responses_apply_patch", "prompt_cache_ttl", "thread_session_id",
            "task_turn_capability", "access_path_provider", "workspace_bot",
        ):
            value = getattr(self, name)
            if value:
                fields[name] = str(value)
        for name in ("context_window", "compact_threshold", "mcp_tool_timeout_ms"):
            value = getattr(self, name)
            if value is not None and value > 0:
                fields[name] = str(value)
        for name in ("max_turns", "question_answer_wait_seconds", "access_path"):
            value = getattr(self, name)
            if value is not None:
                fields[name] = str(value)
        for name in ("attachments", "history"):
            value = getattr(self, name)
            if value:
                fields[name] = json.dumps(value, ensure_ascii=False)

        if self.skill_selection is not None:  # validated before it is published
            fields[SELECTION_FIELD] = ManagedSelection.from_manifest(self.skill_selection).to_field()
        if self.injected_skills:
            fields[INJECTED_FIELD] = injected_field(self.injected_skills)
        if self.room_freeze is not None:
            if self.room_freeze not in ROOM_FREEZE_STATES:
                raise ValueError(f"unknown room_freeze state {self.room_freeze!r}")
            fields[ROOM_FREEZE_FIELD] = self.room_freeze
        fields.update(state_fields(self.computer_access))
        if self.local_answer_only:
            fields["local_answer_only"] = "1"
        if self.system_prompt_delivery is not None:
            if self.system_prompt_delivery not in SYSTEM_PROMPT_DELIVERY_MODES:
                raise ValueError("Unsupported system prompt delivery mode")
            fields["system_prompt_delivery"] = self.system_prompt_delivery
        if self.openrouter_provider:
            fields["openrouter_provider"] = json.dumps(
                dict(self.openrouter_provider), separators=(",", ":"), sort_keys=True
            )
        if self.responses_strict_tools:
            fields["responses_strict_tools"] = "1"
        if self.disallowed_tools is not None:
            fields["disallowed_tools"] = json.dumps(self.disallowed_tools, ensure_ascii=False)
        if self.inject_messages is not None:
            fields["inject_messages"] = json.dumps(self.inject_messages, ensure_ascii=False)
            if self.inject_messages and self.inject_seed_framing is not None:
                fields[SEED_FRAMING_FIELD] = self.inject_seed_framing.to_field()
        if self.bridge_reset_action:
            if self.backend not in _RESET_BACKENDS or self.bridge_reset_action not in _RESET_ACTIONS:
                raise ValueError("Unsupported agent bridge reset action")
            fields["bridge_reset_action"] = self.bridge_reset_action
            skills = reset_skills_field(self.reset_skills)
            if skills is not None:
                fields[RESET_SKILLS_FIELD] = skills
        if self.thread_session_id:
            if self.thread_resume_id:
                fields["thread_resume_id"] = self.thread_resume_id
                if self.fork_session:
                    fields["fork_session"] = "1"
            if self.explicit_thread:
                fields["explicit_thread"] = "1"
        if self.private_session:
            fields[PRIVATE_FIELD] = self.private_session
        if self.task_turn_capability and self.remote_mcp:
            slugs = remote_mcp_field(self.remote_mcp)
            if slugs:
                fields[REMOTE_MCP_FIELD] = slugs
        if self.secondary_route:
            fields["secondary_route"] = json.dumps(dict(self.secondary_route), sort_keys=True)
        return fields

    @classmethod
    def from_fields(cls, fields: Mapping[str, Any]) -> ChatSendCommand:
        """Read a command's Redis fields.

        An optional value that can't be used is dropped with a warning and
        named in :attr:`invalid`; it never fails the read, so a bridge for
        which it is fatal checks that itself.
        """
        session_key = fields.get("session_key") or ""
        bot = _text(fields, "bot_id") or session_bot(session_key)
        invalid: set[str] = set()

        def drop(name: str) -> None:
            invalid.add(name)
            # The value stays out of the log: it can hold conversation text.
            logger.warning("Ignoring invalid %s for %s", name, bot)

        def positive(name: str) -> int | None:
            raw = _text(fields, name)
            if raw is None:
                return None
            try:
                value = int(raw)
            except ValueError:
                drop(name)
                return None
            return value if value > 0 else None

        def messages(name: str) -> list[dict] | None:
            raw = fields.get(name)
            if raw is None or raw == "":
                return None
            try:
                value = json.loads(raw)
            except (TypeError, ValueError):
                value = None
            if isinstance(value, list) and all(isinstance(item, dict) for item in value):
                return value
            drop(name)
            return None

        def checked(name: str, value: Any) -> Any:
            if fields.get(name) and value is None:
                drop(name)
            return value

        effort = (_text(fields, "effort") or "").lower()
        patch_mode = _text(fields, "responses_apply_patch")
        resume_id = _text(fields, "thread_resume_id")
        if resume_id and ":" in resume_id:
            # A routing key, never a provider session id.
            drop("thread_resume_id")
            resume_id = None
        try:
            answer_wait = max(0, int(fields.get("question_answer_wait_seconds") or 0))
        except (TypeError, ValueError):
            drop("question_answer_wait_seconds")
            answer_wait = 0
        disallowed = fields.get("disallowed_tools")
        access_path = fields.get("access_path")

        return cls(
            session_key=session_key,
            message=fields.get("message") or "",
            request_id=fields.get("request_id") or "",
            attachments=messages("attachments") or [],
            history=messages("history"),
            system_prompt=fields.get("system_prompt") or None,
            system_prompt_delivery=_text(fields, "system_prompt_delivery"),
            model=_text(fields, "model"),
            backend=_text(fields, "backend"),
            bot_id=_text(fields, "bot_id"),
            user_id=_text(fields, "user_id"),
            trigger_message_id=_text(fields, "trigger_message_id"),
            effort=checked("effort", effort if effort in _ALLOWED_EFFORT else None),
            max_turns=positive("max_turns"),
            subagent_model=_text(fields, "subagent_model"),
            disallowed_tools=(
                decode_disallowed_tools_field(disallowed) if disallowed is not None else None
            ),
            inject_messages=messages("inject_messages"),
            inject_seed_framing=SeedFraming.from_field(fields.get(SEED_FRAMING_FIELD)),
            bridge_reset_action=fields.get("bridge_reset_action") or None,
            reset_skills=reset_skills_from_field(fields.get(RESET_SKILLS_FIELD)),
            context_window=positive("context_window"),
            compact_threshold=positive("compact_threshold"),
            responses_transport=checked(
                "responses_transport", normalize_responses_transport(fields.get("responses_transport"))),
            openrouter_provider=checked(
                "openrouter_provider", parse_openrouter_provider(fields.get("openrouter_provider"))),
            local_base_url=_text(fields, "local_base_url"),
            responses_strict_tools=fields.get("responses_strict_tools") == "1",
            responses_apply_patch=checked(
                "responses_apply_patch", patch_mode if patch_mode in _APPLY_PATCH_MODES else None),
            mcp_tool_timeout_ms=positive("mcp_tool_timeout_ms"),
            question_answer_wait_seconds=answer_wait,
            prompt_cache_ttl=checked(
                "prompt_cache_ttl", normalize_prompt_cache_ttl(_text(fields, "prompt_cache_ttl"))),
            thread_session_id=_text(fields, "thread_session_id"),
            thread_resume_id=resume_id,
            explicit_thread=_text(fields, "explicit_thread") in ("1", "true"),
            fork_session=bool(resume_id and fields.get("fork_session") == "1"),
            task_turn_capability=_text(fields, "task_turn_capability"),
            remote_mcp=parse_remote_mcp(fields.get(REMOTE_MCP_FIELD)),
            access_path=str(access_path).strip() if access_path is not None else None,
            access_path_provider=_text(fields, "access_path_provider"),
            secondary_route=checked(
                "secondary_route", _secondary_route(fields.get("secondary_route"))),
            private_session=_text(fields, PRIVATE_FIELD),
            skill_selection=fields.get(SELECTION_FIELD),
            injected_skills=fields.get(INJECTED_FIELD),
            room_freeze=fields.get(ROOM_FREEZE_FIELD),
            computer_access=state_from_fields(fields),
            local_answer_only=fields.get("local_answer_only") == "1",
            workspace_bot=fields.get("workspace_bot"),
            invalid=frozenset(invalid),
        )


def _text(fields: Mapping[str, Any], name: str) -> str | None:
    return str(fields.get(name) or "").strip() or None


def _secondary_route(raw: Any) -> dict | None:
    """TASK-2836: a malformed bundle means no fallback, never a failed send."""
    try:
        value = json.loads(raw) if raw else None
    except (TypeError, ValueError):
        return None
    if not isinstance(value, dict) or not _text(value, "model"):
        return None
    path = value.get("access_path")
    return {
        "model": _text(value, "model"),
        "access_path": str(path).strip() if path is not None else None,
        "access_path_provider": _text(value, "access_path_provider"),
        "endpoint_id": value.get("endpoint_id"),
    }
