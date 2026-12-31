"""Request-local proof for a Codex reset, optionally followed by one task.

The reset names the exact seed it applied (TASK-1579): an empty seed is a
clean start, a non-empty one is a fresh provider thread the bridge seeded and
bound before acknowledging.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from agent_bridge.chat_command import ChatSendCommand
from agent_bridge.continuity import seed_receipt


@dataclass
class CodexResetEvidence:
    thread_session_id: str
    previous_provider_id: str | None
    provider_session_id: str | None = None
    reset_only: bool = False
    seed: list | None = None
    #: Where the thread runs (``ChatSendCommand.place``).
    place: str | None = None

    @classmethod
    def from_command(cls, command: ChatSendCommand) -> CodexResetEvidence | None:
        action = command.bridge_reset_action
        if not action:
            return None
        if (action not in {"reset_only", "reset_follow_up"} or command.explicit_thread
                or not command.thread_session_id):
            raise ValueError("Invalid structured Codex reset command")
        seed = command.inject_messages
        reset_only = action == "reset_only"
        names_resume = command.thread_resume_id or "thread_resume_id" in command.invalid
        if reset_only and (seed is None or names_resume):
            raise ValueError("Standalone Codex reset requires an explicit seed and no resume identity")
        return cls(command.thread_session_id, command.thread_resume_id, reset_only=reset_only, seed=seed,
                   place=command.place)

    @property
    def clean_start(self) -> bool:
        """A standalone reset with nothing to seed opens no provider thread."""
        return self.reset_only and not self.seed

    async def bind(self, bridge: Any, *, bot_id: str, provider_id: Any, model: str) -> None:
        if not isinstance(provider_id, str) or not provider_id.strip():
            raise RuntimeError("Codex reset has no fresh provider session identity")
        if provider_id == self.previous_provider_id:
            raise RuntimeError("Codex reset reused the previous provider session")
        if self.provider_session_id is not None:
            if self.provider_session_id != provider_id:
                raise RuntimeError("Codex reset provider session changed during the turn")
            return
        await bridge._set_thread_session(
            self.thread_session_id, bot_id, provider_id, model, place=self.place, required=True,
        )
        self.provider_session_id = provider_id

    def acknowledgment(self) -> dict:
        if not self.clean_start and not self.provider_session_id:
            raise RuntimeError("Codex reset provider binding is unverified")
        return {
            "thread_session_id": self.thread_session_id,
            "provider_session_id": self.provider_session_id,
            # A clean standalone reset deliberately creates no dummy provider
            # turn; the app must also prove its successor has no Codex key.
            "clean_start": self.clean_start,
            **seed_receipt(self.seed),
        }
