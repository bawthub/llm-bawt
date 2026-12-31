"""Which SDK session a turn resumes, and how a cold start gets its history."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from agent_bridge.private_home import session_home

from agent_bridge.chat_command import ChatSendCommand

logger = logging.getLogger("claude_code_bridge.bridge")


@dataclass
class TurnSession:
    """The SDK session behind one turn, across its retries."""

    resume_id: str | None
    # TASK-3887: a side chat's first turn starts from a copy of the main
    # transcript. The main session is only read, never written.
    forking: bool = False
    # Marks the actual first turn of an SDK session ("seeded" or "clean"). The
    # thread's stored session key is overwritten on reset, so historical turn
    # timestamps cannot recover this boundary.
    session_start: str | None = None
    # TASK-2286: a seed whose thread binding failed is persisted again at this
    # turn's init.
    seed_unpersisted: bool = False
    cold_seeded: bool = False

    @classmethod
    async def open(cls, bridge: Any, req: ChatSendCommand, model: str, *, reset: bool) -> TurnSession:
        """Resume the thread's session, or seed a new one from the app's history.

        The app resolved the thread's stored SDK session id (model-checked);
        none means a cold start: first-ever run, post-model-switch or post-/new.
        """
        thread = req.thread_session_id or "(active)"
        resume_id = None if reset else req.thread_resume_id
        if resume_id:
            logger.info("Resuming thread: thread=%s resume=%s", thread, resume_id)
            return cls(resume_id, forking=bool(req.fork_session))
        logger.info("No resume key for thread=%s (cold-start)", thread)
        session = cls(None)
        seed = await session._seed(bridge, req, model)
        # A reset followed by a task promises the selected continuity. A failed
        # retained seed must stop before the SDK executes that task in an
        # accidentally clean context.
        if (req.bridge_reset_action == "reset_follow_up"
                and isinstance(seed, dict)
                and seed.get("reason")
                and not seed.get("clean_start")):
            raise RuntimeError(f"new-session seed failed: {seed['reason']}")
        if session.resume_id:
            session.cold_seeded = True
            logger.info(
                "Cold-start seeded session for %s: %s (%s summaries, %s msgs)",
                req.bot_slug, session.resume_id,
                seed.get("summary_count"), seed.get("message_count"),
            )
        return session

    async def restart(self, bridge: Any, req: ChatSendCommand, model: str) -> None:
        """Drop a wedged SDK session; the next init persists its replacement
        to the same durable thread."""
        self.resume_id = None
        self.forking = False
        self.session_start = "clean"
        if not self.cold_seeded:
            return
        # TASK-2286: re-seed so the retry keeps the continuity its reset ack
        # reports.
        seed = await self._seed(bridge, req, model)
        if self.resume_id is None and req.bridge_reset_action == "reset_follow_up":
            raise RuntimeError(f"new-session seed failed on retry: {(seed or {}).get('reason')}")

    async def _seed(self, bridge: Any, req: ChatSendCommand, model: str) -> dict | None:
        seed = await bridge._seed_new_session(
            req.bot_slug, model, injected=req.inject_messages,
            thread_session_id=req.thread_session_id,
            framing=req.inject_seed_framing,
            private_home=session_home("claude", req.bot_slug, req.private_session),
            workspace_key=req.workspace_key,
        )
        if seed and seed.get("seeded"):
            self.resume_id = seed["session_id"]
            self.seed_unpersisted = seed.get("persisted") is False
            self.session_start = "seeded"
        else:
            self.session_start = "clean"
        return seed

    def replaced_by(self, session_id: str) -> bool:
        """Whether the SDK started another session despite the resume key."""
        return bool(self.resume_id) and not self.forking and session_id != self.resume_id


__all__ = ["TurnSession"]
