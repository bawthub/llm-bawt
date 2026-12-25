"""Shared bridge hooks for changed-file attribution."""

from __future__ import annotations

import asyncio
import logging
import os
from typing import Any, Awaitable, Callable

from .changed_files import ToolChangedFileCapture, is_file_modifying_tool
from .events import AgentEvent, AgentEventKind
from .turn_snapshots import TurnSnapshotObserver, file_identity

logger = logging.getLogger(__name__)

# A start snapshot slower than this lets the tool run anyway; the tree's start
# then may include that tool's effects (under-attribution, never misattribution).
TURN_SNAPSHOT_HOOK_TIMEOUT_SECONDS = 10.0
_TERMINAL_KINDS = frozenset({AgentEventKind.ASSISTANT_DONE, AgentEventKind.ERROR})
# Trees a session's previous turn touched, pre-observed at the next turn's
# start by bridges whose tool notifications race execution (Codex).
CARRIED_TREES_PER_SESSION = 4


def turn_snapshots_enabled() -> bool:
    return os.getenv("AGENT_TURN_SNAPSHOTS", "1").strip().lower() not in ("0", "false", "off", "no")


class ChangedFileLifecycleMixin:
    """Attach changed-file capture to standardized bridge events.

    Edit/Write-style tools are captured per call: the declared ``file_path`` is
    snapshotted and a FILE_CHANGED event is emitted as soon as the tool ends.
    Shell-command edits (TASK-1218) come from per-turn Git snapshots of the
    trees a turn touched; bridges that call ``_observe_tool_for_turn_snapshot``
    from a pre-execution hook get them as FILE_CHANGED events published just
    before the turn's terminal event.

    Bridges without a blocking pre-execution hook (Codex runs with
    ``approvalPolicy=never``; its ``item/started`` notification races the
    command) also call ``_begin_turn_snapshot`` before the turn starts.  That
    pre-observes the trees the session's previous turn touched, so only the
    first command in a newly touched tree can race its own start snapshot,
    which loses that command's effects (under-attribution) but never
    misattributes.
    """

    # Made on first use, so a bridge that never captures holds none of them.
    _turn_snapshot_carried: dict[str, list[str]] | None = None
    _turn_snapshots: TurnSnapshotObserver | None = None
    _tool_changed_file_capture: ToolChangedFileCapture | None = None
    _file_work_tail: dict[str, asyncio.Task] | None = None

    async def _begin_turn_snapshot(self, request_id: str, session_key: str | None) -> None:
        """Turn-start hook: take start snapshots of the session's carried trees."""
        carried = (self._turn_snapshot_carried or {}).get(session_key or "")
        for root in list(carried or ()):
            await self._observe_tool_for_turn_snapshot(
                request_id, session_key, {"tool_name": "turn_start", "tool_input": {}, "cwd": root},
            )

    def _carry_turn_snapshot_trees(self, session_key: str | None, receipts: list[dict[str, Any]]) -> None:
        if not session_key:
            return
        # Only trees this session actually changed.  Carrying trees it merely
        # read would re-register them every turn and mark other bots' live
        # turns there as overlapping (ineligible_shared_tree_busy).
        roots = [str(r["tree"]) for r in receipts
                 if r.get("tree") and r.get("status") in {"observed", "observed_partial"}]
        if not roots:
            return
        carried = self._turn_snapshot_carried
        if carried is None:
            carried = {}
            self._turn_snapshot_carried = carried
        merged = list(dict.fromkeys([*roots, *carried.get(session_key, [])]))
        carried[session_key] = merged[:CARRIED_TREES_PER_SESSION]

    def _turn_snapshot_observer(self) -> TurnSnapshotObserver:
        observer = self._turn_snapshots
        if observer is None:
            observer = TurnSnapshotObserver()
            self._turn_snapshots = observer
        return observer

    async def _observe_tool_for_turn_snapshot(
        self, request_id: str, session_key: str | None, input_data: Any,
    ) -> None:
        """Pre-execution hook: make the trees this tool references candidates."""
        if not request_id or not turn_snapshots_enabled() or not isinstance(input_data, dict):
            return
        tool_name = str(input_data.get("tool_name") or "")
        if tool_name.startswith("mcp__"):
            return
        try:
            await asyncio.wait_for(
                asyncio.to_thread(
                    self._turn_snapshot_observer().observe_tool,
                    request_id=request_id,
                    # Session keys are "<bot>:<user>..."; the bot slug is the
                    # commit author a HEAD advance must match.
                    bot_id=(session_key or "").split(":", 1)[0] or None,
                    tool_input=input_data.get("tool_input"),
                    cwd=input_data.get("cwd"),
                    tool_name=tool_name,
                ),
                timeout=TURN_SNAPSHOT_HOOK_TIMEOUT_SECONDS,
            )
        except Exception:
            logger.debug("turn snapshot observe failed request_id=%s", request_id, exc_info=True)

    async def _command_file_events(self, request_id: str, terminal: AgentEvent) -> list[AgentEvent]:
        """End-of-turn snapshots as FILE_CHANGED events (before the terminal)."""
        try:
            paths = self._changed_file_capture().captured_paths(request_id)
            files, receipts = await asyncio.to_thread(
                self._finish_turn_snapshot, request_id, paths)
            self._carry_turn_snapshot_trees(terminal.session_key, receipts)
        except Exception:
            logger.warning("turn snapshot finish failed request_id=%s", request_id, exc_info=True)
            return []
        return [
            AgentEvent(
                event_id=f"{terminal.event_id}:command-file:{index}",
                session_key=terminal.session_key,
                run_id=terminal.run_id,
                kind=AgentEventKind.FILE_CHANGED,
                origin="system",
                tool_name="Bash",
                tool_arguments={},
                tool_use_id=None,
                seq=terminal.seq,
                timestamp=terminal.timestamp,
                raw={"file": file_data},
                provider=terminal.provider,
                trigger_message_id=terminal.trigger_message_id,
            )
            for index, file_data in enumerate(files)
        ]

    def _finish_turn_snapshot(self, request_id: str, paths: list[Any]) -> tuple[list, list]:
        covered = [identity for path in paths if (identity := file_identity(path)) is not None]
        return self._turn_snapshot_observer().finish(request_id, covered=covered)

    def _changed_file_capture(self) -> ToolChangedFileCapture:
        capture = self._tool_changed_file_capture
        if capture is None:
            capture = ToolChangedFileCapture(cwd=self._cwd)
            self._tool_changed_file_capture = capture
        return capture

    def _capture_changed_file_event(
        self,
        event: AgentEvent,
        *,
        request_id: str | None = None,
    ) -> AgentEvent | None:
        try:
            capture = self._changed_file_capture()
            capture_request_id = request_id or event.run_id or ""
            if event.kind == AgentEventKind.TOOL_START:
                capture.start(
                    request_id=capture_request_id,
                    tool_use_id=event.tool_use_id,
                    tool_name=event.tool_name,
                    arguments=event.tool_arguments,
                )
                return None
            if event.kind != AgentEventKind.TOOL_END:
                return None
            finished = capture.finish(
                request_id=capture_request_id,
                tool_use_id=event.tool_use_id,
                tool_name=event.tool_name,
            )
            if finished is None:
                return None
            tool_name, arguments, file_data = finished
            return AgentEvent(
                event_id=f"{event.event_id}:file-changed",
                session_key=event.session_key,
                run_id=event.run_id,
                kind=AgentEventKind.FILE_CHANGED,
                origin="system",
                tool_name=tool_name,
                tool_arguments=arguments,
                tool_use_id=event.tool_use_id,
                parent_tool_use_id=event.parent_tool_use_id,
                seq=event.seq,
                timestamp=event.timestamp,
                raw={"file": file_data},
                provider=event.provider,
                trigger_message_id=event.trigger_message_id,
            )
        except Exception:
            logger.debug("changed-file tool attribution failed", exc_info=True)
            return None

    def _publish_run_event_with_changed_file(
        self,
        request_id: str,
        event: AgentEvent,
    ) -> None:
        """Capture before TOOL_START; publish FILE_CHANGED after TOOL_END.

        Reading the changed files runs git, so it happens on a worker thread.
        From then until it is done, this run's later events queue behind it and
        keep their order; other runs are not held up.
        """
        if event.kind == AgentEventKind.TOOL_START:
            # On the loop on purpose: this must read the file before the tool
            # runs. It is one bounded read, with no git for ordinary paths.
            self._capture_changed_file_event(event, request_id=request_id)
        ends_file_tool = event.kind == AgentEventKind.TOOL_END and is_file_modifying_tool(event.tool_name)
        ends_observed_turn = (
            event.kind in _TERMINAL_KINDS and self._turn_snapshot_observer().observing(request_id)
        )
        if not (ends_file_tool or ends_observed_turn or request_id in self._file_work()):
            self._publisher.publish_run_event(request_id, event)
            return

        ends_run = event.kind in _TERMINAL_KINDS
        if ends_run:
            self._held_final_events()[request_id] = event

        async def publish() -> None:
            if ends_run:
                for file_event in await self._command_file_events(request_id, event):
                    self._publisher.publish_run_event(request_id, file_event)
                self._release_final_event(request_id)
                return
            self._publisher.publish_run_event(request_id, event)
            if ends_file_tool:
                file_event = await asyncio.to_thread(
                    self._capture_changed_file_event, event, request_id=request_id)
                if file_event is not None:
                    self._publisher.publish_run_event(request_id, file_event)

        self._after_file_work(request_id, publish)

    def _held_final_events(self) -> dict[str, AgentEvent]:
        """Request id -> its final event, while that waits behind file work."""
        return self.__dict__.setdefault("_held_finals", {})

    def _release_final_event(self, request_id: str) -> None:
        """Publish the run's final event if it is still waiting.

        Readers stop at ``done``, so nothing may publish ``done`` without this:
        a final event after it is never read, and a cut-off run looks finished.
        """
        event = self._held_final_events().pop(request_id, None)
        if event is not None:
            self._publisher.publish_run_event(request_id, event)

    def _publish_after_queued_events(self, request_id: str, publish: Callable[[], None]) -> None:
        """Call ``publish`` once the run's queued events are out; now if none are."""
        if request_id not in self._file_work():
            publish()
            return

        async def step() -> None:
            publish()

        self._after_file_work(request_id, step)

    def _file_work(self) -> dict[str, asyncio.Task]:
        """Request id -> its last queued step, while one is still running."""
        if self._file_work_tail is None:
            self._file_work_tail = {}
        return self._file_work_tail

    def _after_file_work(self, request_id: str, step: Callable[[], Awaitable[None]]) -> asyncio.Task:
        """Run ``step`` after everything already queued for this request."""
        tails = self._file_work()
        previous = tails.get(request_id)

        async def run() -> None:
            if previous is not None:
                await asyncio.wait({previous})
            try:
                await step()
            except Exception:
                logger.exception("changed-file step failed request_id=%s", request_id)

        def done(task: asyncio.Task) -> None:
            if tails.get(request_id) is task:
                del tails[request_id]

        task = tails[request_id] = asyncio.create_task(run())
        task.add_done_callback(done)
        return task

    async def _end_changed_file_request(self, request_id: str) -> None:
        """Wait for the run's queued events, then drop its capture state.

        Every send ends here, so its terminal event is out before its run is
        reported done. The work finishes even if this wait is cancelled.
        """
        async def discard() -> None:
            self._changed_file_capture().discard_request(request_id)
            await asyncio.to_thread(self._turn_snapshot_observer().discard, request_id)

        await asyncio.shield(self._after_file_work(request_id, discard))
