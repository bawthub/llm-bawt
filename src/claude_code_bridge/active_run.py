"""Live Claude SDK run control for mid-turn steering.

Two delivery priorities map onto the Claude Code CLI's command queue:

``now``
    SDK ``interrupt()`` + replacement query. Kills in-flight tools. Used for
    explicit user redirection.
``next``
    The message is written to the CLI's stdin with our uuid and
    ``priority: "next"``. The CLI folds it into the next model call once the
    running tools return; if the turn is already producing its final answer the
    CLI runs it as a follow-up turn instead. Nothing is interrupted. Used for
    bot-originated deliveries (TASK-934).

Waiting messages (TASK-5186). Everything the CLI has not read yet, whoever
sent it and by whatever route, is one CLI command: a new ``next`` message takes
the unread command back (``cancel_async_message``, whose receipt is false once
the CLI read it) and one command with every message in order is written in its
place. The command is the messages' *carrier*. All state here is kept per
message; only the carrier maps know which command a message is in, and a
carrier's lifecycle frame is applied to each of its messages in order.

The CLI reports each uuid-tagged command's fate via ``command_lifecycle``
frames (queued -> started -> completed|cancelled|discarded|refused). The
Python SDK's parser drops that frame type, so :meth:`ClaudeActiveRun.messages`
reads the raw frame stream, tracks our commands, and withholds a ResultMessage
while an injected command has not started yet — the follow-up turn's own
result then ends the llm-bawt request.

Every model-facing word is app-rendered prompt-registry text
(:mod:`agent_bridge.steer_contract`); this module only joins it.

Lifecycle publication (TASK-1300). Every held command, whatever its origin,
publishes its CLI lifecycle through ``on_command_lifecycle``. A rejection
carries a ``proof`` only when the bridge knows the command can never run:

``cli_terminal``
    The CLI's own cancelled/discarded/refused frame, with no started frame
    before it on the ordered stream.
``sweep_receipt``
    An escalation's interrupt receipt listed the command as cancelled, the
    ordered receipt barrier completed with no started frame for it, and no
    replacement query was ever written.

When the bridge cannot know, it publishes ``uncertain`` and never a
rejection. The app fences an uncertain command and never re-queues it.

Finishing (TASK-1344). Once :meth:`ClaudeActiveRun.messages` yields the
ResultMessage that ends the run, the send handler finalizes and tears down.
No steer can be served after that point: the CLI would run it as a follow-up
nobody renders. ``now`` and ``next`` steers are refused there with
:data:`STEER_RUN_FINISHING` before anything is written, so the caller sends the
message as a fresh turn. A command written earlier is settled from the CLI
frames the SDK reader buffered but the consumer never took; those are read
from a clone of the SDK's receive stream taken when the consumer stops, so
the teardown's ``close_receive_stream()`` does not discard them.
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid as uuid_mod
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Any

import anyio

from agent_bridge.maintenance import is_compact_command
from agent_bridge.steer_contract import (
    JOIN_ANY,
    LIFECYCLE_REJECTED,
    LIFECYCLE_STARTED,
    PROOF_CLI_TERMINAL,
    PROOF_STOP_SWEEP,
    PROOF_SWEEP_RECEIPT,
    PROOF_USER_CANCEL,
    STEER_ITEMS_SLOT,
    STEER_RUN_FINISHING,
    STEER_UNFRAMED,
    STEER_UNSUPPORTED_TRANSPORT,
    render_interrupt,
    render_together,
)
from agent_bridge.workspace_input import names_workspace_input

from .mcp_reconnect import McpReconnectMonitor
from .run_teardown import RunTeardown
from .sdk_internals import (
    buffered_frames,
    clone_receive,
    parse_frame,
    query_handle,
    send_control_request,
)
from .turn_watchdog import MAX_OVERRUN_SECONDS

logger = logging.getLogger(__name__)

STEER_PRIORITIES = frozenset({"now", "next"})
# TASK-5186: how long a new message waits to be put together with the unread
# ones. The app gives the whole steer 10 s, so this leaves room for the write.
JOIN_TAKE_BACK_S = 2.0

# Lifecycle states (Claude Code CLI ``command_lifecycle`` frames).
_UNSTARTED = frozenset({"sent", "queued"})
_ACCEPTED = frozenset({"queued", "started", "completed"})
_REJECTED = LIFECYCLE_REJECTED
_STARTED = LIFECYCLE_STARTED
# Mirrors claude_agent_sdk.types.TERMINAL_TASK_STATUSES.
_TERMINAL_TASK_STATUSES = frozenset({"completed", "failed", "stopped", "killed"})
# TASK-595: how long a run waits for background subagents after its first
# result. A silent background task is expected, so the watchdog applies this
# bound instead of its SDK-idle limit while the run holds its result, and
# extends it while the process tree is still working (TASK-2698). Frames that
# keep arriving (progress) are work too; the hard ceiling ends any wait.
DEFAULT_BACKGROUND_WAIT_MAX_S = 900.0
DEFAULT_BACKGROUND_WAIT_CEILING_S = DEFAULT_BACKGROUND_WAIT_MAX_S + MAX_OVERRUN_SECONDS


class BackgroundWaitTimeout(RuntimeError):
    """Background subagents outlived the run's hard wait bound (TASK-595)."""

# ``proof`` values on a published lifecycle (see the module docstring); the
# two proven-not-run proofs are shared with the app (steer_contract).
PROOF_REPLAYED = "replayed"
PROOF_BARRIER_TIMEOUT = "barrier_timeout"
PROOF_MISSING_RECEIPT = "missing_receipt"
PROOF_STARTED_IN_SWEEP = "started_in_sweep"
PROOF_REPLACEMENT_WRITE_UNCERTAIN = "replacement_write_uncertain"
PROOF_TEARDOWN = "teardown"

# The CLI's canned tool_result for tools killed by an interrupt. Recording it
# verbatim made steer interruptions look like user permission denials.
_CLI_REJECTION_PREFIX = "The user doesn't want to proceed with this tool use"
STEER_INTERRUPTED_TOOL_RESULT = (
    "Interrupted by mid-turn steering — this tool call was cancelled before it "
    "completed (not a permission denial)."
)


def _command_uuid(message_id: str | None) -> str:
    """Use the caller's message id when it is a UUID, else mint one."""
    if message_id:
        try:
            return str(uuid_mod.UUID(str(message_id)))
        except ValueError:
            pass
    return str(uuid_mod.uuid4())


def _user_content(text: str, images: Any = ()) -> str | list[dict]:
    """The CLI user-message content: ``text``, plus image blocks when any.

    Same block shape as a normal multimodal send (send_turn).
    """
    if not images:
        return text
    content: list[dict] = [{"type": "text", "text": text}]
    for image in images:
        content.append({
            "type": "image",
            "source": {"type": "base64", "media_type": image["mimeType"], "data": image["content"]},
        })
    return content


def _join_readmits(readmits: list[str | None]) -> str | None:
    """One re-admission for messages that were joined, first one's session kept."""
    parts = [json.loads(readmit) for readmit in readmits if readmit]
    if not parts:
        return None
    return json.dumps({
        **parts[0],
        "content": "\n\n".join(part["content"] for part in parts if part.get("content")),
        "attachment_ids": [asset for part in parts for asset in part.get("attachment_ids") or []],
    })


def _query_prompt(content: str | list[dict]) -> Any:
    """``client.query`` input for ``content``: a string, or one user frame."""
    if isinstance(content, str):
        return content

    async def _frames():
        yield {"type": "user", "message": {"role": "user", "content": content}, "parent_tool_use_id": None}

    return _frames()


def _starts_host_query(data: Any) -> bool:
    """A frame only a live host query emits; a subagent's names its parent."""
    if not isinstance(data, dict):
        return False
    if data.get("type") == "system":
        return data.get("subtype") == "init"
    return data.get("type") in ("assistant", "stream_event") and not data.get("parent_tool_use_id")


def _nonhuman_result_origin(message: Any) -> str | None:
    """Return the SDK origin kind when a result belongs to an injected message.

    The SDK may drain an older background notification's result before it
    starts this run's own prompt. Only an explicit non-human origin is stale;
    the run's own result has no origin or ``kind=human``.
    """
    origin = getattr(message, "origin", None)
    kind = origin.get("kind") if isinstance(origin, dict) else None
    return kind if kind not in (None, "human") else None


@dataclass(frozen=True)
class HeldCommand:
    """A ``next`` command written to the CLI, kept so a sweep can replay it."""

    uuid: str
    origin: str
    item: str
    steer_rpc_id: str | None = None
    # TASK-774: images that rode this command, replayed with its item.
    images: tuple = ()
    # TASK-3406: the app's opaque re-admission JSON, returned on a stop sweep.
    readmit: str | None = None
    # TASK-3806: a ``bot``-origin delivery of the user's own message.
    user_authored: bool = False
    # The exact text when it goes in by itself, and the frame it shares with
    # others that wait ("" keeps it by itself), TASK-5186.
    framed: str = ""
    frame: str = ""
    spoken: bool = False
    # The user's own message may share a bubble with their next one.
    joinable: bool = False
    # The waiting message this one was added to. Its id names them both.
    joined_to: str | None = None

    @property
    def users_own(self) -> bool:
        """The user wrote it, so they may interrupt for it or cancel it."""
        return self.origin == "user" or self.user_authored


@dataclass
class _SweepWindow:
    """Frames for the escalation's eligible commands, held until it settles."""

    eligible: frozenset[str]
    buffered: list[tuple[str, str]] = field(default_factory=list)


@dataclass
class _SweepProgress:
    """How far one ``interrupt(cancel_queued)`` sweep got, for its settlement."""

    interrupted: bool = False
    receipt_valid: bool = False
    barrier_done: bool = False
    swept: list[str] = field(default_factory=list)
    swept_ids: set[str] = field(default_factory=set)
    survivors: list[str] = field(default_factory=list)


@dataclass
class ClaudeActiveRun:
    """Own the control plane for one live ``ClaudeSDKClient`` run.

    ``now`` steering is an SDK interrupt followed by a new query on the same
    client. The CLI emits one ``error_during_execution`` ResultMessage for the
    interrupted request before it starts the replacement query; the single
    bridge response consumer must drain that boundary rather than finalizing
    the llm-bawt turn on it.
    """

    client: Any
    request_id: str
    _steer_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    _expected_interrupt_results: int = 0
    # Arm alongside the now-steer interrupt, before the CLI can emit its
    # result; the replacement query may not have returned yet (TASK-1879).
    _pending_now_interrupts: int = 0
    _injected_notification_active: bool = False
    # TASK-595: background subagents. When enabled, a result that arrives while
    # CLI tasks are still running is withheld; the task-notification turn's
    # result that follows once every task has settled ends the run instead.
    background_tasks: bool = False
    _active_tasks: set[str] = field(default_factory=set)
    _task_descriptions: dict[str, str] = field(default_factory=dict)
    # TASK-3760: told what the turn is idly waiting on (one description per live
    # task, "" when unnamed), then None once the model runs again.
    on_background_wait: Callable[[list[str] | None], None] | None = None
    _wait_reported: bool = False
    _background_wait: bool = False
    _background_result: Any = None
    background_wait_max_s: float = DEFAULT_BACKGROUND_WAIT_MAX_S
    background_wait_ceiling_s: float = DEFAULT_BACKGROUND_WAIT_CEILING_S
    _background_since: float | None = None
    _unanswered_since: float | None = None
    # A steer accepted while subagents run means someone wants this turn to
    # end with a reply (a user correction, an ops quiesce): later results stop
    # waiting for background work (TASK-595).
    _steered_over_background: bool = False
    # Track surviving attempts, not saved booleans: overlapping failures may
    # roll back in either order.
    _background_steer_intents: set[object] = field(default_factory=set)
    _background_steer_baseline: bool | None = None
    _completed: asyncio.Event = field(default_factory=asyncio.Event)
    _steer_timeout_s: float = field(default=8.0, repr=False)
    # command_uuid -> last lifecycle state for ``next`` injections.
    _commands: dict[str, str] = field(default_factory=dict)
    _command_events: dict[str, asyncio.Event] = field(default_factory=dict)
    _user_commands: set[str] = field(default_factory=set)
    # Every ``next`` command, in send order (dict insertion order).
    _held: dict[str, HeldCommand] = field(default_factory=dict)
    # Those whose sender was told they wait here, so the bridge answers for them.
    _admitted: set[str] = field(default_factory=set)
    # Permanent started evidence for the current send of each uuid.
    _started_ever: set[str] = field(default_factory=set)
    # Swept commands carried by an accepted replacement query.
    _replayed: set[str] = field(default_factory=set)
    # Commands the bridge itself settled (cancelled/uncertain); later CLI
    # frames for them are not republished.
    _settled: dict[str, str] = field(default_factory=dict)
    # TASK-5186: CLI command uuid -> the messages in it, in send order, and back.
    _carriers: dict[str, tuple[str, ...]] = field(default_factory=dict)
    _carrier_of: dict[str, str] = field(default_factory=dict)
    # Carriers taken back from the CLI: nothing it says about them matters now.
    _gone: set[str] = field(default_factory=set)
    # Carriers whose take-back got no receipt. They are left alone.
    _stuck: set[str] = field(default_factory=set)
    # A take-back in progress -> messages whose rejection frame came before its receipt.
    _taking_back: dict[str, list[tuple[str, str]]] = field(default_factory=dict)
    _sweep: _SweepWindow | None = None
    _frames_taken: int = 0
    _frame_progress: asyncio.Event = field(default_factory=asyncio.Event)
    _escalations: dict[str, str] = field(default_factory=dict)
    _cancellations: dict[str, str] = field(default_factory=dict)
    # TASK-4901: cancelled message id -> everything taken back with it, as a re-admission.
    _taken_back: dict[str, str | None] = field(default_factory=dict)
    # Replayed commands awaiting the replacement's completion, in send order.
    _escalated_pending: dict[str, None] = field(default_factory=dict)
    _cli_capabilities: set[str] = field(default_factory=set)
    on_command_lifecycle: Callable[[dict[str, Any]], None] | None = None
    _withheld_result: Any = None
    # Capture send identity, not just UUID: an explicitly re-sent command is
    # new work even if it reuses the UUID of an earlier rejected send.
    _withheld_started_commands: dict[str, HeldCommand] = field(default_factory=dict)
    lifecycle_supported: bool = False
    maintenance: bool = False
    local_answer_only: bool = False
    # Once steering may have reached the CLI, replaying the original prompt
    # loses user input even if no model text/tool block ever arrived.
    steering_attempted: bool = False
    # The run's one bounded teardown, shared with the send (TASK-1232 S1).
    teardown: RunTeardown | None = None
    # Set when ``messages()`` yields the run's terminal ResultMessage
    # (TASK-1344); steers are refused from then on.
    _finishing: bool = False
    # Clone of the SDK frame buffer, taken when the consumer stops.
    _teardown_frames: Any = None
    _mcp_monitor: McpReconnectMonitor | None = field(default=None, repr=False)

    async def steer(
        self,
        message: str,
        *,
        priority: str = "now",
        message_id: str | None = None,
        origin: str = "system",
        framed_message: str | None = None,
        interrupt_item: str | None = None,
        steer_rpc_id: str | None = None,
        images: list[dict] | None = None,
        readmit: str | None = None,
        user_authored: bool = False,
        join: str = "",
        next_frame: str | None = None,
        spoken: bool = False,
    ) -> dict[str, Any]:
        """Deliver ``message`` into the live run at ``priority``.

        ``join`` (``JOIN_FIELD``) lets a ``next`` message of the user's join the
        one they still have waiting (TASK-4901). The result's ``joined_to`` names that
        message, and ``duplicate`` says this id was already accepted.

        ``next_frame`` is the frame a ``next`` message shares with others still
        waiting (TASK-5186); ``spoken`` says the user said it on a call.
        ``framed_message`` is the exact model-facing text and
        ``interrupt_item`` is this message's replay item. Both are rendered by
        the app (:mod:`agent_bridge.steer_contract`). A ``system`` steer is
        already final registry text and goes verbatim. ``images`` ride the
        same user message as image blocks (TASK-774).
        """
        # The app retains these as durable, separate turns. Never inject them
        # into compaction or reinterpret a new command as ordinary steering.
        if self.maintenance:
            raise RuntimeError("maintenance_active")
        if is_compact_command(message):
            raise RuntimeError("maintenance_command_requires_turn")
        text = message.strip()
        if not text:
            raise ValueError("Steering message must not be empty")
        if priority not in STEER_PRIORITIES:
            raise ValueError(f"Unknown steer priority: {priority!r}")
        if self.local_answer_only and (images or names_workspace_input(text)):
            # The current SDK transport holds an immutable no-tools pass.
            # Refuse before interrupt/write so ordinary admission can run it.
            raise RuntimeError(STEER_UNSUPPORTED_TRANSPORT)
        if origin == "system":
            framed = framed_message if (framed_message or "").strip() else text
            item = interrupt_item if (interrupt_item or "").strip() else text
        else:
            framed = framed_message or ""
            item = interrupt_item or ""
            if not framed.strip() or (priority == "next" and not item.strip()):
                raise RuntimeError(STEER_UNFRAMED)
        if priority == "next" and origin == "user" and (
            not message_id or _command_uuid(message_id) != message_id
        ):
            raise ValueError("User next steer requires a UUID message_id")
        # Published before the write: the consumer can take the reply while
        # this await is still cleaning up. Undone if the steer fails.
        prior = self._mark_steer_over_background(origin)
        try:
            if priority == "next":
                return await self._steer_next(
                    framed, item, message_id, origin=origin, steer_rpc_id=steer_rpc_id,
                    images=tuple(images or ()), readmit=readmit, user_authored=user_authored,
                    join=join if origin == "user" or user_authored else "",
                    frame="" if origin == "system" else next_frame or "", spoken=spoken,
                )
            await self._steer_now(framed, images=tuple(images or ()))
            return {}
        except BaseException:
            self._rollback_steer_over_background(prior)
            raise

    async def _steer_next(
        self,
        framed: str,
        item: str,
        message_id: str | None,
        *,
        origin: str,
        steer_rpc_id: str | None,
        images: tuple = (),
        readmit: str | None = None,
        user_authored: bool = False,
        join: str = "",
        frame: str = "",
        spoken: bool = False,
    ) -> dict[str, Any]:
        """Queue ``framed`` for the next tool boundary without interrupting."""
        if not self.lifecycle_supported:
            # Without lifecycle frames the consumer cannot tell a folded message
            # from one that needs a follow-up turn; refusing lets the durable
            # delivery retry instead of risking a silently dropped message.
            raise RuntimeError("next_unsupported")
        command_uuid = _command_uuid(message_id)
        async with self._steer_lock:
            duplicate = self._commands.get(command_uuid, "discarded") not in _REJECTED
            event = await self._write_next_locked(
                framed, item, command_uuid, origin=origin,
                steer_rpc_id=steer_rpc_id, images=images, readmit=readmit,
                user_authored=user_authored, join=join, frame=frame, spoken=spoken,
            )
            admission = {"joined_to": self._held[command_uuid].joined_to, "duplicate": duplicate}
            try:
                await asyncio.wait_for(event.wait(), timeout=self._steer_timeout_s)
            except asyncio.TimeoutError:
                # Written to stdin but not yet acknowledged. The CLI reads stdin
                # in order, and the consumer keeps the run open while the command
                # is unstarted, so treat it as accepted rather than re-sending.
                logger.warning(
                    "next steer not yet acknowledged by CLI: request=%s uuid=%s origin=%s",
                    self.request_id,
                    command_uuid,
                    origin,
                )
                self._admitted.add(command_uuid)
                return admission
            final = self._commands.get(command_uuid)
            if final in _REJECTED:
                raise RuntimeError(f"steer_{final}")
            self._admitted.add(command_uuid)
            return admission

    def _join_head(self, waiting: tuple[str, ...]) -> str | None:
        """The user's waiting message a new one of theirs is added to, if any."""
        for uuid in reversed(waiting):
            held = self._held[uuid]
            if held.users_own and held.joined_to is None:
                return uuid if held.joinable else None
        return None

    def _followers(self, head: str) -> list[str]:
        """The still-waiting messages added to ``head``, in send order."""
        return [uuid for uuid in self._sweep_eligible() if self._held[uuid].joined_to == head]

    def _open_carrier(self) -> str | None:
        """The unread command a new message can be put together with, if any."""
        for uuid in reversed(self._sweep_eligible()):
            if self._held[uuid].origin == "system":
                continue  # a control row stays by itself
            carrier = self._carrier_of.get(uuid)
            if carrier is None or carrier in self._stuck or any(
                not self._held[member].frame or member in self._cancellations or member in self._escalations
                for member in self._carriers[carrier]
            ):
                return None
            return carrier
        return None

    async def _take_back(self, carrier: str, timeout: float) -> bool:
        """Withdraw one unread command from the CLI; the caller holds ``_steer_lock``.

        True only on the CLI's positive receipt: its messages are then in
        nothing and the caller owns them. False means the CLI already took it,
        and its frames tell the rest. Raises when there is no answer.
        """
        handle = query_handle(self.client)
        if handle is None:
            raise RuntimeError("cancel_unsupported_sdk")
        early = self._taking_back[carrier] = []
        taken = False
        try:
            receipt = await asyncio.wait_for(
                send_control_request(
                    handle, {"subtype": "cancel_async_message", "message_uuid": carrier},
                    timeout=timeout,
                ),
                timeout=timeout,
            )
            taken = receipt.get("cancelled") is True
        except BaseException:
            self._stuck.add(carrier)
            raise
        finally:
            del self._taking_back[carrier]
            if taken:
                self._gone.add(carrier)
                del self._carriers[carrier]
            elif early:
                self._note_members([uuid for uuid, _ in early], early[0][1], carrier)
        return taken

    async def _take_back_waiting(self) -> tuple[str, ...]:
        """Withdraw the unread command so a new message can share it (TASK-5186).

        Its messages in send order; empty when there is none or it can't be had,
        and the new message then goes by itself.
        """
        carrier = self._open_carrier()
        if carrier is None:
            return ()
        members = self._carriers[carrier]
        try:
            taken = await self._take_back(carrier, min(JOIN_TAKE_BACK_S, self._steer_timeout_s))
            return members if taken else ()
        except Exception as exc:
            logger.warning(
                "waiting messages not joined: request=%s command=%s error=%r", self.request_id, carrier, exc,
            )
            return ()

    async def _write_carrier(self, members: tuple[str, ...], carrier: str) -> None:
        """Write ``members`` to the CLI as one ``next`` command."""
        held = [self._held[uuid] for uuid in members]
        self._carriers[carrier] = members
        self._carrier_of.update(dict.fromkeys(members, carrier))
        self._gone.discard(carrier)
        self._stuck.discard(carrier)
        content = _user_content(render_together(held), [image for one in held for image in one.images])
        if len(members) > 1:
            logger.info("waiting messages joined: request=%s command=%s messages=%s",
                        self.request_id, carrier, self._describe(list(members)))

        async def _frames():
            yield {
                "type": "user",
                "message": {"role": "user", "content": content},
                "parent_tool_use_id": None,
                "uuid": carrier,
                "priority": "next",
            }

        self.steering_attempted = True
        await asyncio.wait_for(self.client.query(_frames()), timeout=self._steer_timeout_s)

    async def _write_next_locked(
        self, framed: str, item: str, command_uuid: str, *,
        origin: str, steer_rpc_id: str | None, images: tuple = (),
        readmit: str | None = None, user_authored: bool = False,
        join: str = "", frame: str = "", spoken: bool = False,
    ) -> asyncio.Event:
        """Write/register a next command; the caller must hold ``_steer_lock``.

        This is transport admission, not a CLI acceptance receipt: the caller
        waits on the returned event for that.
        """
        if self._completed.is_set():
            raise RuntimeError("no_active_run")
        if command_uuid in self._escalations:
            raise RuntimeError("steer_already_escalated")
        if command_uuid in self._cancellations:
            raise RuntimeError("steer_already_cancelled")
        state = self._commands.get(command_uuid)
        if state is not None and state not in _REJECTED:
            return self._command_events[command_uuid]
        self._refuse_new_command()
        waiting = await self._take_back_waiting() if frame else ()
        try:
            self._refuse_new_command()
        except RuntimeError:
            self._release_unrun(list(waiting))
            raise
        head = self._join_head(waiting) if join else None
        self._commands[command_uuid] = "sent"
        event = self._command_events[command_uuid] = asyncio.Event()
        # A legacy re-send is a new CLI command: drop the old send's evidence.
        self._held.pop(command_uuid, None)
        self._held[command_uuid] = HeldCommand(
            uuid=command_uuid, origin=origin, item=item, steer_rpc_id=steer_rpc_id,
            images=images, readmit=readmit,
            user_authored=user_authored, framed=framed, frame=frame, spoken=spoken,
            joinable=bool(join), joined_to=head if join in (JOIN_ANY, head) else None,
        )
        self._started_ever.discard(command_uuid)
        self._admitted.discard(command_uuid)
        self._replayed.discard(command_uuid)
        self._settled.pop(command_uuid, None)
        if self._held[command_uuid].users_own:
            self._user_commands.add(command_uuid)
        await self._write_carrier(
            (*waiting, command_uuid), str(uuid_mod.uuid4()) if waiting else command_uuid,
        )
        return event

    async def cancel_queued(self, message_id: str) -> str:
        """Withdraw one user message without interrupting the running tool.

        What was added to it goes with it (TASK-4901); other messages waiting
        in the same command are written again without it. ``cancel_async_message``
        returns false if the CLI has already folded the command into a turn.
        Never report success without its positive receipt, and never turn a
        timeout into a speculative retry.
        """
        async with self._steer_lock:
            held = self._held.get(message_id)
            head = (held.joined_to if held else None) or message_id
            prior = self._cancellations.get(head)
            if prior == "cancelled":
                return prior
            if prior is not None:
                raise RuntimeError(prior)
            if self._completed.is_set():
                raise RuntimeError("no_active_run")
            if head not in self._user_commands:
                raise RuntimeError("unknown_user_steer")
            if head in self._escalations:
                raise RuntimeError("steer_already_escalated")
            if self._commands.get(head) not in _UNSTARTED:
                raise RuntimeError("steer_already_started")
            group = [head, *self._followers(head)]
            carrier = self._carrier_of[head]
            rest = tuple(uuid for uuid in self._carriers[carrier] if uuid not in group)
            self._cancellations.update(dict.fromkeys(group, "cancellation_uncertain"))
            try:
                taken = await self._take_back(carrier, self._steer_timeout_s)
            except RuntimeError as exc:
                if str(exc) == "cancel_unsupported_sdk":  # nothing was asked
                    self._forget_cancellation(group)
                    self._stuck.discard(carrier)
                raise
            if not taken:
                # It was no longer removable. Its lifecycle frame will reveal
                # whether it started or ended.
                self._forget_cancellation(group)
                raise RuntimeError("steer_already_started")
            readmits = [self._held[uuid].readmit for uuid in group]
            self._taken_back[head] = _join_readmits(readmits) if all(readmits) else None
            self._cancellations.update(dict.fromkeys(group, "cancelled"))
            self._note_members(list(reversed(group)), "cancelled", carrier)
            if rest:
                try:
                    self._refuse_new_command()
                except RuntimeError:
                    self._release_unrun(list(rest))
                    return "cancelled"
                try:
                    await self._write_carrier(rest, str(uuid_mod.uuid4()))
                except Exception:
                    # The CLI may have them: its frames, or teardown, settle them.
                    logger.exception("waiting messages not confirmed rewritten: request=%s messages=%s",
                                     self.request_id, self._describe(list(rest)))
            return "cancelled"

    def _forget_cancellation(self, uuids: list[str]) -> None:
        for uuid in uuids:
            self._cancellations.pop(uuid, None)

    def taken_back(self, message_id: str) -> str | None:
        """The whole message a cancel of ``message_id`` withdrew, as its re-admission."""
        return self._taken_back.get(self.joined_to(message_id) or message_id)

    def joined_to(self, message_id: str) -> str | None:
        """The message that ``message_id`` was added to, if any."""
        held = self._held.get(message_id)
        return held.joined_to if held else None

    async def escalate(self, message_id: str, *, interrupt_frame: str | None = None) -> str:
        """Interrupt now, replaying every queued command the sweep removed.

        ``interrupt(cancel_queued=True)`` sweeps the CLI's whole queue, not one
        uuid, so one replacement query carries every swept command we hold, in
        send order (TASK-1300). The rules that keep this exactly-once:

        * eligible commands are frozen before the interrupt;
        * the replay set is computed only after the ordered receipt barrier,
          and never includes a command with started evidence;
        * a failure before any replacement write releases the swept commands
          as provably cancelled only when the barrier completed and none
          started; every other failure publishes them ``uncertain``;
        * an unconfirmed outcome is never retried.
        """
        async with self._steer_lock:
            prior = self._escalations.get(message_id)
            if prior == "escalated":
                return prior
            if prior is not None:
                raise RuntimeError(prior)
            if self._completed.is_set():
                raise RuntimeError("no_active_run")
            held = self._held.get(message_id)
            # TASK-1748: a system steer is a quiesce control row; bot steers
            # never interrupt a running tool (TASK-934).
            if held is None or not (held.users_own or held.origin == "system"):
                raise RuntimeError("unknown_user_steer")
            if self._commands.get(message_id) not in _UNSTARTED or message_id in self._started_ever:
                raise RuntimeError("steer_already_started")
            if not interrupt_frame or STEER_ITEMS_SLOT not in interrupt_frame:
                raise RuntimeError(STEER_UNFRAMED)
            if "interrupt_cancel_queued_v1" not in self._cli_capabilities:
                raise RuntimeError("escalation_unsupported_cli")
            handle = query_handle(self.client)
            if handle is None or buffered_frames(handle) is None:
                raise RuntimeError("escalation_unsupported_sdk")

            eligible = self._sweep_eligible()
            if held.origin == "system" and eligible != (message_id,):
                # TASK-1748: the sweep takes every queued command and marks it
                # started; a quiesce that then ends the turn would drop them.
                # Refuse before the interrupt, so nothing is swept.
                raise RuntimeError("escalation_other_queued")
            # They want it sent after all: an unanswered take-back no longer counts.
            head = held.joined_to or message_id
            self._forget_cancellation([head, *self._followers(head)])
            window = _SweepWindow(eligible=frozenset(eligible))
            self._sweep = window
            # The old turn's result must not end the send handler while the
            # interrupt is in flight. This is a one-shot attempt: a timeout may
            # mean the CLI processed the request without delivering its receipt.
            self._escalations[message_id] = "escalation_uncertain"
            self.steering_attempted = True
            # TASK-595: same idle-background rule as a now-steer; the override
            # is published before any write and undone on failure.
            prior_override = self._mark_steer_over_background(held.origin)
            idle_saved = self._release_idle_wait() if self._idle_background_wait() else None
            boundary_armed = idle_saved is None
            if boundary_armed:
                self._expected_interrupt_results += 1
            progress = _SweepProgress()
            replacement_attempted = False
            try:
                await self._sweep_queue(handle, eligible, progress, label=f"escalation clicked={message_id}")
                swept, swept_ids, survivors = progress.swept, progress.swept_ids, progress.survivors
                started = [uuid for uuid in swept if uuid in self._started_ever]
                if started:
                    # The receipt says these were still queued, but the ordered
                    # stream says they started: never replay or release them.
                    raise RuntimeError(f"escalation_started_in_sweep: {self._describe(started)}")
                if message_id not in swept_ids:
                    # A command that already started can have its content in
                    # the interrupted turn. Never replay it speculatively.
                    raise RuntimeError("escalation_not_cancelled")
                if held.origin == "system" and swept_ids != {message_id}:
                    # TASK-1748 (impl r1 B1): the CLI swept a command beyond the
                    # quiesce control (one the bridge doesn't hold, or a late
                    # arrival). Replaying only the control would silently drop
                    # it, so the escalation fails visibly instead of succeeding.
                    raise RuntimeError(
                        "escalation_other_cancelled: "
                        + self._describe(sorted(swept_ids - {message_id}))
                    )
                if survivors:
                    # A hosted CLI can retain in-flight sends. Do not add an
                    # identical turn while their delivery remains uncertain.
                    raise RuntimeError(
                        "escalation_survivors: "
                        + self._describe([str(uuid) for uuid in survivors])
                    )
                if self._completed.is_set():
                    raise RuntimeError("no_active_run")
                prompt = _user_content(
                    render_interrupt(interrupt_frame, [self._held[uuid].item for uuid in swept]),
                    [image for uuid in swept for image in self._held[uuid].images],
                )
                # Set before the write: ``client.query`` only awaits the
                # transport write, so once it is attempted the CLI may have the
                # text even if the await fails.
                replacement_attempted = True
                await asyncio.wait_for(
                    self.client.query(_query_prompt(prompt)), timeout=self._steer_timeout_s,
                )
                self._replayed.update(swept)
                self._escalations[message_id] = "escalated"
                self._escalated_pending.update(dict.fromkeys(swept))
                for uuid in swept:
                    self._publish(uuid, "started", proof=PROOF_REPLAYED)
                logger.info(
                    "escalation replayed: request=%s commands=%s",
                    self.request_id, self._describe(swept),
                )
                return "escalated"
            except BaseException as exc:
                self._rollback_steer_over_background(prior_override)
                # If no replacement was accepted, do not wait indefinitely for
                # one after consuming the aborted turn's ResultMessage.
                if boundary_armed:
                    self._expected_interrupt_results = max(0, self._expected_interrupt_results - 1)
                elif not progress.interrupted:
                    self._restore_idle_wait(idle_saved)
                if progress.interrupted:
                    self._settle_failed_sweep(
                        exc,
                        eligible=eligible,
                        swept=progress.swept,
                        receipt_valid=progress.receipt_valid,
                        barrier_done=progress.barrier_done,
                        replacement_attempted=replacement_attempted,
                    )
                    try:
                        await self._tear_down()
                    except BaseException:
                        pass
                raise
            finally:
                self._close_sweep(window)

    def _sweep_eligible(self) -> tuple[str, ...]:
        """Held commands a sweep may remove, frozen in send order."""
        return tuple(
            uuid for uuid in self._held
            if self._commands.get(uuid) in _UNSTARTED
            and uuid not in self._started_ever
            and uuid not in self._settled
            and uuid not in self._replayed
        )

    async def _sweep_queue(
        self, handle: Any, eligible: tuple[str, ...], progress: _SweepProgress, *, label: str,
    ) -> None:
        """Send ``interrupt(cancel_queued)``, validate its receipt, run the barrier.

        Call under ``_steer_lock`` with a :class:`_SweepWindow` open. ``progress``
        records how far it got, so the caller can settle a failure.
        """
        receipt = await asyncio.wait_for(
            send_control_request(
                handle, {"subtype": "interrupt", "cancel_queued": True},
                timeout=self._steer_timeout_s,
            ),
            timeout=self._steer_timeout_s,
        )
        progress.interrupted = True
        cancelled = receipt.get("cancelled") if isinstance(receipt, dict) else None
        survivors = receipt.get("still_queued") if isinstance(receipt, dict) else None
        if not isinstance(cancelled, list) or not isinstance(survivors, list):
            raise RuntimeError("escalation_missing_receipt")
        progress.receipt_valid = True
        progress.swept_ids = {
            uuid for command in cancelled for uuid in self._carriers.get(str(command), (str(command),))
        }
        progress.swept = [uuid for uuid in eligible if uuid in progress.swept_ids]
        progress.survivors = [str(uuid) for uuid in survivors]
        foreign = sorted(progress.swept_ids - set(self._held))
        logger.info(
            "sweep receipt: request=%s %s cancelled=%s still_queued=%s",
            self.request_id, label, self._describe(progress.swept), progress.survivors,
        )
        if foreign:
            logger.warning(
                "sweep removed commands the bridge does not hold: request=%s uuids=%s",
                self.request_id, foreign,
            )
        await self._await_frames(self._frames_taken + (buffered_frames(handle) or 0))
        # A take-back that got no receipt may have removed its messages before
        # the interrupt did. Its frame came first, so it is recorded by now: they
        # never ran, and go the way of the swept ones (TASK-5186).
        progress.swept_ids |= {
            uuid for uuid in eligible
            if self._carrier_of.get(uuid) in self._stuck and self._commands[uuid] == "cancelled"
        }
        # Nothing the user took back runs again, though that got no receipt.
        withdrawn = progress.swept_ids & (self._cancellations.keys() - self._started_ever)
        self._note_members(
            [uuid for uuid in eligible if uuid in withdrawn and self._commands[uuid] in _UNSTARTED], "cancelled", "",
        )
        progress.swept_ids -= withdrawn
        progress.swept = [uuid for uuid in eligible if uuid in progress.swept_ids]
        progress.barrier_done = True

    async def sweep_for_stop(self) -> list[str]:
        """Before Stop tears the run down, withdraw its queued user steers.

        Without this, teardown can only publish them ``uncertain``. Runs only
        when an unstarted user-origin steer is held and the CLI can sweep. It
        uses escalation's receipt and ordered frame barrier, and sends no
        replacement: a user steer the sweep proves never started is published
        ``cancelled`` with :data:`PROOF_STOP_SWEEP` (the app runs it as the
        next turn); other swept commands keep the ordinary sweep proof.
        Anything not proven stays for teardown's ``uncertain``. Never raises
        except on cancellation; returns the uuids published ``cancelled``.
        """
        async with self._steer_lock:
            if self._completed.is_set() or self._sweep is not None or self._finishing:
                return []
            eligible = self._sweep_eligible()
            if not any(self._held[uuid].users_own for uuid in eligible):
                return []
            if "interrupt_cancel_queued_v1" not in self._cli_capabilities:
                return []
            handle = query_handle(self.client)
            if handle is None or buffered_frames(handle) is None:
                return []
            window = _SweepWindow(eligible=frozenset(eligible))
            self._sweep = window
            self.steering_attempted = True
            # The interrupted turn's result must not finish the send before
            # Stop cancels it; the cancel follows this sweep.
            boundary_armed = not self._idle_background_wait()
            if boundary_armed:
                self._expected_interrupt_results += 1
            progress = _SweepProgress()
            failure: BaseException | None = None
            try:
                await self._sweep_queue(handle, eligible, progress, label="stop")
            except BaseException as exc:
                failure = exc
            finally:
                try:
                    if boundary_armed and not progress.interrupted:
                        self._expected_interrupt_results = max(0, self._expected_interrupt_results - 1)
                    settled: list[str] = []
                    if progress.interrupted:
                        settled = self._settle_failed_sweep(
                            failure or RuntimeError("stopped"),
                            eligible=eligible,
                            swept=progress.swept,
                            receipt_valid=progress.receipt_valid,
                            barrier_done=progress.barrier_done,
                            replacement_attempted=False,
                            stop=True,
                        )
                finally:
                    self._close_sweep(window)
            if isinstance(failure, asyncio.CancelledError) or (
                failure is not None and not isinstance(failure, Exception)
            ):
                raise failure
            return settled

    def _settle_failed_sweep(
        self,
        exc: BaseException,
        *,
        eligible: tuple[str, ...],
        swept: list[str],
        receipt_valid: bool,
        barrier_done: bool,
        replacement_attempted: bool,
        stop: bool = False,
    ) -> list[str]:
        """Publish the fate of commands a failed escalation may have swept.

        The run is torn down next, so anything the CLI swept will not run
        unless the replacement carried it. A command is released as provably
        cancelled only when all four hold: the barrier completed, the receipt
        is valid and lists it, it has no started evidence, and no replacement
        write was attempted. Anything else is ``uncertain``.
        """
        if replacement_attempted:
            targets, state, proof = swept, "uncertain", PROOF_REPLACEMENT_WRITE_UNCERTAIN
        elif not receipt_valid:
            targets, state, proof = list(eligible), "uncertain", PROOF_MISSING_RECEIPT
        elif not barrier_done:
            targets, state, proof = swept, "uncertain", PROOF_BARRIER_TIMEOUT
        elif any(uuid in self._started_ever for uuid in swept):
            targets, state, proof = swept, "uncertain", PROOF_STARTED_IN_SWEEP
        else:
            targets, state, proof = swept, "cancelled", PROOF_SWEEP_RECEIPT
        targets = [uuid for uuid in targets if uuid not in self._started_ever]
        log = logger.info if state == "cancelled" else logger.warning
        log(
            "%s after interrupt: request=%s error=%s %s=%s proof=%s",
            "stop sweep settled" if stop else "escalation failed", self.request_id, exc, state, self._describe(targets), proof,
        )
        if state == "cancelled":
            self._release_unrun(targets)
            return targets
        for uuid in targets:
            self._settled[uuid] = state
            self._publish(uuid, state, proof=proof)
        return []

    def _release_unrun(self, targets: list[str]) -> None:
        """Publish messages proven never to have started, so the app can run them again.

        A delivery's row goes back to the queue, and what the user typed is
        handed back for the next turn; joined ones run again as the message they
        became (TASK-4901).
        """
        typed = {uuid for uuid in targets if self._held[uuid].origin == "user"}
        for uuid in targets:
            self._settled[uuid] = "cancelled"
            held = self._held[uuid]
            published, extra = PROOF_SWEEP_RECEIPT, {}
            if uuid in typed and held.joined_to not in typed:
                published, extra = PROOF_STOP_SWEEP, {"joined_to": None}
                added = [u for u in targets if u in typed and self._held[u].joined_to == uuid]
                if added:
                    extra["readmit"] = _join_readmits([held.readmit, *(self._held[u].readmit for u in added)])
            self._publish(uuid, "cancelled", proof=published, **extra)

    def _close_sweep(self, window: _SweepWindow) -> None:
        """Publish the frames held during the escalation, in arrival order."""
        if self._sweep is window:
            self._sweep = None
        self._release_lost([uuid for uuid, state in window.buffered if state in _REJECTED])
        for uuid, state in window.buffered:
            self._publish_frame(uuid, state)

    async def _await_frames(self, target: int) -> None:
        """Wait until ``messages()`` has taken ``target`` frames (the barrier)."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._steer_timeout_s
        while self._frames_taken < target:
            self._frame_progress.clear()
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise RuntimeError("escalation_barrier_timeout")
            try:
                await asyncio.wait_for(self._frame_progress.wait(), timeout=remaining)
            except asyncio.TimeoutError as exc:
                raise RuntimeError("escalation_barrier_timeout") from exc

    def release_unstarted(self, outcome: Any = None) -> list[str]:
        """Publish ``uncertain`` for held commands a finished run never settled.

        Runs once the run's teardown has finished. Frames the SDK reader had
        already buffered are applied first (TASK-1344), so a command the CLI
        started is published started, not uncertain. A confirmed CLI exit does
        not prove a command never started (its frame may be unread), so this
        never publishes a rejection without the CLI's own frame.
        """
        self._reconcile_buffered_frames()
        released: list[str] = []
        for uuid in self._held:
            if (
                uuid in self._started_ever
                or uuid in self._settled
                or uuid in self._replayed
                or self._commands.get(uuid) not in _UNSTARTED
            ):
                continue
            self._settled[uuid] = "uncertain"
            released.append(uuid)
            self._publish(
                uuid, "uncertain", proof=PROOF_TEARDOWN,
                exited=getattr(outcome, "exited", None),
            )
        if released:
            logger.warning(
                "run ended with unsettled steers: request=%s uncertain=%s",
                self.request_id, self._describe(released),
            )
        return released

    def _reconcile_buffered_frames(self) -> None:
        """Apply the lifecycle frames the consumer never took, then drop the clone.

        Only ``command_lifecycle`` frames matter here: the run is over, so
        nothing else in the buffer would be rendered.
        """
        stream, self._teardown_frames = self._teardown_frames, None
        if stream is None:
            return
        applied = 0
        try:
            while True:
                try:
                    data = stream.receive_nowait()
                except (anyio.WouldBlock, anyio.EndOfStream, anyio.ClosedResourceError):
                    break
                if isinstance(data, dict) and data.get("type") == "command_lifecycle":
                    applied += 1
                    self.note_lifecycle(
                        str(data.get("command_uuid") or ""), str(data.get("state") or "")
                    )
        finally:
            stream.close()
        if applied:
            logger.info(
                "reconciled buffered lifecycle frames at teardown: request=%s frames=%d",
                self.request_id, applied,
            )

    def _refuse_new_command(self) -> None:
        """Refuse a new CLI write the run can no longer serve; call under the steer lock."""
        if self._completed.is_set():
            raise RuntimeError("no_active_run")
        if self._finishing:
            raise RuntimeError(STEER_RUN_FINISHING)

    def _finish(self, result: Any) -> Any:
        """Mark ``result`` as the run's terminal result and return it."""
        self._finishing = True
        return result

    def _injected_interrupt_boundary(self, result: Any, origin_kind: str) -> bool:
        """Recognize a CLI-interrupted background notification, not a stale completion.

        The installed CLI can interrupt an injected notification after a host
        query is queued. Its non-human error result is the now-steer's missing
        boundary; the subsequent human result must finish the replacement.
        Require the notification's system frame and a pending now-steer intent.
        With missing provenance or multiple interrupts the result is not
        attributable, so fail visibly rather than guess which one it consumed.
        """
        if getattr(result, "subtype", None) != "error_during_execution" or not self._pending_now_interrupts:
            return False
        if origin_kind != "task-notification":
            raise RuntimeError("unsupported_injected_interrupt_origin")
        if not self._injected_notification_active:
            raise RuntimeError("unattributed_injected_interrupt_boundary")
        if self._expected_interrupt_results != 1 or self._pending_now_interrupts != 1:
            raise RuntimeError("ambiguous_injected_interrupt_boundary")
        logger.info("Draining interrupted injected notification: request=%s", self.request_id)
        return True

    def _consume_expected_boundary(self) -> None:
        """Consume one expected interrupt boundary from a withheld result.

        A now-steer can arm while a result is withheld for a queued ``next``
        command; when the lifecycle frame releases that result as the boundary,
        the now-steer intent is spent with it. A now-steer intent can never
        outlive every expected boundary (TASK-1885).
        """
        self._expected_interrupt_results -= 1
        self._pending_now_interrupts = min(
            self._pending_now_interrupts, self._expected_interrupt_results
        )

    def note_lifecycle(self, command_uuid: str, state: str) -> None:
        """Record a CLI ``command_lifecycle`` frame for each message in the command."""
        if command_uuid in self._gone:
            return
        members = self._carriers.get(command_uuid)
        if members is None:
            logger.debug(
                "command_lifecycle for unknown uuid: request=%s uuid=%s state=%s",
                self.request_id, command_uuid, state,
            )
            return
        self._note_members(list(members), state, command_uuid)

    def _note_members(self, members: list[str], state: str, carrier: str) -> None:
        early = self._taking_back.get(carrier)
        if early is not None and state in _REJECTED:
            # The take-back's own frame, ahead of its receipt: these messages
            # are about to be written again. One the user cancelled is not.
            early.extend((uuid, state) for uuid in members if uuid not in self._cancellations)
            members = [uuid for uuid in members if uuid in self._cancellations]
        if state in _REJECTED and self._sweep is None:
            self._release_lost(members)
        for uuid in members:
            self._note_member(uuid, state)

    def _release_lost(self, uuids: list[str]) -> None:
        """Nobody has these messages, so the app runs them again: a take-back
        without a receipt worked after all, or the CLI refused the command they
        were written again in. One never admitted fails its own send instead."""
        lost = [
            uuid for uuid in uuids
            if uuid in self._admitted and uuid not in self._cancellations
            and (self._carrier_of[uuid] in self._stuck or self._carrier_of[uuid] != uuid)
            and uuid not in self._started_ever and uuid not in self._settled and uuid not in self._replayed
        ]
        self._release_unrun(lost)

    def _note_member(self, command_uuid: str, state: str) -> None:
        previous = self._commands[command_uuid]
        if previous == state:
            return
        self._commands[command_uuid] = state
        held = self._held.get(command_uuid)
        logger.info(
            "command_lifecycle: request=%s uuid=%s origin=%s %s->%s",
            self.request_id, command_uuid, held.origin if held else "?", previous, state,
        )
        if state in _STARTED:
            self._started_ever.add(command_uuid)
        window = self._sweep
        if window is not None and command_uuid in window.eligible:
            window.buffered.append((command_uuid, state))
        else:
            self._publish_frame(command_uuid, state)
        event = self._command_events.get(command_uuid)
        if event is not None and (state in _ACCEPTED or state in _REJECTED):
            event.set()

    def _publish_frame(self, command_uuid: str, state: str) -> None:
        """Publish one CLI lifecycle state unless the bridge already settled it."""
        if command_uuid in self._replayed or command_uuid in self._settled:
            return
        proof = None
        if state in _REJECTED and command_uuid not in self._started_ever:
            held = self._held.get(command_uuid)
            # TASK-3806: the CLI's frame can precede the cancel's own receipt.
            # A cancelled delivery must end there, never re-queue as "not run".
            # The CLI refusing or discarding it meanwhile is not the user's doing.
            by_user = (
                state == "cancelled" and command_uuid in self._cancellations
                and held is not None and held.origin == "bot"
            )
            proof = PROOF_USER_CANCEL if by_user else PROOF_CLI_TERMINAL
        self._publish(command_uuid, state, proof=proof)

    def _publish(self, command_uuid: str, state: str, *, proof: str | None = None, **extra: Any) -> None:
        if self.on_command_lifecycle is None:
            return
        held = self._held.get(command_uuid)
        payload: dict[str, Any] = {
            "message_id": command_uuid,
            "state": state,
            "origin": held.origin if held else None,
            "steer_rpc_id": held.steer_rpc_id if held else None,
            "run_request_id": self.request_id,
        }
        if proof is not None:
            payload["proof"] = proof
        if held is not None and held.joined_to:
            payload["joined_to"] = held.joined_to
        if proof == PROOF_STOP_SWEEP and held is not None and held.readmit:
            payload["readmit"] = held.readmit
        if state == "queued" and held is not None and held.users_own:
            # TASK-3806: every window draws the user's waiting message from
            # this event, however it was sent.
            payload["user_authored"] = True
            payload["can_escalate"] = "interrupt_cancel_queued_v1" in self._cli_capabilities
            payload["can_cancel"] = True
        payload.update(extra)
        try:
            self.on_command_lifecycle(payload)
        except Exception:
            logger.exception("Failed to publish steer lifecycle for %s", command_uuid)

    def _describe(self, uuids: list[str]) -> str:
        """``uuid(origin), …`` for logs and refusal details."""
        parts = []
        for uuid in uuids:
            held = self._held.get(uuid)
            parts.append(f"{uuid}({held.origin if held else 'unknown'})")
        return ", ".join(parts) or "none"

    def _terminal_ready(self, *, eof: bool = False) -> bool:
        """No accepted work may be cut off by a terminal result, any origin.

        At EOF no queued command can start; teardown settles those as uncertain.
        A started command still needs its completion, even at EOF.
        """
        return not any(state == "started" or (not eof and state in _UNSTARTED)
                       for state in self._commands.values())

    def note_task_frame(
        self, subtype: Any, task_id: Any, status: Any = None, description: Any = None,
    ) -> None:
        """Track CLI background tasks from ``task_started/updated/notification`` frames."""
        if not task_id:
            return
        task_id = str(task_id)
        if subtype == "task_started":
            self._active_tasks.add(task_id)
            self._task_descriptions[task_id] = str(description or "").strip()
        elif subtype == "task_notification" or (
            subtype == "task_updated" and status in _TERMINAL_TASK_STATUSES
        ):
            self._active_tasks.discard(task_id)
        if self._wait_reported:
            # A notification re-invokes the model; any other change only
            # alters what is being waited on.
            self._report_background_wait(subtype != "task_notification" and bool(self._active_tasks))

    def _report_background_wait(self, waiting: bool) -> None:
        """Publish the idle wait's start, change or end (display only)."""
        if not waiting and not self._wait_reported:
            return
        self._wait_reported = waiting
        if self.on_background_wait is None:
            return
        try:
            self.on_background_wait(
                [self._task_descriptions.get(task, "") for task in sorted(self._active_tasks)]
                if waiting else None
            )
        except Exception:
            logger.exception("Failed to publish background wait for %s", self.request_id)

    def _background_hold(self, result: Any, origin_kind: str | None) -> str:
        """Decide a result's fate under background tasks (TASK-595).

        Returns ``"pass"`` (existing handling), ``"hold"`` (withhold: tasks are
        still running and the CLI will re-invoke the model) or ``"own"`` (a
        task-notification turn of this run with nothing left in flight; it
        ends the run like a human result).
        """
        if not self.background_tasks or self._expected_interrupt_results > 0:
            return "pass"
        if origin_kind is None:
            if not self._active_tasks:
                return "pass"
            if self._steered_over_background:
                # A quiesce steered during the wait: its reply ends the turn.
                logger.info(
                    "Steered result ends background wait: request=%s tasks=%s",
                    self.request_id, sorted(self._active_tasks),
                )
                self._background_wait = False
                return "own"
        elif origin_kind != "task-notification" or not self._background_wait:
            # A notification result before this run waited on anything is
            # stale work from an earlier run; keep ignoring it.
            return "pass"
        if self._active_tasks:
            self._background_wait = True
            if self._background_since is None:
                self._background_since = asyncio.get_running_loop().time()
            logger.info(
                "Holding result for background tasks: request=%s tasks=%s",
                self.request_id, sorted(self._active_tasks),
            )
            self._report_background_wait(True)
            return "hold"
        self._background_wait = False
        return "own"

    def _background_pending(self) -> bool:
        return self.background_tasks and bool(self._active_tasks or self._background_result is not None)

    def _mark_steer_over_background(self, origin: str | None = "system") -> object:
        """Let the next result end the run if background work is pending.
        Return this attempt's intent so failure removes only its own override.

        Only a ``system`` steer (the ops quiesce) ends the wait. A user or bot
        message is answered inside the held turn, which keeps waiting so the
        background command is neither cut off nor killed by the next turn
        (TASK-2704)."""
        if self._background_steer_baseline is None:
            self._background_steer_baseline = self._steered_over_background
        intent = object()
        if origin == "system" and self._background_pending():
            self._background_steer_intents.add(intent)
            self._steered_over_background = True
        return intent

    def _rollback_steer_over_background(self, intent: object) -> None:
        """Remove a failed attempt without resurrecting another failed attempt."""
        self._background_steer_intents.discard(intent)
        self._steered_over_background = bool(
            self._background_steer_baseline or self._background_steer_intents
        )

    def _check_background_deadline(self) -> None:
        """Stop the wait once background work outlives the hard ceiling. Only a
        wait: a model that is running, or a message not answered yet, goes on
        under the ordinary rules and the next idle hold is checked again."""
        if (not self._idle_background_wait() or self._background_since is None
                or not self._terminal_ready()):
            return
        waited = asyncio.get_running_loop().time() - self._background_since
        if waited > self.background_wait_ceiling_s:
            raise BackgroundWaitTimeout(
                f"Background subagents still running after {self.background_wait_ceiling_s:.0f}s: "
                f"{', '.join(sorted(self._active_tasks)) or 'unknown'}"
            )

    def background_wait_remaining(self) -> float | None:
        """Seconds left on the hard bound while the run idly holds its result
        for live background tasks; None otherwise (TASK-2698).

        Only the idle hold counts: once a notification turn is live, the model
        is running again and the ordinary watchdog rules apply.
        """
        if (not self._idle_background_wait() or not self._active_tasks
                or self._background_since is None):
            return None
        now = asyncio.get_running_loop().time()
        if self._terminal_ready():
            self._unanswered_since = None
            return self.background_wait_max_s - (now - self._background_since)
        # An accepted message has yet to start its query: it gets its own
        # full wait, or the bound running out would cut it off.
        if self._unanswered_since is None:
            self._unanswered_since = now
        return self.background_wait_max_s - (now - self._unanswered_since)

    def _idle_background_wait(self) -> bool:
        """A parent result is held for background tasks and no notification
        turn is live: that query already ended, so an interrupt emits no
        result for it (TASK-595)."""
        return self._background_result is not None and not self._injected_notification_active

    def end_idle_background_wait(self) -> tuple[Any, list[str]] | None:
        """The wait ran out: the held answer, now the run's terminal result,
        and one description per command still running ("" when unnamed).
        None when no finished answer is held, the model is running again or
        an accepted message was never answered: then the silence is a real
        failure (TASK-5104)."""
        if not self._idle_background_wait() or not self._terminal_ready():
            return None
        running = [self._task_descriptions.get(task, "") for task in sorted(self._active_tasks)]
        return self._finish(self._take_background_result()), running

    def _release_idle_wait(self) -> tuple[Any, bool]:
        """Drop the idle wait's stale fallback; the replacement owns the next
        result. Returns what :meth:`_restore_idle_wait` needs on failure."""
        saved = (self._take_background_result(), self._background_wait)
        self._background_wait = False
        self._report_background_wait(False)
        logger.info(
            "Steer replaces idle background wait: request=%s tasks=%s",
            self.request_id, sorted(self._active_tasks),
        )
        return saved

    def _restore_idle_wait(self, saved: tuple[Any, bool]) -> None:
        # Nothing reached the CLI: the parent is still waiting as before.
        if self._background_result is None:
            self._background_result, self._background_wait = saved
            self._report_background_wait(bool(self._active_tasks))

    def _take_background_result(self) -> Any:
        result, self._background_result = self._background_result, None
        return result

    def _hold_result(self, result: Any) -> None:
        self._withheld_result = result
        self._withheld_started_commands = {
            cmd: self._held[cmd] for cmd in self._started_ever if cmd in self._held
        }

    def _take_held_result(self) -> Any:
        result, self._withheld_result = self._withheld_result, None
        self._withheld_started_commands = {}
        return result

    def _held_boundary_ready(self) -> bool:
        # A queued sibling can start before the interrupt lands. Preserve the
        # boundary until all accepted work settles, or that start invalidates
        # this candidate and its interrupted result consumes the boundary.
        return self._expected_interrupt_results > 0 and self._terminal_ready()

    async def messages(self) -> AsyncIterator[Any]:
        """Yield parsed SDK messages, handling ``next``-steer turn boundaries.

        Replaces ``client.receive_messages()`` for the single response consumer.
        Every ResultMessage it yields while no interrupt boundary is expected
        ends the run, so steering closes as it is yielded (TASK-1344).
        """
        from claude_agent_sdk import ResultMessage, UserMessage

        if self._mcp_monitor is None:
            self._mcp_monitor = McpReconnectMonitor(self.client)
            self._mcp_monitor.start()
        handle = query_handle(self.client)
        if handle is None:
            raise RuntimeError(
                "This bridge cannot read the installed claude-agent-sdk's messages; "
                "its startup log names what changed."
            )

        self.lifecycle_supported = True
        async for data in handle.receive_messages():
            # Counted before anything awaits: the escalation barrier relies on
            # a taken lifecycle frame having been recorded already.
            self._frames_taken += 1
            self._frame_progress.set()
            self._check_background_deadline()
            if self._idle_background_wait() and _starts_host_query(data):
                # The model runs again inside the held turn.
                self._injected_notification_active = True
                self._report_background_wait(False)
            if isinstance(data, dict) and data.get("type") == "system":
                if data.get("subtype") == "init":
                    capabilities = data.get("capabilities")
                    self._cli_capabilities = set(capabilities) if isinstance(capabilities, list) else set()
                elif data.get("subtype") == "task_notification":
                    self._injected_notification_active = True
                if data.get("subtype") in ("task_started", "task_updated", "task_notification"):
                    patch = data.get("patch")
                    self.note_task_frame(
                        data.get("subtype"), data.get("task_id"),
                        data.get("status") or (patch.get("status") if isinstance(patch, dict) else None),
                        data.get("description"),
                    )
            if isinstance(data, dict) and data.get("type") == "command_lifecycle":
                command = str(data.get("command_uuid") or "")
                state = str(data.get("state") or "")
                self.note_lifecycle(command, state)
                if state == "started":
                    # A message is being answered inside the held turn.
                    self._report_background_wait(False)
                if self._withheld_result is not None:
                    if state in _STARTED and any(
                        self._withheld_started_commands.get(uuid) is not self._held[uuid]
                        for uuid in self._carriers.get(command, ())
                    ):
                        # This answer predates a new follow-up. Its later result,
                        # not the old candidate, must finish the run. Invalidation
                        # is never evidence of an interrupt boundary.
                        self._take_held_result()
                    elif self._held_boundary_ready():
                        self._take_held_result()
                        self._consume_expected_boundary()
                    elif self._terminal_ready():
                        yield self._finish(self._take_held_result())
                continue
            msg = parse_frame(data)
            if msg is None:
                continue
            if isinstance(msg, ResultMessage):
                stale_kind = _nonhuman_result_origin(msg)
                fate = self._background_hold(msg, stale_kind)
                if fate == "hold":
                    self._background_result = msg
                    # Whatever query this result ends, none is live now. A
                    # command that finished mid-turn also set the flag, and
                    # no notification turn need follow it (TASK-5104).
                    self._injected_notification_active = False
                    continue
                if fate == "own":
                    self._background_result = None
                    if stale_kind == "task-notification":
                        self._injected_notification_active = False
                    stale_kind = None
                if stale_kind is not None:
                    boundary = self._injected_interrupt_boundary(msg, stale_kind)
                    if stale_kind == "task-notification":
                        self._injected_notification_active = False
                    if boundary:
                        self._take_held_result()
                        yield msg  # the response consumer drains this boundary
                    else:
                        logger.info(
                            "Ignoring injected SDK result: request=%s origin=%s",
                            self.request_id, stale_kind,
                        )
                    continue
            if isinstance(msg, UserMessage) and self._expected_interrupt_results > 0:
                _relabel_interrupted_tool_results(msg)
            if isinstance(msg, ResultMessage):
                # A new result supersedes any older candidate, including an
                # interrupt result that the consumer will drain exactly once.
                self._take_held_result()
                if self._expected_interrupt_results <= 0:
                    if not self._terminal_ready():
                        logger.info("Holding result for unfinished next-steers: request=%s", self.request_id)
                        self._hold_result(msg)
                        continue
                    msg = self._finish(msg)
            yield msg
        if self._withheld_result is not None:
            if self._held_boundary_ready():
                self._take_held_result()
                self._consume_expected_boundary()
            elif self._terminal_ready(eof=True):
                yield self._finish(self._take_held_result())
            else:
                self._take_held_result()
                raise RuntimeError("sdk_stream_ended_with_started_steers")
        elif self._background_result is not None:
            # The CLI ended before every background task reported. Finish on
            # the last result rather than leave the request without one.
            logger.warning(
                "SDK stream ended with background tasks in flight: request=%s tasks=%s",
                self.request_id, sorted(self._active_tasks),
            )
            yield self._finish(self._take_background_result())

    async def _steer_now(self, replacement_prompt: str, *, images: tuple = ()) -> None:
        """Interrupt current work and inject ``replacement_prompt`` into the run.

        ``interrupt()`` terminates the SDK's current task; ``query()`` starts a
        replacement task on the same session. The app-rendered prompt
        (``chat.steer.interrupt_replacement``) frames it as an interruption of
        unfinished work, so the run resumes by default.
        """
        async with self._steer_lock:
            self._refuse_new_command()

            self.steering_attempted = True
            # TASK-595: an idle background wait has no live query to emit an
            # interrupt result, so arm no boundary; the replacement owns the
            # next result. An active notification turn keeps normal accounting.
            idle_saved = self._release_idle_wait() if self._idle_background_wait() else None
            boundary_armed = idle_saved is None
            if boundary_armed:
                self._expected_interrupt_results += 1
                self._pending_now_interrupts += 1
            interrupted = False
            loop = asyncio.get_running_loop()
            deadline = loop.time() + self._steer_timeout_s
            interrupt_task = asyncio.create_task(self.client.interrupt())
            completed_task = asyncio.create_task(self._completed.wait())
            try:
                done, _pending = await asyncio.wait(
                    {interrupt_task, completed_task},
                    timeout=max(0.0, deadline - loop.time()),
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if completed_task in done:
                    raise RuntimeError("no_active_run")
                if interrupt_task not in done:
                    raise RuntimeError("steer_interrupt_timeout")
                await interrupt_task
                interrupted = True
                if self._completed.is_set():
                    raise RuntimeError("no_active_run")
                remaining_s = deadline - loop.time()
                if remaining_s <= 0:
                    raise RuntimeError("steer_interrupt_timeout")
                try:
                    await asyncio.wait_for(
                        self.client.query(_query_prompt(_user_content(replacement_prompt, images))),
                        timeout=remaining_s,
                    )
                except asyncio.TimeoutError as exc:
                    raise RuntimeError("steer_query_timeout") from exc
            except BaseException:
                # If the replacement query was not accepted, do not hide the
                # interrupted result as though a continuation were coming. Once
                # interrupt succeeded the old task is already dead, so tear down
                # the client rather than leaving _handle_send parked forever.
                if boundary_armed:
                    self._expected_interrupt_results = max(
                        0, self._expected_interrupt_results - 1
                    )
                    self._pending_now_interrupts = max(0, self._pending_now_interrupts - 1)
                elif not interrupted:
                    self._restore_idle_wait(idle_saved)
                if interrupted:
                    try:
                        await self._tear_down()
                    except BaseException:
                        pass
                raise
            finally:
                for task in (interrupt_task, completed_task):
                    if not task.done():
                        task.cancel()
                await asyncio.gather(
                    interrupt_task,
                    completed_task,
                    return_exceptions=True,
                )

    def mark_completed(self) -> None:
        """Signal that the response consumer reached the run's terminal edge.

        The consumer has stopped reading, so this is where the frames it never
        took start to matter: keep a reader on the SDK buffer for
        :meth:`release_unstarted`. A run torn down earlier has nothing left
        to clone.
        """
        self._completed.set()
        if self._mcp_monitor is not None:
            self._mcp_monitor.stop()
        if self._teardown_frames is None:
            handle = query_handle(self.client)
            if handle is not None:
                self._teardown_frames = clone_receive(handle)

    def consume_replaced_result(self, result_message: Any) -> bool:
        """Consume one terminal boundary superseded by a steering message.

        Normally the SDK labels it ``error_during_execution``. If the original
        request finishes in the narrow race between our counter increment and
        the interrupt control request, its success result is still the replaced
        boundary; the already-accepted correction owns the next result.
        """
        if self._expected_interrupt_results <= 0:
            for command_uuid in tuple(self._escalated_pending):
                self._publish(command_uuid, "completed", proof=PROOF_REPLAYED)
                del self._escalated_pending[command_uuid]
            return False
        self._expected_interrupt_results -= 1
        if self._pending_now_interrupts:
            self._pending_now_interrupts -= 1
        return True

    async def _tear_down(self) -> None:
        """End a run whose interrupted task can't continue.

        Goes through the run's one bounded ``RunTeardown`` (TASK-1232 S1): a
        direct ``disconnect()`` would null the transport, so the send's own
        teardown could no longer see the CLI pid or kill its descendants.
        Shielded, so a cancelled steer can't cut the teardown short.
        """
        if self.teardown is None:
            self.teardown = RunTeardown(self.client)
        await asyncio.shield(self.teardown.start())


def _relabel_interrupted_tool_results(msg: Any) -> None:
    """Replace the CLI's canned rejection text on steer-killed tool results."""
    for block in getattr(msg, "content", None) or []:
        content = getattr(block, "content", None)
        if getattr(block, "tool_use_id", None) is None:
            continue
        if isinstance(content, str) and content.startswith(_CLI_REJECTION_PREFIX):
            block.content = STEER_INTERRUPTED_TOOL_RESULT
            block.is_error = True
        elif isinstance(content, list) and any(
            isinstance(part, dict)
            and str(part.get("text", "")).startswith(_CLI_REJECTION_PREFIX)
            for part in content
        ):
            block.content = STEER_INTERRUPTED_TOOL_RESULT
            block.is_error = True
