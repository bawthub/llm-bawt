"""Read one proven post-injection assistant step; never replay accepted speech."""
from __future__ import annotations

import asyncio
import logging
from contextlib import aclosing
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from agent_bridge.steer_contract import PROOF_USER_CANCEL

from ..calls.progress import recorded_steps
from ..default_user import request_user_id
from ..delivery.steer_fence import USER_CANCELLED
from ..narrator.events import Event, StepEnded, StepStarted, StepWriting
from .delivery_reply import _same_user, resolve_delivery_reply
from ..statuses import DELIVERY_REPLY_PENDING, TURN_SUCCEEDED

logger = logging.getLogger(__name__)

VOICE_STEP_TIMEOUT_SECONDS = 60.0
# TASK-3027: a steered utterance waits for the absorbing turn's final reply;
# agent turns that take calls routinely run several minutes.
STEERED_REPLY_TIMEOUT_SECONDS = 900.0
MAX_STEP_UNITS = 65536
#: How often a waiting message looks at what the turn it will join is doing.
TURN_LOOK_SECONDS = 1.0


@dataclass(frozen=True)
class VoiceReply:
    text: str
    animation: str | None = None


# TASK-3027: speech steered into a running turn that was superseded by a later
# utterance, or whose turn outlived the deadline. Not a failure: stay quiet.
STEER_QUIET = VoiceReply("")


def spoken_elsewhere(reply: dict, user_message_id: str | None) -> bool:
    """Another spoken message shares this reply, and its call says it (TASK-5186).

    Final only once the reply is: until then the turn can still be handed back
    and each message get a reply of its own.
    """
    speaker = reply.get("voice_speaker_message_id")
    return bool(speaker) and speaker != user_message_id


def ended_by_user(reply: dict) -> bool:
    """The user cancelled the message or stopped its turn: nothing was lost."""
    return reply.get("stopped") is True or (
        reply.get("status") == "CANCELLED" and reply.get("error") == USER_CANCELLED)


@dataclass
class VoiceStep:
    """Fail-closed UTF-16 frontier for a single ordered consumption barrier."""

    binding: dict
    message_id: str
    bot_id: str
    user_id: str
    offset: int | None = None
    parts: list[str] = field(default_factory=list)
    units: int = 0
    on_text: Callable[[str], None] | None = None
    released: bool = False
    superseded: bool = False
    # TASK-3806: the user cancelled this message or stopped the turn, so ending
    # without text is never a failure. After a cancel (TASK-3911) the call keeps
    # speaking what the running turn writes from that point on.
    withdrawn: bool = False
    queued_later: set[str] = field(default_factory=set)

    def before(self, event: dict) -> tuple[int, str] | None:
        """Text of this turn from before the message joined it, and where it starts (TASK-4864)."""
        if (self.offset is not None or event.get("_type") != "text_delta"
                or (event.get("turn_id"), event.get("bot_id"), event.get("user_id"))
                != (self.binding["turn_id"], self.bot_id, self.user_id)):
            return None
        start, text = event.get("text_offset"), event.get("delta")
        return (start, text) if type(start) is int and start >= 0 and isinstance(text, str) else None

    def accept(self, event: dict) -> tuple[bool, str | None]:
        """Return (finished, text); None means no provable spoken answer."""
        if (event.get("turn_id") != self.binding["turn_id"]
                or event.get("bot_id") != self.bot_id or event.get("user_id") != self.user_id):
            return False, None
        kind = event.get("_type")
        if kind == "steer_lifecycle":
            exact = (event.get("message_id") == self.message_id
                     and event.get("run_request_id") == self.binding["run_request_id"]
                     and event.get("steer_rpc_id") == self.binding["steer_rpc_id"])
            if exact and event.get("state") == "started":
                position = event.get("text_offset")
                if type(position) is not int or position < 0:
                    return True, None
                if self.offset is None:
                    self.offset = position
                # Duplicate started must not reset the collected segment.
                return False, None
            if exact and event.get("proof") == PROOF_USER_CANCEL:
                self.withdrawn = True
                position = event.get("text_offset")
                if type(position) is not int or position < 0:
                    return True, None
                if self.offset is None:
                    self.offset = position
                return False, None
            if not exact and event.get("state") == "queued" and event.get("message_id"):
                self.queued_later.add(event["message_id"])
            if exact and event.get("state") in {"cancelled", "rejected", "uncertain"}:
                return True, None
            if self.offset is not None and event.get("state") == "started" and not exact:
                if self.withdrawn and event.get("message_id") not in self.queued_later:
                    # Spoken before the cancelled message, which ended its
                    # observer: nobody else is left to speak the reply.
                    return False, None
                self.superseded = True  # The later utterance speaks the reply.
                return True, None  # Another injection makes attribution ambiguous.
        boundary = ((kind == "tool_event" and event.get("event") == "tool_start"
                     and not event.get("parent_tool_use_id")) or kind == "turn_complete")
        if boundary and self.offset is not None:
            if event.get("text_offset") != self.offset:
                return True, None  # Lost tail delta, even if earlier text was valid.
            if kind == "turn_complete" and event.get("status") == "cancelled":
                self.withdrawn = True  # The user stopped the turn.
                return True, None
            if kind == "turn_complete" and event.get("status") not in TURN_SUCCEEDED:
                return True, None
            text = "".join(self.parts).strip()
            if kind == "tool_event" and not text:
                # TASK-2428/3027: a tool start is never the step's end. The
                # turn that absorbed this speech keeps working.
                return False, None
            return True, text or None
        if kind == "turn_complete":
            return True, None  # Finished without a consumption barrier.
        if kind != "text_delta" or self.offset is None:
            return False, None
        start, delta = event.get("text_offset"), event.get("delta")
        if type(start) is not int or start < 0 or not isinstance(delta, str) or start > self.offset:
            return True, None
        try:
            raw = delta.encode("utf-16-le")
            end = start + len(raw) // 2
            if end <= self.offset:
                return False, None
            tail = raw[(self.offset - start) * 2:].decode("utf-16-le")
        except UnicodeError:
            return True, None
        self.units += end - self.offset
        if self.units > MAX_STEP_UNITS:
            return True, None
        self.offset = end
        if self.on_text is None:
            self.parts.append(tail)
            return False, None
        # TASK-4659: speak it as it is written. The turn may stay open for
        # minutes after its last words (a background helper) with no further
        # tool start or end to release them.
        if not self.released:
            tail = tail.lstrip()
        if tail:
            self.on_text(tail)
            self.released = True
        return False, None


@dataclass
class FreshTurnText:
    """Contiguous UTF-16 frontier of one fresh turn's live text (TASK-2612).

    The turn's own text_delta events are released as they arrive so a call
    speaks each block while the agent keeps working. Any gap or malformed
    delta stops live release; the caller repairs from the persisted reply.
    """

    turn_id: str
    bot_id: str
    user_id: str
    offset: int = 0
    spoken: str = ""
    handed_off: bool = False

    def accept(self, event: dict) -> tuple[bool, str]:
        """Return (stop, new_text)."""
        if (event.get("turn_id") != self.turn_id
                or event.get("bot_id") != self.bot_id or event.get("user_id") != self.user_id):
            return False, ""
        kind = event.get("_type")
        if kind == "turn_complete":
            return True, ""
        if kind == "steer_lifecycle" and event.get("state") == "started":
            # TASK-3027: a later utterance joined this turn; its observer
            # speaks the rest, so this one must not speak it a second time.
            self.handed_off = True
            return True, ""
        if kind != "text_delta":
            return False, ""
        start, delta = event.get("text_offset"), event.get("delta")
        if type(start) is not int or start < 0 or not isinstance(delta, str) or start > self.offset:
            return True, ""
        try:
            raw = delta.encode("utf-16-le")
            end = start + len(raw) // 2
            if end <= self.offset:
                return False, ""
            tail = raw[(self.offset - start) * 2:].decode("utf-16-le")
        except UnicodeError:
            return True, ""
        if end > MAX_STEP_UNITS:
            return True, ""
        self.offset = end
        self.spoken += tail
        return False, tail


FRESH_DURABLE_CHECK_SECONDS = 1.0


def narrated_step(event: dict, *, turn_id: str, bot_id: str, user_id: str) -> Event | None:
    """The bot's own step in this turn as a Narrator hears of it (TASK-4751):
    from the moment the call is being written until it ended or failed."""
    if (event.get("_type") != "tool_event" or event.get("parent_tool_use_id") or not event.get("call_id")
            or (event.get("turn_id"), event.get("bot_id"), event.get("user_id")) != (turn_id, bot_id, user_id)):
        return None
    step = str(event["call_id"])
    if event.get("event") == "tool_end":
        return StepEnded(step, "failed" if event.get("is_error") else None)
    if event.get("event") == "tool_withdrawn":
        return StepEnded(step)
    if event.get("event") != "tool_start":
        return None
    given = event.get("arguments")
    kind = StepWriting if event.get("pending") else StepStarted
    return kind(step, str(event.get("tool_name") or "a tool"), given if isinstance(given, dict) else {})


async def _joined_silently(deliveries: Any, event: dict, own_message_id: str) -> bool:
    """Whether a message that no call speaks for just joined the turn (TASK-3865).

    Only a later call utterance has its own observer to speak the rest. After
    a typed message or another bot's, this one must keep speaking.
    """
    message_id = event.get("message_id")
    if (event.get("_type") != "steer_lifecycle" or event.get("state") != "started"
            or not message_id or message_id == own_message_id):
        return False
    try:
        return not await asyncio.to_thread(deliveries.is_call_message, message_id)
    except Exception:
        return False  # Unknown: stay quiet rather than risk speaking it twice.


async def _stream_fresh_turn(reader: Any, fresh: FreshTurnText, on_text: Callable[[str], None],
                             *, on_event: Callable[[dict, str], None], deadline: float,
                             still_running: Callable[[], Awaitable[bool]],
                             joined_silently: Callable[[dict], Awaitable[bool]]) -> None:
    """Release live text; stop when Redis ends it or the durable delivery settles.

    A missed terminal event must not hide a persisted reply, so the durable
    delivery is re-checked at least every FRESH_DURABLE_CHECK_SECONDS.
    """
    loop = asyncio.get_running_loop()
    next_check = loop.time() + FRESH_DURABLE_CHECK_SECONDS
    async with aclosing(reader.events(timeout_s=max(0, deadline - loop.time()))) as events:
        async for event in events:
            if loop.time() >= next_check or event is None:
                if not await still_running():
                    return
                next_check = loop.time() + FRESH_DURABLE_CHECK_SECONDS
            if event is None or await joined_silently(event):
                continue
            on_event(event, fresh.turn_id)
            stop, text = fresh.accept(event)
            if text:
                on_text(text)
            if stop:
                return


def _unspoken_remainder(text: str, spoken: str) -> str | None:
    """Text still owed after live release; None if the two disagree."""
    if not spoken:
        return text
    return text[len(spoken):] if text.startswith(spoken) else None


async def observe_voice_step(service: Any, request: Any, receipt: dict, reader: Any,
                             *, deadline: float,
                             on_text: Callable[[str], None] | None = None,
                             on_step: Callable[[Event], None] | None = None,
                             on_earlier: Callable[[int, str], None] | None = None) -> VoiceReply | None:
    """Wait for durable identity, then consume the cursor claimed BEFORE admission.

    ``on_earlier`` gets what the turn writes before these words join it, with its place.
    While they wait for a step to end, ``on_step`` hears the turn's steps from its record.
    Its text is not read there: only the join event says where the answer to them starts.

    Lifecycle may precede delivery settlement; Redis retains those events while
    the exact injected message/session is verified. No whole-turn reply fallback.
    Closing this observer never closes the shared Redis client or aborts a run.
    """
    if reader is None and receipt.get("busy") is True:
        return None
    loop = asyncio.get_running_loop()
    deliveries = service.dispatcher.store
    if not receipt.get("delivery_id"):
        return None
    bot = receipt.get("bot_id") or request.bot_id or service._default_bot
    user = await request_user_id(service.config, receipt.get("user_id"), request.user)

    async def joined_silently(event: dict) -> bool:
        return await _joined_silently(deliveries, event, receipt["user_message_id"])

    def on_event(event: dict, turn_id: str) -> None:
        if on_step and (step := narrated_step(event, turn_id=turn_id, bot_id=bot, user_id=user)):
            on_step(step)

    running: dict[str, bool] = {}  # steps of the turn these words join, and whether each still runs
    next_look = 0.0

    async def look_at_turn(turn_id: str, *, waiting: bool) -> None:
        """What the turn did before these words joined it (TASK-4747, TASK-4873)."""
        nonlocal next_look
        if on_step is None or waiting and loop.time() < next_look:
            return
        next_look = loop.time() + TURN_LOOK_SECONDS
        store = service._turn_log_store
        try:
            turn = await asyncio.to_thread(store.get_turn, turn_id) if waiting else None
            if waiting and (turn is None or turn.bot_id != bot or not _same_user(turn.user_id, user)):
                return
            steps = await asyncio.to_thread(recorded_steps, store.engine, turn_id)
        except Exception:  # noqa: BLE001 - the reply matters more than what is said meanwhile
            logger.warning("Turn %s could not be read", turn_id, exc_info=True)
            return
        for call_id, step in steps.items():
            if call_id not in running:
                running[call_id] = True
                on_step(StepStarted(call_id, step.tool, step.args))
        for call_id in [call_id for call_id, runs in running.items() if runs]:
            step = steps.get(call_id)
            if step is None or step.ended is not None:
                running[call_id] = False
                on_step(StepEnded(call_id, step.error if step else None))

    fresh: FreshTurnText | None = None
    step: VoiceStep | None = None
    elsewhere = False  # another message's call is to speak the reply
    try:
        async with asyncio.timeout_at(deadline):
            while True:
                resolved = await asyncio.to_thread(
                    resolve_delivery_reply, deliveries, service._turn_log_store, receipt["delivery_id"],
                    bot_id=bot, user_id=user, user_message_id=receipt["user_message_id"],
                    include_voice_binding=True,
                )
                if resolved is None:
                    return None
                binding = resolved.get("voice_binding")
                if binding and binding.get("run_request_id") and binding.get("steer_rpc_id"):
                    if reader is None:
                        return STEER_QUIET if ended_by_user(resolved) else None
                    break
                elsewhere = spoken_elsewhere(resolved, receipt["user_message_id"])
                if elsewhere and resolved.get("status") not in DELIVERY_REPLY_PENDING:
                    return STEER_QUIET
                if (not binding and resolved.get("status") == "DELIVERED"
                        and resolved.get("voice_direct_reply") is True):
                    # A verified fresh turn is the request's OWN answer. Route
                    # by durable delivery, not the advisory busy snapshot: an
                    # idle admission may become a steer before claim (or vice
                    # versa). Never return a steered target's whole response.
                    text = resolved.get("response_text") or ""
                    if fresh is not None:
                        text = _unspoken_remainder(text, fresh.spoken)
                        if text is None:
                            return None  # Never re-speak or splice a mismatched reply.
                    return VoiceReply(text, resolved.get("animation")) if text else None
                if ended_by_user(resolved):
                    return STEER_QUIET
                if resolved.get("status") not in DELIVERY_REPLY_PENDING:
                    return None
                if (not elsewhere and on_text is not None and reader is not None and not binding
                        # Handed back and started again, it can be another turn.
                        and (fresh is None or (not fresh.spoken and fresh.turn_id != resolved.get("turn_id")))
                        and resolved.get("voice_direct_reply") is True
                        and resolved.get("status") in {"DISPATCHING", "IN_FLIGHT"}
                        and isinstance(resolved.get("turn_id"), str) and resolved["turn_id"]):
                    # The request's own fresh turn is running: speak its text as
                    # it streams, then wait for the persisted reply's remainder.
                    fresh = FreshTurnText(resolved["turn_id"], bot, user)
                    async def still_running() -> bool:
                        current = await asyncio.to_thread(
                            resolve_delivery_reply, deliveries, service._turn_log_store,
                            receipt["delivery_id"], bot_id=bot, user_id=user,
                            user_message_id=receipt["user_message_id"], include_voice_binding=True,
                        )
                        return (bool(current) and current.get("status") in DELIVERY_REPLY_PENDING
                                and current.get("turn_id") == fresh.turn_id
                                and not spoken_elsewhere(current, receipt["user_message_id"]))

                    await _stream_fresh_turn(reader, fresh, on_text, on_event=on_event, deadline=deadline,
                                             still_running=still_running,
                                             joined_silently=joined_silently)
                    if fresh.handed_off:
                        return STEER_QUIET
                    continue
                if resolved.get("joining_turn_id"):
                    await look_at_turn(resolved["joining_turn_id"], waiting=True)
                await asyncio.sleep(min(0.25, max(0, deadline - loop.time())))
            await look_at_turn(binding["turn_id"], waiting=False)
            step = VoiceStep(binding, receipt["user_message_id"], bot, user, on_text=on_text,
                             withdrawn=ended_by_user(resolved))
            async with aclosing(reader.events(timeout_s=max(0, deadline - loop.time()))) as events:
                async for event in events:
                    if event is not None and not await joined_silently(event):
                        on_event(event, binding["turn_id"])
                        if on_earlier and (earlier := step.before(event)):
                            on_earlier(*earlier)
                        done, text = step.accept(event)
                        if done:
                            if text:
                                return VoiceReply(text)
                            return STEER_QUIET if step.superseded or step.withdrawn else None
            return STEER_QUIET  # Turn still running at the deadline.
    except TimeoutError:
        # Bound to a steered step whose turn is still running: not a failure.
        return STEER_QUIET if step is not None or elsewhere else None
    except Exception:
        # Database/reader failures are observation failures, not failed work.
        # CancelledError still propagates; never swallow call cancellation.
        logger.warning("Voice step observation failed (delivery %s, turn %s)",
                       receipt["delivery_id"], receipt.get("turn_id"), exc_info=True)
        return None
    return None
