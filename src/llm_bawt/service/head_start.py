"""TASK-5203: on a call, ask the model before the caller's turn is surely over.

While the caller pauses, the call sends the words it expects to send. A chat
bot's prompt is built from them as its turn would build it, and the model's
answer is held here. If the turn comes and asks the model the very same thing,
it gets that answer, already under way. If not (the caller went on talking, or
anything else in the prompt changed) the answer is dropped.

A head start leaves no trace: no message, turn, event or memory is written, and
a tool the model asks for runs only in the real turn.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Callable, Iterator, NoReturn

from ..bot_types import is_chat_bot
from .chat_message_text import message_content_text
from .chat_reply_stream import apply_request, ask_model, chat_reply_stream
from .logging import get_service_logger
from .turn_stream_context import TurnProgress

if TYPE_CHECKING:
    from .background_service import BackgroundService
    from .schemas import ChatCompletionRequest

log = get_service_logger(__name__)

# An answer no turn has taken by now is dropped. The longest pause that ends a
# turn is 5 seconds, and cleaning up the words can add a few more.
KEEP_SECONDS = 15.0

# An agent's session would keep what it was asked, and a model loaded in this
# process answers one request at a time.
NO_HEAD_START = ("agent_backend", "claude-code", "gguf", "vllm", "llamacpp")


class _Asked(BaseException):
    """The model has answered. Nothing after that belongs to a head start, tools
    least of all. Not an Exception, so nothing on the way mistakes it for one."""


def request_key(call: Callable, messages: list, kwargs: dict) -> str:
    """What a request would send, as one value to compare."""
    sent = [call.__name__, str(getattr(getattr(call, "__self__", None), "model_alias", "")), kwargs]
    sent += [[m.to_api_format(), m.tool_error, m.reasoning_fields] for m in messages]
    return hashlib.sha256(json.dumps(sent, sort_keys=True, default=str).encode()).hexdigest()


class HeadStart:
    """One early request to the model and what has come back so far."""

    def __init__(self) -> None:
        self._changed = threading.Condition()
        self._key: str | None = None
        self._items: list[tuple[str, Any]] = []
        self._done = False
        self._error: Exception | None = None
        self.stopped = threading.Event()
        self._taken = False
        self._settled = threading.Event()
        self._asked_at = self._answered_at = 0.0

    # The practice run's side.

    #: The tool loop reads this from a turn's usage.
    requests = 0

    def record(self, response: Any) -> None:
        """Stands in for the turn's usage counter; the turn that takes this counts it."""
        self._put("usage", response)

    def _put(self, kind: str, value: Any) -> None:
        with self._changed:
            self._items.append((kind, value))
            self._changed.notify_all()

    def ask(self, call: Callable, messages: list, **kwargs: Any) -> NoReturn:
        from ..clients.usage_hook import last_finish_reason

        with self._changed:
            self._key = request_key(call, messages, kwargs)
        self._asked_at = time.monotonic()
        try:
            if not self.stopped.is_set():
                stream = call(messages, **kwargs)
                try:
                    for item in stream:
                        if self.stopped.is_set():
                            break
                        self._answered_at = self._answered_at or time.monotonic()
                        self._put("item", item)
                finally:
                    close = getattr(stream, "close", None)
                    if close is not None:
                        close()
                self._put("finish", last_finish_reason.get())
        except Exception as error:  # noqa: BLE001 - the turn that takes this raises it
            self._error = error
        raise _Asked

    def finish(self) -> list[Any]:
        """Wait to be taken. Returns the usage nobody will count if that never happens."""
        with self._changed:
            self._done = True
            self._changed.notify_all()
        self._settled.wait(KEEP_SECONDS)
        with self._changed:
            if self._taken:
                return []
            self.stopped.set()
            return [value for kind, value in self._items if kind == "usage"]

    # The real turn's side.

    def drop(self) -> None:
        with self._changed:
            self.stopped.set()
        self._settled.set()

    def take(self, key: str) -> bool:
        """Whether this is the answer to ``key``; if so it is the caller's now."""
        with self._changed:
            if self._key != key or self.stopped.is_set() or (self._error and not self._items):
                return False
            self._taken = True
        self._settled.set()
        return True

    def answer(self, client: Any, ask_again: Callable[[], Iterator]) -> Iterator:
        """The model's answer, from its start and then as it comes."""
        from ..clients.usage_hook import last_finish_reason, report_usage

        taken_at = time.monotonic()
        log.info("Head start used: the model was asked %.2fs ago, and answered %s",
                 taken_at - self._asked_at,
                 f"{taken_at - self._answered_at:.2f}s ago" if self._answered_at else "not yet")
        at, shown = 0, False
        try:
            while True:
                with self._changed:
                    self._changed.wait_for(lambda: len(self._items) > at or self._done)
                    if len(self._items) <= at:
                        break
                    kind, value = self._items[at]
                at += 1
                if kind == "usage":
                    report_usage(client, value)
                elif kind == "finish":
                    if value is not None:
                        last_finish_reason.set(value)
                else:
                    shown = True
                    yield value
            if self._error is not None:
                if shown:
                    raise self._error
                yield from ask_again()
        finally:
            self.stopped.set()


class HeadStarts:
    """The newest head start of each bot and person, until their next turn."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._heads: dict[tuple[str, str], HeadStart] = {}

    def begin(self, service: BackgroundService, request: ChatCompletionRequest,
              *, bot_id: str, user_id: str) -> bool:
        """Ask the model for its reply to ``request`` now. False when this bot gets none.

        Chat bots only: an agent's session would keep what it was asked.
        """
        from ..bots import BotManager

        if not is_chat_bot(BotManager(service.config).get_bot(bot_id)):
            return False
        # A turn about to start would stop the reply being written, and then
        # builds its prompt from what was saved of that one.
        if service.is_replying(bot_id):
            return False
        text = next((message_content_text(m.content) for m in reversed(request.messages) if m.role == "user"), "")
        if not text:
            return False
        head = HeadStart()
        self._put((bot_id, user_id), head)
        threading.Thread(
            target=self._run, args=(head, service, request, bot_id, user_id, text),
            name="head-start", daemon=True,
        ).start()
        return True

    def drop(self, bot_id: str, user_id: str) -> None:
        """The caller went on talking, or hung up."""
        self._put((bot_id, user_id), None)

    def asker(self, bot_id: str, user_id: str) -> Callable:
        """For one turn's requests to the model: the first may have a head start."""
        with self._lock:
            waiting = self._heads.pop((bot_id, user_id), None)

        def ask(call: Callable, messages: list, **kwargs: Any) -> Iterator:
            nonlocal waiting
            head, waiting = waiting, None
            if head is not None:
                if head.take(request_key(call, messages, kwargs)):
                    return head.answer(
                        getattr(call, "__self__", None), lambda: call(messages, **kwargs))
                head.drop()
                log.info("Head start not used: the turn asked the model something else")
            return ask_model(call, messages, **kwargs)

        return ask

    def _put(self, key: tuple[str, str], head: HeadStart | None) -> None:
        with self._lock:
            old = self._heads.pop(key, None)
            if head is not None:
                self._heads[key] = head
        if old is not None:
            old.drop()

    def _run(self, head: HeadStart, service: BackgroundService, request: ChatCompletionRequest,
             bot_id: str, user_id: str, text: str) -> None:
        from ..clients.direct_usage import usage_counted_by

        unpaid: list[Any] = []
        llm_bawt = None
        try:
            model, _ = service._resolve_request_model(request.model, bot_id, not request.augment_memory)
            llm_bawt = service._get_llm_bawt(model, bot_id, user_id, not request.augment_memory)
            if llm_bawt.client.model_definition.get("type") in NO_HEAD_START:
                return
            with usage_counted_by(llm_bawt.client, head):
                self._practice(head, llm_bawt, request, bot_id, text)
        except _Asked:
            unpaid = head.finish()
        except Exception as error:  # noqa: BLE001 - the turn itself reports what is wrong
            log.warning("Head start for %s failed: %s", bot_id, type(error).__name__)
        finally:
            head.drop()
            with self._lock:
                if self._heads.get((bot_id, user_id)) is head:
                    del self._heads[(bot_id, user_id)]
        if unpaid:
            self._charge(llm_bawt.client.model_definition, unpaid)

    @staticmethod
    def _practice(head: HeadStart, llm_bawt: Any, request: ChatCompletionRequest, bot_id: str, text: str) -> None:
        """Build the turn's prompt as ``TurnStreamWorker`` does, and ask."""
        from ..core.base import warm_mcp_catalog
        from ..task_turn_context import mint_mcp_turn_identity

        turn_id = f"turn-{uuid.uuid4().hex}"
        message_id = request.user_message_id or str(uuid.uuid4())
        apply_request(llm_bawt, request)
        llm_bawt._session_override_seeds = False
        capability = mint_mcp_turn_identity(llm_bawt, turn_id=turn_id, trigger_message_id=message_id)
        warm_mcp_catalog(llm_bawt, capability)
        messages = llm_bawt.prepare_messages_for_query(text, practice=True)
        if request.voice_input and request.own_narrator:
            from ..calls.live_voice import with_narrator_checkpoint

            messages = with_narrator_checkpoint(messages, request, bot_id=bot_id)
        ctx = SimpleNamespace(
            llm_bawt=llm_bawt, progress=TurnProgress(), cancel_event=head.stopped,
            turn_log_id=turn_id, trigger_message_id=message_id, mcp_turn_capability=capability,
        )
        for _ in chat_reply_stream(ctx, messages, ask=head.ask):
            pass

    @staticmethod
    def _charge(model_definition: dict, responses: list[Any]) -> None:
        """An answer that was finished and dropped was still paid for.

        One stopped halfway was too, but no provider says how much."""
        from .usage.background_spend import BackgroundSpendRecorder

        try:
            record = BackgroundSpendRecorder(model_definition)
            for response in responses:
                record(response)
        except Exception:  # noqa: BLE001
            log.warning("Spend of an unused head start was not recorded", exc_info=True)


head_starts = HeadStarts()
