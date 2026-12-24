"""Local model bridge: Redis command listener + local-inference text streamer.

Mirrors ``src/codex_bridge/bridge.py`` structurally, but with a key
simplification: local models do plain synchronous text generation.  There is
NO interactive-tool machinery here — no AskUserQuestion, no can_use_tool, no
tool_result handling.  Only two things are supported:

  * ``chat.send``  — stream generated text back as AgentEvents.
  * ``rpc.call`` method ``chat.abort`` — cooperatively cancel an active turn.

All CUDA work runs on the bridge's own single-worker ThreadPoolExecutor, which
serializes generation across sessions (one local model loaded at a time).  A
CUDA abort() therefore can only crash this process — never the main app.
"""

from __future__ import annotations

import asyncio
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from datetime import datetime, timezone

from agent_bridge.abort_rpc import answer_abort, cancel_request_handler
from agent_bridge.consumer_group import GroupReader
from agent_bridge.houses import gate_send
from agent_bridge.run_status import RUN_STATUS_METHOD, answer_run_status, queue_run_state
from agent_bridge.run_contract import TeardownReport
from agent_bridge.send_admission import RunOutcome, admit_send
from agent_bridge.events import AgentEvent, AgentEventKind, synthesize_event_id
from agent_bridge.publisher import COMMANDS_STREAM, RedisPublisher
from agent_bridge.session_queue import SessionQueue

from llm_bawt.models.message import Message
from llm_bawt.utils.config import Config

from .inference import LocalModelLoader

logger = logging.getLogger(__name__)

CONSUMER_GROUP = "local-model-bridge"
CONSUMER_NAME = "worker-0"


def _bot_slug_from_session_key(session_key: str) -> str:
    sk = (session_key or "").strip()
    if not sk:
        return ""
    return sk.split(":", 1)[0]


class ModelInUse(RuntimeError):
    """A send holds the local chat model, so it can't be unloaded now."""


class LocalModelBridge:
    """Reads chat.send commands from Redis, runs them through a locally loaded
    model, and publishes AgentEvent-formatted text deltas back to Redis."""

    DEFAULT_REQUEST_TIMEOUT = 1800
    SHUTDOWN_UNLOAD_WAIT = 10.0
    #: Free the GPU for voice and video once no send has used the model this long.
    IDLE_UNLOAD_AFTER = 600.0
    _idle_unload: asyncio.TimerHandle | None = None

    def __init__(
        self,
        publisher: RedisPublisher,
        *,
        backend_name: str = "local",
        app_api_url: str = "",
        request_timeout: float | None = None,
    ) -> None:
        self._publisher = publisher
        self._backend_name = backend_name
        self._app_api_url = app_api_url
        self._request_timeout = request_timeout or self.DEFAULT_REQUEST_TIMEOUT
        self._command_task: asyncio.Task | None = None
        self._redis = None
        self._session_queue = SessionQueue()
        self._config = Config()
        self._loader = LocalModelLoader(self._config, app_api_url)
        # Single worker so all CUDA / generation work is serialized — only one
        # local model is ever loaded, and only one generation runs at a time.
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="local-infer")
        # TASK-2278: held by a send from model load until its last worker job
        # stops, and by shutdown around its unload, so no load or unload runs
        # between a send's load and its generation.
        self._model_lock = asyncio.Lock()
        self._stop_task: asyncio.Future | None = None
        # request_id -> originating frontend user-message UUID (stamped on every
        # emitted event); cleared when the send finalizes.
        self._trigger_message_ids: dict[str, str] = {}
        # TASK-1233: request_id -> the send's latest inference-worker future.
        # Read and dropped by _exit_report when the send's done is published.
        self._run_workers: dict[str, asyncio.Future] = {}

    # ----- Public properties ----------------------------------------------

    @property
    def backend_name(self) -> str:
        return self._backend_name

    # ----- Lifecycle ------------------------------------------------------

    async def start(self) -> None:
        self._command_task = asyncio.create_task(self._command_listener())
        logger.info("LocalModelBridge started (backend=%s)", self._backend_name)

    async def stop(self) -> None:
        # Idempotent: the first call owns shutdown (and keeps the model lock);
        # later or concurrent calls wait for that same shutdown instead of
        # contending for the retained lock.
        if self._stop_task is None:
            self._stop_task = asyncio.ensure_future(self._stop_once())
        await asyncio.shield(self._stop_task)

    async def _stop_once(self) -> None:
        if self._command_task:
            self._command_task.cancel()
            try:
                await self._command_task
            except (asyncio.CancelledError, Exception):
                pass
        self._cancel_idle_unload()
        # Unload only once no send is between load and the end of generation;
        # a native token can't be interrupted, so wait briefly, then leave the
        # model to process exit rather than unload under a running generation.
        # The lock stays held so no queued send loads after this point.
        try:
            await asyncio.wait_for(self._model_lock.acquire(), self.SHUTDOWN_UNLOAD_WAIT)
        except asyncio.TimeoutError:
            logger.warning("Generation still running at stop; skipping model unload")
        else:
            try:
                await asyncio.get_running_loop().run_in_executor(
                    self._executor, self._loader.unload,
                )
            except Exception:
                logger.debug("loader.unload raised during stop", exc_info=True)
        self._executor.shutdown(wait=False, cancel_futures=True)
        self._publisher.close()
        logger.info("LocalModelBridge stopped")

    # ----- Model residency ------------------------------------------------

    def model_status(self) -> dict[str, Any]:
        """Which chat model holds GPU memory, and whether a send is using it."""
        return {"loaded": self._loader.current_alias, "in_use": self._model_lock.locked()}

    async def unload_model(self) -> bool:
        """Free the loaded chat model. True if there was one; ModelInUse while a send runs."""
        if self._model_lock.locked():
            raise ModelInUse("The local chat model is answering a message; try again when it finishes")
        async with self._model_lock:
            self._cancel_idle_unload()
            return await asyncio.get_running_loop().run_in_executor(
                self._executor, self._loader.unload,
            )

    def _cancel_idle_unload(self) -> None:
        if self._idle_unload is not None:
            self._idle_unload.cancel()
            self._idle_unload = None

    def _release_model(self) -> None:
        """End a send's hold on the model and start its idle countdown."""
        self._model_lock.release()
        self._cancel_idle_unload()
        self._idle_unload = asyncio.get_running_loop().call_later(
            self.IDLE_UNLOAD_AFTER, lambda: asyncio.ensure_future(self._unload_idle()),
        )

    async def _unload_idle(self) -> None:
        try:
            await self.unload_model()
        except ModelInUse:
            pass  # That send starts a new countdown when it ends.
        except Exception:
            logger.exception("Could not unload the idle local model")

    async def run_forever(self) -> None:
        await self.start()
        try:
            while True:
                await asyncio.sleep(3600)
        except asyncio.CancelledError:
            pass
        finally:
            await self.stop()

    # ----- Command listener -----------------------------------------------

    async def _command_listener(self) -> None:
        import redis.asyncio as aioredis

        conn_kwargs = self._publisher._redis.connection_pool.connection_kwargs
        host = conn_kwargs.get("host", "localhost")
        port = conn_kwargs.get("port", 6379)
        db = conn_kwargs.get("db", 0)
        # socket_timeout=None: redis-py 8.0 defaults to 5s, which races our
        # blocking XREADGROUP(block=5000) reads. Bound only the connect.
        # Reconnect from the publisher's original URL so auth, TLS and URL
        # options survive (TASK-2379); host/port/db is the URL-less fallback.
        redis_url = getattr(self._publisher, "redis_url", None)
        if redis_url:
            async_redis = aioredis.from_url(
                redis_url,
                decode_responses=True,
                socket_timeout=None,
                socket_connect_timeout=5,
            )
        else:
            async_redis = aioredis.Redis(
                host=host,
                port=port,
                db=db,
                decode_responses=True,
                socket_timeout=None,
                socket_connect_timeout=5,
            )
        await async_redis.ping()
        self._redis = async_redis

        # id="$" so a brand-new group skips historical commands (authored
        # before this bridge existed / targeting other backends).
        reader = GroupReader(
            async_redis, CONSUMER_GROUP, CONSUMER_NAME, [COMMANDS_STREAM], initial_id="$",
        )
        await reader.ensure()

        logger.info(
            "Command listener started on %s (group=%s)",
            COMMANDS_STREAM, CONSUMER_GROUP,
        )

        while True:
            try:
                results = await reader.read(count=1, block=5000)
                if not results:
                    continue

                for _stream, messages in results:
                    for msg_id, fields in messages:
                        action = fields.get("action", "")
                        backend = fields.get("backend", "")

                        if action == "chat.send" and backend != self._backend_name:
                            await async_redis.xack(COMMANDS_STREAM, CONSUMER_GROUP, msg_id)
                            continue
                        # RPCs that explicitly target a different backend are
                        # not ours. Legacy callers omit `backend`; for those we
                        # only act on methods we understand (chat.abort).
                        if action == "rpc.call" and backend and backend != self._backend_name:
                            await async_redis.xack(COMMANDS_STREAM, CONSUMER_GROUP, msg_id)
                            continue

                        if action == "chat.send":
                            if not await gate_send(
                                None, fields, msg_id, async_redis,
                                group=CONSUMER_GROUP, publisher=self._publisher,
                            ):
                                continue
                            asyncio.create_task(
                                self._handle_send(fields, msg_id, async_redis)
                            )
                        elif action == "rpc.call":
                            asyncio.create_task(
                                self._handle_rpc(fields, msg_id, async_redis)
                            )
                        else:
                            await async_redis.xack(COMMANDS_STREAM, CONSUMER_GROUP, msg_id)

            except asyncio.CancelledError:
                await async_redis.aclose()
                raise
            except Exception:
                logger.exception("Command listener error")
                await asyncio.sleep(2)

    # ----- chat.send handler ----------------------------------------------

    async def _handle_send(self, fields: dict, msg_id: str, async_redis) -> None:
        # TASK-1232 P2: registered at receipt, before any await.
        request_id = fields.get("request_id", "")
        await admit_send(
            self._session_queue, fields.get("session_key", ""), request_id,
            msg_id, async_redis, consumer_group=CONSUMER_GROUP, publisher=self._publisher,
            run=lambda: self._run_send(fields, msg_id, async_redis),
            exit_probe=lambda outcome: self._exit_report(request_id, outcome),
        )

    def _exit_report(self, request_id: str, outcome: RunOutcome) -> TeardownReport:
        """TASK-1233 ``teardown``: exited once the send's inference worker finished.

        Native generation can't be interrupted mid-token, so a cancelled send
        may leave its worker running; that is ``exited=False``.
        """
        worker = self._run_workers.pop(request_id, None)
        if not outcome.reached_running or worker is None:
            return outcome.default_report()
        return TeardownReport(exited=worker.done())

    async def _run_send(self, fields: dict, msg_id: str, async_redis) -> None:
        request_id = fields.get("request_id", "")
        session_key = fields.get("session_key", "")
        message = fields.get("message", "")
        system_prompt = fields.get("system_prompt") or None
        model_alias = fields.get("model") or ""
        trigger_message_id = (fields.get("trigger_message_id") or "").strip() or None

        if not request_id or not message:
            logger.warning("Invalid send command: missing request_id or message")
            if request_id:
                self._publish_event(
                    request_id, session_key, 1,
                    kind=AgentEventKind.ERROR,
                    text="Local model bridge: the message arrived empty.",
                )
            await async_redis.xack(COMMANDS_STREAM, CONSUMER_GROUP, msg_id)
            return

        if not model_alias:
            logger.warning("Invalid send command: missing model alias")
            self._publish_event(
                request_id, session_key, 1,
                kind=AgentEventKind.ERROR,
                text="Local model bridge: no model alias supplied.",
            )
            await async_redis.xack(COMMANDS_STREAM, CONSUMER_GROUP, msg_id)
            return

        if trigger_message_id:
            self._trigger_message_ids[request_id] = trigger_message_id

        finalized = False

        async def finalize() -> None:
            nonlocal finalized
            if finalized:
                return
            finalized = True
            self._trigger_message_ids.pop(request_id, None)
            await async_redis.xack(COMMANDS_STREAM, CONSUMER_GROUP, msg_id)

        async with self._session_queue.active(
            session_key, request_id=request_id, on_cancel=finalize,
        ):
            logger.info(
                "Handling send: request_id=%s session=%s model=%s system_prompt=%s msg=%d chars",
                request_id, session_key, model_alias,
                f"{len(system_prompt)} chars" if system_prompt else "none",
                len(message),
            )

            # Fresh cooperative-cancel event for this turn.
            cancel_event = (
                self._session_queue.cancel_event(session_key) if session_key else None
            )
            seq = 0
            text_parts: list[str] = []
            loop = asyncio.get_running_loop()
            stop_generation = Event()
            worker = None
            deadline = loop.time() + self._request_timeout
            holds_model = False

            try:
                # Load and generation are separate worker jobs, so another
                # session's load could otherwise run between them and unload
                # this model. Hold the model from load until the worker stops.
                await self._model_lock.acquire()
                holds_model = True
                # Load (or switch to) the requested model on the inference
                # worker thread so VRAM allocation doesn't block the event loop.
                worker = loop.run_in_executor(
                    self._executor,
                    self._loader.get_client,
                    model_alias,
                )
                self._run_workers[request_id] = worker
                client = await asyncio.shield(worker)
                # A slow load can consume the whole budget; never start
                # generation once the deadline has already passed.
                if loop.time() >= deadline:
                    raise TimeoutError(
                        f"model load exceeded {self._request_timeout:g}s request timeout"
                    )

                messages = self._build_messages(
                    system_prompt,
                    json.loads(fields.get("history") or "[]"),
                    message,
                    images=(
                        json.loads(fields.get("attachments") or "[]")
                        if client.model_definition.get("image_input") is True else []
                    ),
                )

                # Drain the synchronous generator on the inference worker,
                # bridging chunks back to the event loop via a thread-safe
                # queue so we can publish deltas and check cancellation.
                chunk_queue: asyncio.Queue = asyncio.Queue()
                _SENTINEL = object()

                def _produce() -> None:
                    stream = None
                    try:
                        # Check the stop flag before every advance, so a stop
                        # set earlier never pulls (or starts) another token.
                        if stop_generation.is_set():
                            return
                        stream = iter(client.stream_raw(messages))
                        while not stop_generation.is_set():
                            try:
                                chunk = next(stream)
                            except StopIteration:
                                break
                            loop.call_soon_threadsafe(chunk_queue.put_nowait, chunk)
                    except Exception as exc:  # noqa: BLE001 — forwarded below
                        loop.call_soon_threadsafe(
                            chunk_queue.put_nowait, ("__error__", exc)
                        )
                    finally:
                        close = getattr(stream, "close", None)
                        if close is not None:
                            try:
                                close()
                            except Exception:  # noqa: BLE001
                                logger.debug("stream close failed", exc_info=True)
                        loop.call_soon_threadsafe(chunk_queue.put_nowait, _SENTINEL)

                worker = loop.run_in_executor(self._executor, _produce)
                self._run_workers[request_id] = worker

                aborted = False
                while True:
                    # Cooperative deadline: a native token or model load cannot
                    # be interrupted, so this fires at chunk boundaries; the
                    # error path below holds the session until the worker stops.
                    remaining = deadline - loop.time()
                    try:
                        if remaining <= 0:
                            raise asyncio.TimeoutError
                        item = await asyncio.wait_for(chunk_queue.get(), remaining)
                    except asyncio.TimeoutError:
                        raise TimeoutError(
                            f"generation exceeded {self._request_timeout:g}s request timeout"
                        ) from None
                    if item is _SENTINEL:
                        break
                    if isinstance(item, tuple) and len(item) == 2 and item[0] == "__error__":
                        raise item[1]
                    # Stop the worker at its next token boundary.
                    if cancel_event is not None and cancel_event.is_set():
                        aborted = True
                        stop_generation.set()
                        logger.info(
                            "chat.abort honored mid-stream: session=%s request_id=%s",
                            session_key, request_id,
                        )
                        break
                    if not item:
                        continue
                    seq += 1
                    text_parts.append(str(item))
                    self._publish_event(
                        request_id, session_key, seq,
                        kind=AgentEventKind.ASSISTANT_DELTA,
                        text=str(item),
                        model=model_alias,
                    )

                # Wait for the producer to finish so the worker is free for the
                # next turn (it cannot be cancelled mid-token).
                try:
                    await asyncio.shield(worker)
                except Exception:
                    logger.debug("producer task raised after drain", exc_info=True)

                full_text = "".join(text_parts)
                seq += 1
                if not aborted:
                    self._publish_event(
                        request_id, session_key, seq,
                        kind=AgentEventKind.ASSISTANT_DONE,
                        text=full_text,
                        model=model_alias,
                    )
                if aborted:
                    logger.info(
                        "Send aborted: request_id=%s session=%s (%d chars streamed)",
                        request_id, session_key, len(full_text),
                    )

            except asyncio.CancelledError:
                logger.info(
                    "Send cancelled: request_id=%s session=%s", request_id, session_key,
                )
                stop_generation.set()
                # Cancellation cannot interrupt native model loading/a token.
                # Retain the lock until the worker stops, not merely until the
                # asyncio wrapper is cancelled. Repeated aborts are idempotent.
                if worker is not None:
                    try:
                        await asyncio.shield(worker)
                    except Exception:
                        logger.debug("worker failed during abort", exc_info=True)
                raise
            except Exception as e:
                logger.exception("Local model send failed: %s", e)
                # As on cancel: hold the session until the worker stops, so
                # the next send doesn't queue behind a still-running token.
                stop_generation.set()
                if worker is not None:
                    await asyncio.gather(asyncio.shield(worker), return_exceptions=True)
                self._publish_event(
                    request_id, session_key, seq + 1,
                    kind=AgentEventKind.ERROR,
                    text=f"Local model error: {e}",
                    model=model_alias,
                )
            finally:
                # Every path above has waited for the worker to stop.
                if holds_model:
                    self._release_model()
                await finalize()

    @staticmethod
    def _build_messages(
        system_prompt: str | None, history: list[dict], message: str, *, images: list[dict],
    ) -> list[Message]:
        """The whole conversation: a local model remembers nothing between turns.

        Many chat templates reject a conversation that opens with the assistant
        or repeats a role, so an opening reply is dropped and neighbours merge.
        """
        turns: list[Message] = []
        for row in [*history, {"role": "user", "content": message}]:
            role, content = row["role"], row["content"]
            if turns and turns[-1].role == role:
                turns[-1].content += f"\n\n{content}"
            elif turns or role == "user":
                turns.append(Message(role=role, content=content))
        turns[-1].content_parts = [
            {"type": "image_url",
             "image_url": {"url": f"data:{image['mimeType']};base64,{image['content']}"}}
            for image in images if image.get("content") and not image.get("save_only")
        ] or None
        return ([Message(role="system", content=system_prompt)] if system_prompt else []) + turns

    # ----- rpc.call handler -----------------------------------------------

    async def _handle_rpc(self, fields: dict, msg_id: str, async_redis) -> None:
        request_id = fields.get("request_id", "")
        method = fields.get("method", "")
        params_raw = fields.get("params", "{}")
        try:
            params = json.loads(params_raw) if isinstance(params_raw, str) else params_raw
        except (json.JSONDecodeError, TypeError):
            params = {}
        if not isinstance(params, dict):
            params = {}

        try:
            if method == "chat.abort":
                self._publisher.publish_rpc_result(
                    request_id,
                    await answer_abort(self._backend_name, params,
                                       cancel_request_handler(self._session_queue)),
                )
            elif (
                method == RUN_STATUS_METHOD
                and (fields.get("backend") or "").strip() == self._backend_name
            ):
                # Answered only when addressed to us: see agent_bridge.run_status.
                self._publisher.publish_rpc_result(
                    request_id,
                    answer_run_status(
                        self._backend_name, params,
                        lambda sk, rid: queue_run_state(self._session_queue, sk, rid),
                    ),
                )
            else:
                # Not a method this bridge handles — only ack legacy/no-backend
                # calls so we don't swallow another bridge's RPC.
                if (fields.get("backend") or "").strip() == self._backend_name:
                    self._publisher.publish_rpc_result(
                        request_id, {"ok": False, "error": f"unknown method: {method}"},
                    )
        except Exception as e:
            logger.warning("RPC %s failed: %s", method, e)
            self._publisher.publish_rpc_result(
                request_id, {"ok": False, "error": str(e)},
            )
        finally:
            await async_redis.xack(COMMANDS_STREAM, CONSUMER_GROUP, msg_id)

    # ----- event publish helper -------------------------------------------

    def _publish_event(
        self,
        request_id: str,
        session_key: str,
        seq: int,
        *,
        kind: AgentEventKind,
        text: str | None = None,
        model: str | None = None,
        token_usage: dict | None = None,
    ) -> None:
        event_id = synthesize_event_id(
            session_key, kind.value,
            {"text": text, "seq": seq},
            seq,
        )
        event = AgentEvent(
            event_id=event_id,
            session_key=session_key,
            run_id=request_id,
            kind=kind,
            origin="system",
            text=text,
            model=model,
            seq=seq,
            timestamp=datetime.now(timezone.utc),
            raw={},
            token_usage=token_usage,
            provider=self._backend_name,
            trigger_message_id=self._trigger_message_ids.get(request_id),
        )
        self._publisher.publish_run_event(request_id, event)
