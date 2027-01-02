"""LLM client shell for agent backends (e.g. Claude Code, Codex).

This wraps an :class:`AgentBackend` as a standard :class:`LLMClient` so that
the entire pipeline (history, memory, extraction, summarization, tool-call
SSE events) flows through the normal ``ServiceLLMBawt`` path.

The model alias for these virtual models is the backend name itself
(e.g. ``claude-code``).  A synthetic model definition with
``type: "agent_backend"`` is injected into ``config.defined_models`` at
service startup for each bot that declares ``agent_backend``.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Iterator, List

from ..utils.config import Config
from ..models.message import Message
from ..shared.reasoning_effort import AGENT_EFFORTS
from .base import LLMClient
from .usage_hook import last_finish_reason

logger = logging.getLogger(__name__)


def _attachments_from_content_parts(
    content_parts: list[dict[str, Any]] | None,
) -> list[dict[str, str]]:
    """Convert a :class:`Message`'s multimodal ``content_parts`` into the
    agent-backend ``attachments`` contract.

    ``content_parts`` are OpenAI image_url parts
    (``{"type": "image_url", "image_url": {"url": "data:<mime>;base64,<b64>"}}``,
    produced by ``prepare_messages_for_query``); the agent bridge wants
    ``{"mimeType": <mime>, "content": <naked-b64>}``.  Keeping this conversion
    here lets ``Message.content_parts`` be the single source of truth for
    images on the agent path — non-image parts and malformed / non-base64
    data URLs are skipped.
    """
    out: list[dict[str, str]] = []
    for part in content_parts or []:
        if not isinstance(part, dict) or part.get("type") != "image_url":
            continue
        url = (part.get("image_url") or {}).get("url", "")
        if not isinstance(url, str) or not url.startswith("data:"):
            continue
        try:
            header, payload = url.split(",", 1)
            mime = header.split(":", 1)[1].split(";", 1)[0]
        except (IndexError, ValueError):
            continue
        if payload:
            out.append({"mimeType": mime, "content": payload})
    return out


def _turn_input(messages: List[Message], attachments: list | None) -> tuple[str, list]:
    """The prompt and attachments of the last user message, for both query paths.

    The caller's resolved ``attachments`` win. Without them they are derived
    from the message's ``content_parts``, which come from the same list, so an
    image can't vanish because a caller didn't pass it separately.
    """
    message = next((m for m in reversed(messages) if m.role == "user"), None)
    if message is None:
        return "", list(attachments or [])
    if isinstance(message.content, list):
        prompt = "".join(
            p.get("text", "") for p in message.content
            if isinstance(p, dict) and p.get("type") == "text"
        )
    else:
        prompt = message.content or ""
    found = list(attachments or []) or _attachments_from_content_parts(message.content_parts)
    if not prompt and found:
        # TASK-3368: an attachment-only turn still dispatches; the bridge
        # appends the file list. Outbound only, history is unchanged.
        prompt = "[The user sent attachments without text.]"
    return prompt, found


class AgentBackendClient(LLMClient):
    """LLMClient that delegates to an external agent backend.

    ``query()`` runs the backend's ``chat()`` coroutine synchronously
    (via ``asyncio.run`` or the running loop's executor) and returns the
    text response.  Structured metadata — tool calls, model info, usage —
    is stashed in ``last_result`` for the caller to inspect after the
    query completes.
    """

    #: Thinking levels the bot's model accepts, set with the bot's config.
    reasoning_efforts: tuple[str, ...] = AGENT_EFFORTS

    def __init__(
        self,
        backend_name: str,
        config: Config,
        bot_config: dict[str, Any] | None = None,
        model_definition: dict | None = None,
    ):
        model_definition = model_definition or {
            "type": "agent_backend",
            "backend": backend_name,
        }
        super().__init__(
            model=backend_name,
            config=config,
            model_definition=model_definition,
        )
        self._backend_name = backend_name
        self._bot_config: dict[str, Any] = bot_config or {}
        self._backend = self._load_backend(backend_name)

        # Populated after each query()
        self.last_result: Any | None = None

    # ------------------------------------------------------------------
    # LLMClient interface
    # ------------------------------------------------------------------

    def query(
        self,
        messages: List[Message],
        plaintext_output: bool = False,
        **kwargs: Any,
    ) -> str:
        """Send the last user message to the agent backend."""
        prompt, attachments = _turn_input(messages, kwargs.pop("attachments", None))
        if not prompt:
            logger.warning("AgentBackendClient.query() called with no user message")
            return ""

        # TASK-501: non-streaming seed history to push to the bridge (mirrors
        # stream_raw's inject_messages). Threaded into the config _chat_full
        # hands the backend.
        inject_messages = kwargs.pop("inject_messages", None)
        # TASK-252: request-local per-thread SDK binding (explicit-thread turn).
        thread_binding = kwargs.pop("thread_binding", None)
        bridge_request_id = kwargs.pop("bridge_request_id", None)
        # TASK-1015: same request-local identity the streaming path threads.
        # Without turn_execution the bridge request id was never persisted, so
        # Stop/steer on a non-stream turn could not target it.
        request_local = {
            key: value
            for key, value in {
                "turn_execution": kwargs.pop("turn_execution", None),
                "task_turn_capability": kwargs.pop("task_turn_capability", None),
                "bridge_reset_action": kwargs.pop("bridge_reset_action", None),
            }.items()
            if value is not None
        }
        # TASK-1321: carry the turn's system prompt exactly as stream_raw does;
        # without it a non-stream turn ran on whatever the harness held.
        request_local.update(self._system_prompt_config(
            messages, kwargs.pop("system_prompt_pin", None),
        ))
        request_local.update(self._history_config(messages))
        if attachments:
            request_local["attachments"] = attachments

        # Run the async backend call synchronously.
        # If there's already a running loop we schedule via run_in_executor.
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            import concurrent.futures

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                result = pool.submit(
                    asyncio.run,
                    self._chat_full(
                        prompt,
                        inject_messages,
                        thread_binding,
                        bridge_request_id,
                        request_local,
                    ),
                ).result()
        else:
            result = asyncio.run(
                self._chat_full(
                    prompt,
                    inject_messages,
                    thread_binding,
                    bridge_request_id,
                    request_local,
                )
            )

        self.last_result = result
        return result.text if hasattr(result, "text") else str(result)

    def _system_prompt_config(self, messages: List[Message], system_prompt_pin: Any) -> dict[str, Any]:
        """Bridge config for the turn's system messages, shared by stream and non-stream.

        With a session pin (TASK-1318) the system message already holds the
        pinned bytes; the backend sends them verbatim instead of re-composing.
        """
        config: dict[str, Any] = {}
        system_parts = [
            msg.content if isinstance(msg.content, str) else ""
            for msg in messages if msg.role == "system"
        ]
        if system_parts:
            config["system_prompt"] = "\n\n".join(p for p in system_parts if p)
        if system_prompt_pin is not None:
            config["system_prompt_pinned"] = True
            delivery = self._backend.system_prompt_delivery(system_prompt_pin.is_boundary)
            if delivery:
                config["system_prompt_delivery"] = delivery
        return config

    @property
    def harness_keeps_history(self) -> bool:
        """Whether the backend remembers earlier turns itself."""
        return getattr(self._backend, "keeps_history", True)

    def _history_config(self, messages: List[Message]) -> dict[str, Any]:
        """The messages before this turn's, for a backend that keeps no history."""
        if self.harness_keeps_history:
            return {}
        last = next((i for i in range(len(messages) - 1, -1, -1) if messages[i].role == "user"), 0)
        return {"history": [
            {"role": m.role, "content": m.content or ""}
            for m in messages[:last] if m.role in ("user", "assistant")
        ]}

    def compose_system_prompt(self, system_prompt: str) -> str:
        """The complete prompt the backend would send for this render (TASK-1318)."""
        return self._backend.compose_system_prompt(system_prompt, dict(self._bot_config))

    def stream_raw(self, messages: List[Message], **kwargs: Any) -> Iterator[str | dict[str, Any]]:
        """Stream from backend when supported; fallback to one-shot query."""
        prompt, attachments = _turn_input(messages, kwargs.pop("attachments", None))
        if not prompt:
            logger.warning("AgentBackendClient.stream_raw() called with no user message")
            return
        # Frontend-supplied user-message UUID (or "local-user-*" placeholder).
        # Bridges stamp this on every emitted tool event so the frontend can
        # bucket tool activity under the originating user message without
        # relying on the brittle turn_id / activeStreamMessageId fallback chain.
        trigger_message_id: str | None = kwargs.pop("trigger_message_id", None)

        # TASK-501: history the app pre-assembled for a fresh SDK session
        # (seed). Merged into config so the bridge receives it in the Redis
        # command and seeds WITHOUT calling back to /v1/history/context-seed.
        inject_messages = kwargs.pop("inject_messages", None)
        # TASK-252: request-local per-thread SDK binding (explicit-thread
        # turn). Merged into the per-call config COPY below — never written to
        # the shared _bot_config, so concurrent turns cannot cross-bind.
        thread_binding = kwargs.pop("thread_binding", None)
        # TASK-701: opaque trusted current-turn capability. Request-local only;
        # never persist it on shared bot config or expose its identifiers.
        task_turn_capability = kwargs.pop("task_turn_capability", None)
        bridge_request_id = kwargs.pop("bridge_request_id", None)
        inactivity_timeout_s = kwargs.pop("inactivity_timeout_s", None)
        bridge_reset_action = kwargs.pop("bridge_reset_action", None)
        # TASK-1318: the session-pinned prompt decision. Its bytes are already
        # the system message; the backend must send them verbatim.
        system_prompt_pin = kwargs.pop("system_prompt_pin", None)
        # TASK-1309: the skill manifest pinned with that prompt (request-local).
        skill_selection = kwargs.pop("skill_selection", None)
        # TASK-1691: skills whose bodies that prompt carries, for the harness hooks.
        injected_skills = kwargs.pop("injected_skills", None)
        # TASK-1750: a reset's skill facts, for the bridge's /new acknowledgement.
        reset_skills = kwargs.pop("reset_skills", None)

        # Extract system prompt from messages for backends that support it
        # (e.g. claude-code bridge). Merge into config so the backend can
        # pass it through in the Redis command.
        config = self._with_turn_settings(
            dict(self._bot_config), spoken_in_call=bool(kwargs.pop("spoken_in_call", False)),
        )
        config["ordered_steer_events"] = bool(kwargs.pop("ordered_steer_events", False))
        config["local_answer_only"] = kwargs.pop("local_answer_only", False) is True
        config.update(self._system_prompt_config(messages, system_prompt_pin))
        config.update(self._history_config(messages))
        if inject_messages is not None:
            config["inject_messages"] = inject_messages
        if thread_binding:
            config.update(thread_binding)
        if task_turn_capability:
            config["task_turn_capability"] = task_turn_capability
        if bridge_request_id:
            config["request_id"] = bridge_request_id
        if inactivity_timeout_s:
            config["timeout_seconds"] = inactivity_timeout_s
        if bridge_reset_action:
            config["bridge_reset_action"] = bridge_reset_action
            if reset_skills is not None:
                config["reset_skills"] = reset_skills
        if skill_selection is not None:
            config["skill_selection"] = skill_selection
        if injected_skills:
            config["injected_skills"] = list(injected_skills)

        execution = kwargs.pop("turn_execution", None)
        if execution is not None:
            config["turn_execution"] = execution

        if hasattr(self._backend, "stream_raw"):
            backend_kwargs: dict[str, Any] = {"attachments": attachments}
            # Only forward trigger_message_id to backends that accept it
            # (AgentBridgeBackend subclasses do; custom backends may not).
            try:
                import inspect
                sig = inspect.signature(self._backend.stream_raw)
                if "trigger_message_id" in sig.parameters:
                    backend_kwargs["trigger_message_id"] = trigger_message_id
            except (TypeError, ValueError):
                # Builtins / C-extensions may not have a signature; pass it
                # anyway and let the backend ignore unknown kwargs if it can.
                backend_kwargs["trigger_message_id"] = trigger_message_id
            try:
                for item in self._backend.stream_raw(prompt, config, **backend_kwargs):
                    yield item
            finally:
                # Interrupted/error streams still finalize a structured backend
                # result with usage-so-far. Preserve it even when iteration raises
                # before the normal post-loop assignment (TASK-304).
                result = None
                if hasattr(self._backend, "get_last_stream_result"):
                    self.last_result = result = self._backend.get_last_stream_result()
                # Always set, so a utility call made during the turn can't answer for it.
                last_finish_reason.set((getattr(result, "raw", None) or {}).get("finish_reason"))
            return

        response = self.query(messages, plaintext_output=True, **kwargs)
        if response:
            yield response

    # effective_context_window / effective_max_tokens: intentionally NOT
    # overridden (TASK-609). The old flat 128_000 / 16_384 constants were a
    # third, model-blind budget authority; all bots are agent bots, so the
    # chat-turn path always hit them. The base LLMClient properties now delegate
    # to config.get_model_context_window / get_model_max_tokens (catalog-driven),
    # giving agent clients the correct per-model window/capability too.

    # ------------------------------------------------------------------
    # Tool call helpers (used by background_service streaming path)
    # ------------------------------------------------------------------

    def get_tool_calls(self) -> list[dict[str, Any]]:
        """Return tool calls from the last query as dicts for SSE broadcast.

        Each dict has ``name``, ``arguments``, and ``display_name``.
        """
        result = self.last_result
        if result is None:
            return []

        tool_calls = getattr(result, "tool_calls", [])
        return [
            {
                "name": tc.name,
                "display_name": getattr(tc, "display_name", tc.name),
                "arguments": tc.arguments,
                "result": getattr(tc, "result", None),
            }
            for tc in tool_calls
        ]

    def get_token_usage(self) -> dict[str, Any] | None:
        """Return normalized usage from the last structured backend result."""
        result = self.last_result
        usage = getattr(result, "usage", None) if result is not None else None
        return dict(usage) if isinstance(usage, dict) and usage else None

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _with_turn_settings(
        self, config: dict[str, Any], *, spoken_in_call: bool = False,
    ) -> dict[str, Any]:
        """Apply per-turn runtime settings to this turn's private config.

        Read from the DB every turn (a fresh resolver, so no cache) so a change
        lands on the next turn without a restart.
        """
        from ..runtime_settings import RuntimeSettingsResolver

        bot_id = str(config.get("bot_id") or "").strip() or None
        settings = RuntimeSettingsResolver(self.config, bot_id=bot_id)
        config = {**config, "timeout_seconds": int(settings.resolve("timeout_seconds"))}
        if getattr(self, "_backend_name", None) != "claude-code":
            return config
        from agent_bridge.prompt_cache import normalize_prompt_cache_ttl

        from ..agent_backends.call_effort import effort_in_call

        raw_ttl = settings.resolve("prompt_cache_ttl")
        ttl = normalize_prompt_cache_ttl(raw_ttl)
        if raw_ttl not in (None, "") and ttl is None:
            logger.warning("Ignoring invalid prompt_cache_ttl for bot %s", bot_id)
        if spoken_in_call:
            config = {**config, "effort": effort_in_call(
                config.get("effort"),
                settings.resolve("call_max_effort"),
                config.get("access_path"),
                self.reasoning_efforts,
            )}
        return {
            **config,
            "question_answer_wait_seconds": int(settings.resolve("question_answer_wait_seconds")),
            "prompt_cache_ttl": ttl,
        }

    async def _chat_full(
        self,
        prompt: str,
        inject_messages: list | None = None,
        thread_binding: dict | None = None,
        bridge_request_id: str | None = None,
        request_local: dict | None = None,
    ) -> Any:
        """Call the backend's ``chat_full`` (or fall back to ``chat``)."""
        # TASK-501: merge the seed into the config the backend forwards to the
        # bridge (chat_full delegates to stream_raw, which reads
        # config["inject_messages"]). Copy so we never mutate shared _bot_config.
        # TASK-252: thread_binding rides the same copy — request-local, never
        # written to the shared _bot_config.
        config = self._bot_config
        if (
            inject_messages is not None
            or thread_binding
            or bridge_request_id
            or request_local
        ):
            config = {**self._bot_config, **(request_local or {})}
            if inject_messages is not None:
                config["inject_messages"] = inject_messages
            if thread_binding:
                config.update(thread_binding)
            if bridge_request_id:
                config["request_id"] = bridge_request_id
        config = self._with_turn_settings(config)
        if hasattr(self._backend, "chat_full"):
            return await self._backend.chat_full(prompt, config)
        # Fallback for backends that only implement chat()
        text = await self._backend.chat(prompt, config)
        # Wrap in a minimal result-like object
        from types import SimpleNamespace

        return SimpleNamespace(text=text, tool_calls=[], model="", duration_ms=0)

    @staticmethod
    def _load_backend(name: str):
        """Load the agent backend by name."""
        from ..agent_backends import get_backend

        backend = get_backend(name)
        if backend is None:
            raise ValueError(f"Agent backend '{name}' not found")
        return backend
