"""Base LLM client class.

Simple abstract base for OpenAI-compatible API clients.
"""

from __future__ import annotations

from ..shared.rich_safe import SafeConsole as Console  # never raises (TASK-2434)
from ..shared.rich_safe import escape
from rich.markdown import Markdown
from rich.panel import Panel
from rich.align import Align
import copy
import logging
import time
from contextlib import contextmanager
from typing import Any, Callable, Iterator, List

import httpx
from ..models.message import Message
from ..utils.config import Config
from ..utils.provider_errors import ProviderError
from ..utils.streaming import render_streaming_response

logger = logging.getLogger(__name__)

#: Retries for one provider request (TASK-3483). The OpenAI and Anthropic
#: SDKs retry 408/409/429/5xx (Anthropic's 529 overloaded included) with
#: exponential backoff that honors Retry-After; the SDK default of 2 gave up
#: within a couple of seconds of a rate limit. A stream is retried only
#: before its first byte. Bounded calls (maintenance jobs) keep max_retries=0.
PROVIDER_MAX_RETRIES = 6


def api_error_text(error: Exception) -> str:
    """SDK error text that keeps the HTTP status and the provider's reason.

    A non-JSON gateway reply's SDK message is just its body, without the status.
    """
    text = str(error)
    # TASK-2339: openai 3 keeps the body in the message only for an
    # ``{"error": {"message": ...}}`` reply; a plain-text or other JSON body
    # (gateways, our proxy's {"detail": ...}) leaves just "Error code: N".
    # Keep that reason in the text, as openai 2 did.
    body = getattr(error, "body", None)
    if body not in (None, "", {}, []):
        piece = body if isinstance(body, str) else repr(body)
        message = body.get("message") if isinstance(body, dict) else None
        if piece not in text and not (isinstance(message, str) and message and message in text):
            text = f"{text} - {piece}"
    status = getattr(error, "status_code", None)
    if isinstance(status, int) and not text.startswith("Error code:"):
        return f"Error code: {status} - {text}"
    return text


@contextmanager
def provider_call(provider: str, expected: type[Exception] = Exception) -> Iterator[None]:
    """Raise any failure of the wrapped call as one :class:`ProviderError`.

    The caller reports it. An exception that isn't ``expected`` (the SDK's own
    error type) is a fault on our side, so its traceback is logged here too:
    some, like ``AssertionError``, have an empty message (TASK-2339).
    """
    try:
        yield
    except ProviderError:
        raise
    except expected as error:
        raise ProviderError(
            f"{provider} Error - {api_error_text(error)}",
            status_code=getattr(error, "status_code", None),
            response=getattr(error, "response", None),
        ) from error
    except Exception as error:
        detail = f"{type(error).__name__}: {error}"
        logger.error("Unexpected error during %s request: %s", provider, detail, exc_info=True)
        raise ProviderError(f"Unexpected error - {detail}") from error


class LLMClient:
    """Base class for LLM clients."""

    def __init__(self, model: str, config: Config, model_definition: dict | None = None):
        self.model = model
        self.config = config
        self.model_definition: dict = model_definition or {}
        self.bot_name: str | None = None  # Set by LLMBawt after initialization
        self.model_alias: str | None = None  # Set by LLMBawt after initialization
        force_term = not self.config.PLAIN_OUTPUT
        self.console = Console(force_terminal=force_term)

    # Models whose provider rejected temperature/top_p this process (TASK-3448),
    # so later turns skip the failed first call.
    _sampling_rejected_models: set[str] = set()

    @staticmethod
    def _is_sampling_param_rejection(msg: str) -> bool:
        """A provider 400 saying temperature/top_p aren't allowed for this model."""
        if "temperature" not in msg and "top_p" not in msg:
            return False
        return any(phrase in msg for phrase in (
            "unsupported", "not supported", "does not support", "not allowed",
            "controlled by", "omit it", "only the default", "only supports",
        ))

    def _model_supports_temperature_top_p(self) -> bool:
        """Check if the model supports temperature and top_p parameters."""
        if self.model in self._sampling_rejected_models:
            return False
        unsupported_patterns = (
            "-chat-latest",
            "-search-preview",
            "-audio-preview",
        )
        unsupported_prefixes = ("o1", "o3", "o4")
        
        for pattern in unsupported_patterns:
            if pattern in self.model:
                return False
        if self.model.startswith(unsupported_prefixes):
            return False
        return True

    def _with_accepted_sampling(self, create: Callable[[dict], Any], payload: dict) -> Any:
        """``create(payload)``, once more without temperature/top_p if the model rejects them."""
        try:
            return create(payload)
        except Exception as error:
            if not {"temperature", "top_p"} & payload.keys() or not self._is_sampling_param_rejection(
                    api_error_text(error).lower()):  # TASK-2339: openai 3 drops some bodies from str()
                raise
        logger.info("%s rejects temperature/top_p; retrying without them", self.model)
        self._sampling_rejected_models.add(self.model)
        return create({k: v for k, v in payload.items() if k not in ("temperature", "top_p")})

    # Set once this endpoint refused a JSON schema and then answered without it.
    _schema_rejected = False

    def _with_accepted_schema(
        self, create: Callable[[dict, float], Any], payload: dict, field: str, timeout_seconds: float,
    ) -> Any:
        """``create(payload, seconds)``, once more without the schema in ``field`` if the request
        is refused, in what is left of ``timeout_seconds``.

        Providers word that refusal in many ways, so any 400 or 422 counts; one
        with another cause fails the retry too and is raised from there.
        """
        if field not in payload:
            return create(payload, timeout_seconds)
        deadline = time.monotonic() + timeout_seconds
        try:
            return create(payload, timeout_seconds)
        except Exception as error:
            left = deadline - time.monotonic()
            if getattr(error, "status_code", None) not in (400, 422) or left <= 0:
                raise
        result = create({k: v for k, v in payload.items() if k != field}, left)
        logger.info("%s rejects a JSON schema; no longer sending one", self.model)
        self._schema_rejected = True
        return result

    @staticmethod
    def _as_int(value: Any, default: int) -> int:
        try:
            return int(value)
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _as_float(value: Any, default: float) -> float:
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    def begin_turn_usage(self) -> None:
        """Start one app-owned direct turn, never reset inside its tool loop."""
        from .direct_usage import begin_direct_turn_usage

        begin_direct_turn_usage(self)

    def get_token_usage(self) -> dict | None:
        from .direct_usage import current_direct_turn_usage

        usage = current_direct_turn_usage(self)
        return usage.snapshot() if usage is not None else None

    @property
    def effective_max_tokens(self) -> int:
        """Model output CAPABILITY for API-request parameterization.

        TASK-609: delegates to the single catalog-driven authority
        (``config.get_model_max_tokens``). No env read, no type guessing —
        the catalog per-model ``max_tokens`` -> global ``max_output_tokens``.
        This is the output cap sent to the model, NOT the budget subtraction
        (that is ``config.resolve_context_budget``'s reserve).
        """
        return self.config.get_model_max_tokens(self.model_alias)

    @property
    def effective_context_window(self) -> int:
        """Context ceiling for this client's model, for engine sizing / display.

        TASK-609: delegates to the single catalog-driven authority
        (``config.get_model_context_window``). No type allow-list, no
        LLAMA_CPP_N_CTX fallback — catalog per-model window -> global
        ``model_context_window_default``.
        """
        return self.config.get_model_context_window(self.model_alias)

    def _format_panel_title(self, style: str = "green", is_service: bool = False) -> str:
        """Format the panel title as 'bot_name [model] (service)'."""
        display_name = self.bot_name or self.model
        # Use \[ to escape opening bracket so Rich doesn't interpret [model] as markup
        # Use dim style for model and service parts to emphasize bot name
        model_part = f" [dim]\\[{self.model_alias}][/dim]" if self.model_alias else ""
        service_part = " [dim](service)[/dim]" if is_service else ""
        return f"[bold {style}]{display_name}[/bold {style}]{model_part}{service_part}"

    def query(self, messages: List[Message], plaintext_output: bool = False, **kwargs: Any) -> str:
        """Query the LLM with the given messages.

        Args:
            messages: List of Message objects for conversation history.
            plaintext_output: Whether to return plain text instead of formatted.
            **kwargs: Client-specific arguments (e.g., stream).

        Returns:
            The model's response as a string.

        Raises:
            ProviderError: The model gave no reply (see :func:`provider_call`).
        """
        raise NotImplementedError("Client only streams")

    def query_bounded(
        self, messages: List[Message], *, timeout_seconds: float,
        max_tokens: int, temperature: float = 0.0, response_schema: dict | None = None,
        **job_options: Any,
    ) -> str:
        """One stateless text call with transport timeout and no retries/tools.

        Utility callers must fail closed for clients without this contract;
        silently delegating to query() could start an unbounded agent run.
        ``job_options`` are this client's own :meth:`job_request_options`
        (e.g. reasoning effort), so a bounded maintenance call honors the
        same DB settings as ``query`` (TASK-1795).
        ``response_schema`` asks for JSON of that shape. It is a request, not a
        guarantee: an endpoint that refuses it answers without it, so the
        caller still validates the reply.
        """
        raise NotImplementedError("Client does not support bounded utility completion")

    def job_request_options(self, job: str, *, reasoning_effort: str | None = None) -> dict[str, Any]:
        """Provider-specific ``query`` kwargs for a background job (TASK-1729).

        Capability hook: a client whose API supports prompt-cache routing or a
        reasoning-effort knob returns the kwargs that express them; the default
        supports neither and returns nothing. Request shaping lives on the
        client hierarchy because ProviderAdapter only owns credentials.
        """
        return {}

    def chat_request_options(self, conversation: str, *, reasoning_effort: str | None = None) -> dict[str, Any]:
        """Provider-specific request kwargs for one ongoing chat (TASK-3763).

        ``conversation`` stays the same on every turn, so a client that can
        route by prompt cache sends each turn to the cache the last one filled.
        ``reasoning_effort`` is a level the model accepts (``none`` is off);
        None keeps the model's default.
        """
        return {}

    def supports_native_tools(self) -> bool:
        """Return True if the client supports native tool calling."""
        return False

    def query_with_tools(
        self,
        messages: List[Message],
        tools_schema: Any | None = None,
        tool_choice: str | dict | None = "auto",
        stop: list[str] | str | None = None,
        **kwargs: Any,
    ) -> tuple[Any, Any | None]:
        """Query the LLM with tool schema (native tools if supported).

        Default implementation ignores tools_schema and returns text response.
        Returns a tuple of (response_payload, native_tool_calls_or_none).
        """
        response = self.query(messages, plaintext_output=True, stream=False, stop=stop, **kwargs)
        return response, None

    def _print_user_message(self, content: str):
        """Default implementation for printing user messages."""
        self.console.print()
        self.console.print(f"[bold blue]User:[/bold blue] {escape(str(content))}")

    def _print_assistant_message(self, content: str, panel_title: str | None = None, panel_border_style: str = "green", second_part: str | None = None, is_service: bool = False):
        """Prints assistant message. First part in panel, optional second part below."""
        title = panel_title or self._format_panel_title(style=panel_border_style, is_service=is_service)
        assistant_panel = Panel(
            Markdown(content.strip()),
            title=title,
            border_style=panel_border_style,
            padding=(1, 2),
        )
        self.console.print(Align(assistant_panel, align="left"))
        if second_part:
            self.console.print()
            self.console.print(Align(Markdown(second_part.strip()), align="left", pad=False))
            self.console.print()

    def unload(self) -> None:
        """Unload the model and free resources.
        
        Override in subclasses that load models into memory (e.g., GGUF).
        Called by ModelLifecycleManager when switching models.
        """
        pass

    def giving_up_after(self, seconds: float) -> "LLMClient":
        """This client, but a provider silent for ``seconds`` fails the request,
        which is not tried again."""
        client = copy.copy(self)
        client.client = self.client.with_options(  # type: ignore[attr-defined]
            timeout=httpx.Timeout(seconds, connect=5.0), max_retries=0)
        return client

    def stream_raw(self, messages: List[Message], **kwargs: Any) -> Iterator[str]:
        """
        Stream raw text chunks from the LLM without console formatting.
        
        This method is used by the API service for SSE streaming.
        Default implementation falls back to non-streaming query.
        
        Args:
            messages: List of Message objects for conversation history.
            **kwargs: Client-specific arguments.
            
        Yields:
            Text chunks as they're generated.
        """
        # Default fallback: yield the entire response as one chunk
        response = self.query(messages, plaintext_output=True, stream=False, **kwargs)
        yield response

    def _handle_streaming_output(
        self,
        stream_iterator: Iterator[str],
        plaintext_output: bool,
        panel_title: str | None = None,
        panel_border_style: str = "green",
        is_service: bool = False,
    ) -> str:
        """Handles streaming output using shared streaming utilities."""
        title = panel_title or self._format_panel_title(style=panel_border_style, is_service=is_service)

        return render_streaming_response(
            stream_iterator=stream_iterator,
            console=self.console,
            panel_title=title,
            panel_border_style=panel_border_style,
            plaintext_output=plaintext_output,
        )
