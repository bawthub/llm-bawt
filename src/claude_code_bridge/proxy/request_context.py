"""Request-local metadata shared by the bridge and proxy adapters.

The Claude CLI supports ``ANTHROPIC_CUSTOM_HEADERS`` for requests sent to a
custom ``ANTHROPIC_BASE_URL``.  The bridge uses that channel to carry opaque,
non-secret routing metadata into the in-process proxy without putting volatile
values in the model prompt.
"""

from __future__ import annotations

import hashlib
import logging
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable

from agent_bridge.openrouter_routing import serialize_openrouter_provider
from llm_bawt.providers.account_numbers import is_extra_key_path

from .skill_catalog import AMBIENT_SCOPE, SKILL_SCOPE_HEADER
from .strict_tools import STRICT_TOOLS_HEADER
from .apply_patch import APPLY_PATCH_HEADER

if TYPE_CHECKING:
    from .tool_preview import ToolPreview

CONVERSATION_HEADER = "X-LLM-Bawt-Conversation-ID"
BOT_HEADER = "X-LLM-Bawt-Bot-ID"
REQUEST_HEADER = "X-LLM-Bawt-Request-ID"
RESPONSES_TRANSPORT_HEADER = "X-LLM-Bawt-Responses-Transport"
OPENROUTER_PROVIDER_HEADER = "X-LLM-Bawt-OpenRouter-Provider"
SKILL_NAMES_HEADER = "X-LLM-Bawt-Skill-Names"
#: TASK-1550: a deny-list selection's explicit disables, never callable.
SKILL_DISABLED_HEADER = "X-LLM-Bawt-Skill-Disabled"
#: TASK-3052: the local access path's base URL (Ollama / llama-server).
LOCAL_BASE_URL_HEADER = "X-LLM-Bawt-Local-Base-URL"
#: TASK-4548: the turn's endpoint, sent only when another key than the first pays.
ACCESS_PATH_HEADER = "X-LLM-Bawt-Access-Path"
_LOCAL_BASE_URL_RE = re.compile(r"^https?://[^\s/?#]+(?:/[^\s?#]*)?$")

_OPAQUE_ID_RE = re.compile(r"^[a-f0-9]{32}$")
_SKILL_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")

ProxyStatusCallback = Callable[[str, dict[str, Any]], None]
# (request_id, capture) where capture holds the provider-bound body only.
ProxyEgressCallback = Callable[[str, dict[str, Any]], None]
logger = logging.getLogger(__name__)


class ProxyCancellationRegistry:
    """In-process request tombstones checked before any upstream sampling."""

    def __init__(self) -> None:
        self._cancelled: set[str] = set()

    def cancel(self, request_id: str) -> None:
        if request_id:
            self._cancelled.add(request_id)

    def clear(self, request_id: str) -> None:
        self._cancelled.discard(request_id)

    def is_cancelled(self, request_id: str) -> bool:
        return request_id in self._cancelled


def normalize_local_base_url(value: object) -> str | None:
    """An http(s) base URL without query, fragment or whitespace, else None."""
    if not isinstance(value, str):
        return None
    candidate = value.strip().rstrip("/")
    if not candidate or len(candidate) > 512:
        return None
    return candidate if _LOCAL_BASE_URL_RE.fullmatch(candidate) else None


def key_path(context: ProxyRequestContext | None) -> str | None:
    """The request's extra-key endpoint, else None for the provider's first key."""
    return getattr(context, "access_path", None)


def valid_skill_names(value: str | None) -> tuple[str, ...]:
    """Parse the bounded comma-separated selector catalog from the bridge."""
    if not value or len(value) > 16384:
        return ()
    return tuple(
        dict.fromkeys(
            candidate
            for raw in value.split(",")
            if (candidate := raw.strip()) and _SKILL_NAME_RE.fullmatch(candidate)
        )
    )[:256]


def durable_conversation_identity(
    *, bot_id: str, session_key: str, thread_session_id: str
) -> str:
    """Return a stable opaque identity for one durable conversation.

    ``session_key`` contains the app's bot/user routing scope and
    ``thread_session_id`` is the durable DB thread rotated by ``/new``.  A
    versioned domain separator prevents accidental collisions with unrelated
    hashes.  The 128-bit UUID-shaped result matches the format historically
    accepted by the ChatGPT backend's ``session_id`` header.
    """
    seed = "\0".join(
        ("llm-bawt-proxy-conversation-v1", bot_id, session_key, thread_session_id)
    ).encode("utf-8")
    return uuid.UUID(bytes=hashlib.sha256(seed).digest()[:16]).hex


def valid_conversation_identity(value: str | None) -> str | None:
    """Accept only the opaque format emitted by the bridge."""
    candidate = (value or "").strip().lower()
    return candidate if _OPAQUE_ID_RE.fullmatch(candidate) else None


@dataclass(slots=True)
class ProxyRequestContext:
    """Mutable request telemetry; one instance is never shared across calls."""

    request_id: str
    provider: str
    bot_id: str | None = None
    conversation_id: str | None = None
    responses_transport: str | None = None
    # TASK-1915: canonical OpenRouter ``provider`` preference (catalog-owned).
    openrouter_provider: dict[str, Any] | None = None
    # TASK-1966: catalog opt-in for per-tool strict Responses function schemas.
    strict_tools: bool = False
    # TASK-1976: "freeform" | "function" apply_patch in place of Edit/Write.
    apply_patch: str | None = None
    # TASK-3052: catalog base URL for the local adapter (None = env/default).
    local_base_url: str | None = None
    # The endpoint an extra API key pays for (None = the provider's first key).
    access_path: str | None = None
    # Latest CLI working directory, for relative patch paths (set per request).
    patch_cwd: str | None = None
    skill_names: tuple[str, ...] = ()
    # TASK-1550: no managed selection; the proxy may add advertised skills.
    skill_scope_ambient: bool = False
    # Explicit disables; removed from the Skill enum whatever the scope.
    skill_disabled: tuple[str, ...] = ()
    started_at: float = 0.0
    account_hash: str = "default"
    active_provider: int = 0
    active_account: int = 0
    queue_wait_ms: float = 0.0
    local_setup_ms: float | None = None
    upstream_ttfb_ms: float | None = None
    first_output_ms: float | None = None
    retry_lease: Any = field(default=None, repr=False)
    # Only the dispatch guard may replace a provably withheld tool suffix.
    recover_incomplete_tools: bool = False
    # TASK-5024: shows the chat a call whose arguments are still held back.
    tool_preview: ToolPreview | None = field(default=None, repr=False)
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    cache_creation_tokens: int = 0
    serving_provider: str | None = None
    attempt: int = 0
    status_callback: ProxyStatusCallback | None = field(default=None, repr=False)
    # TASK-502: receives the final provider-bound body of every attempt.
    egress_callback: ProxyEgressCallback | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if not self.started_at:
            self.started_at = time.perf_counter()

    @property
    def session_hash(self) -> str:
        return (self.conversation_id or "missing")[:12]

    @property
    def cache_hit_pct(self) -> float:
        if not self.input_tokens:
            return 0.0
        return 100.0 * self.cached_tokens / self.input_tokens

    def record_usage(
        self, input_tokens: int, output_tokens: int, cached_tokens: int, _created: int
    ) -> None:
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.cached_tokens = cached_tokens
        self.cache_creation_tokens = _created

    def report_egress(self, body: dict[str, Any], *, transport: str) -> None:
        """Record the exact body sent upstream for this attempt (TASK-502).

        Called after every adapter and transport rewrite. Credentials travel
        in headers, which are never captured.
        """
        if self.egress_callback is None:
            return
        try:
            self.egress_callback(self.request_id, {
                "provider": self.provider,
                "bot_id": self.bot_id,
                "attempt": self.attempt or 1,
                "transport": transport,
                "body": body,
            })
        except Exception:
            # Audit capture must never fail the model request.
            logger.warning(
                "Proxy egress callback failed request_id=%s", self.request_id,
                exc_info=True,
            )

    def report_status(self, status: dict[str, Any]) -> None:
        """Publish transient proxy progress without adding assistant text."""
        if self.status_callback is None:
            return
        try:
            self.status_callback(self.request_id, status)
        except Exception:
            # UI progress is best-effort and must never turn successful
            # upstream recovery into a failed model request.
            logger.warning(
                "Proxy status callback failed request_id=%s state=%s",
                self.request_id,
                status.get("state"),
                exc_info=True,
            )


def report_egress(context: Any, body: dict[str, Any], *, transport: str) -> None:
    """Capture a provider-bound body when the caller has a request context."""
    report = getattr(context, "report_egress", None)
    if report is not None:
        report(body, transport=transport)


def custom_header_env(context: ProxyRequestContext) -> str:
    """Serialize proxy metadata in Claude CLI's newline header format."""
    lines = [
        f"{CONVERSATION_HEADER}: {context.conversation_id}",
        f"{BOT_HEADER}: {context.bot_id or 'unknown'}",
        f"{REQUEST_HEADER}: {context.request_id}",
    ]
    if context.responses_transport:
        lines.append(
            f"{RESPONSES_TRANSPORT_HEADER}: {context.responses_transport}"
        )
    if context.openrouter_provider:
        # Compact JSON; the charset-restricted canonical form has no newlines.
        routing = serialize_openrouter_provider(context.openrouter_provider)
        if routing:
            lines.append(f"{OPENROUTER_PROVIDER_HEADER}: {routing}")
    if context.strict_tools:
        lines.append(f"{STRICT_TOOLS_HEADER}: 1")
    if context.apply_patch:
        lines.append(f"{APPLY_PATCH_HEADER}: {context.apply_patch}")
    local_base_url = normalize_local_base_url(context.local_base_url)
    if local_base_url:
        lines.append(f"{LOCAL_BASE_URL_HEADER}: {local_base_url}")
    if is_extra_key_path(context.access_path):
        lines.append(f"{ACCESS_PATH_HEADER}: {context.access_path}")
    if context.skill_names:
        names = [name for name in context.skill_names if _SKILL_NAME_RE.fullmatch(name)]
        if names:
            lines.append(f"{SKILL_NAMES_HEADER}: {','.join(names[:256])}")
    if context.skill_scope_ambient:
        lines.append(f"{SKILL_SCOPE_HEADER}: {AMBIENT_SCOPE}")
    disabled = [name for name in context.skill_disabled if _SKILL_NAME_RE.fullmatch(name)]
    if disabled:
        lines.append(f"{SKILL_DISABLED_HEADER}: {','.join(disabled[:256])}")
    return "\n".join(lines)
