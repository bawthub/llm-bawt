"""Local inference adapter — Anthropic Messages API passthrough to a LAN box.

Ollama (>= 0.14) and llama.cpp's ``llama-server`` both expose a native
Anthropic-compatible ``/v1/messages`` surface, so a local model rides the
Claude Agent SDK exactly like Z.AI or Moonshot do: nothing to translate, the
shared passthrough in :class:`~.anthropic_passthrough.AnthropicPassthroughAdapter`
does the work. This module only supplies the endpoint and (non-)credentials.

Default upstream is Ollama on localhost; override with
``LOCAL_ANTHROPIC_BASE_URL`` to point at a different host or at llama-server.

Auth: local servers ignore the key, but the Anthropic wire contract still
expects an ``x-api-key`` header, so we always send one. ``LOCAL_ANTHROPIC_API_KEY``
is honoured if set; otherwise a fixed placeholder is used — a missing key is
NOT an error here, unlike the cloud adapters.

Tool deferral: neither Ollama nor llama.cpp implements Anthropic's
tool-search/deferred-tools beta, so every deferred tool is inlined and the
server-side search tool dropped (lossless — see the base class).
"""

from __future__ import annotations

import logging
import os
import time
from typing import ClassVar

import httpx

from ..request_context import ProxyRequestContext
from ..translate import inline_system_messages
from .anthropic_passthrough import AnthropicPassthroughAdapter

logger = logging.getLogger(__name__)

#: How long a server's answer about a model holds; a tag can be re-pulled.
_CAPABILITY_TTL_S = 300.0
_CAPABILITY_TIMEOUT_S = 5.0

#: Sent when no real key is configured. Local servers don't validate it.
PLACEHOLDER_KEY = "local"


class LocalAdapter(AnthropicPassthroughAdapter):
    """Anthropic→Anthropic passthrough to a local Ollama / llama-server."""

    name: ClassVar[str] = "local"
    LABEL: ClassVar[str] = "Local"
    DEFAULT_BASE_URL: ClassVar[str] = "http://localhost:11434"
    BASE_URL_ENV: ClassVar[str] = "LOCAL_ANTHROPIC_BASE_URL"
    API_KEY_ENVS: ClassVar[tuple[str, ...]] = ("LOCAL_ANTHROPIC_API_KEY",)
    SUPPORTS_TOOL_DEFERRAL: ClassVar[bool] = False
    # A home GPU can spend minutes on a long prompt or a held-back tool call.
    stream_idle_timeout: ClassVar[float] = 600.0

    def __init__(self) -> None:
        super().__init__()
        self._image_support: dict[tuple[str, str], tuple[bool, float]] = {}

    def _apply_request_policy(
        self, body: dict, upstream_model: str, context: ProxyRequestContext | None,
    ) -> None:
        body["messages"] = inline_system_messages(body.get("messages"))

    async def _accepts_images(
        self, upstream_model: str, context: ProxyRequestContext | None,
    ) -> bool | None:
        """TASK-3748: ask the server, which knows what the loaded model reads."""
        base_url = self._request_base_url(context)
        key = (base_url, upstream_model)
        cached = self._image_support.get(key)
        if cached is not None and cached[1] > time.monotonic():
            return cached[0]
        try:
            answer = await self._ask_image_support(base_url, upstream_model)
        except (httpx.HTTPError, ValueError) as exc:
            logger.warning("Local: could not read what %s supports: %s", upstream_model, exc)
            return None
        if answer is not None:
            self._image_support[key] = (answer, time.monotonic() + _CAPABILITY_TTL_S)
        return answer

    async def _ask_image_support(self, base_url: str, model: str) -> bool | None:
        client = await self.http_client()
        # llama-server reports modalities on /props. Ollama has no such route
        # and lists capabilities per model on /api/show.
        resp = await client.get(f"{base_url}/props", timeout=_CAPABILITY_TIMEOUT_S)
        if resp.is_success:
            props = resp.json()
            modalities = props.get("modalities") if isinstance(props, dict) else None
            vision = modalities.get("vision") if isinstance(modalities, dict) else None
            if isinstance(vision, bool):
                return vision
        resp = await client.post(
            f"{base_url}/api/show", json={"model": model}, timeout=_CAPABILITY_TIMEOUT_S,
        )
        shown = resp.json() if resp.is_success else None
        capabilities = shown.get("capabilities") if isinstance(shown, dict) else None
        return "vision" in capabilities if isinstance(capabilities, list) else None

    def _request_base_url(self, context: ProxyRequestContext | None) -> str:
        """TASK-3052: the access path's catalog base URL wins over env."""
        catalog_url = getattr(context, "local_base_url", None)
        return catalog_url.rstrip("/") if catalog_url else self._base_url()

    def _api_key(self, access_path: str | None = None) -> str:
        """Key is optional for local servers — never raise on a missing one."""
        for env in self.API_KEY_ENVS:
            key = os.getenv(env)
            if key:
                return key
        return PLACEHOLDER_KEY
