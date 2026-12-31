"""OpenAI platform adapter — standard Responses API with brokered API-key auth.

This is intentionally distinct from :mod:`openai_chatgpt`: ``openai`` uses a
paid OpenAI platform API key against ``api.openai.com/v1/responses``, while
``openai_chatgpt`` uses subscription OAuth against the ChatGPT Codex backend.

The key remains encrypted in llm-bawt's CredentialStore.  Each inference asks
the internal provider broker for the current key, so rotation and disconnects
are visible immediately rather than hidden by a bridge-side credential cache.
"""

from __future__ import annotations

import asyncio
import os
from typing import ClassVar

from ...provider_key_broker import provider_api_key
from ..request_context import ProxyRequestContext, key_path
from .base import ProviderAdapter

DEFAULT_BASE_URL = "https://api.openai.com/v1"
BASE_URL_ENV = "OPENAI_API_BASE_URL"


class OpenAIAdapter(ProviderAdapter):
    """OpenAI's standard Responses API using the connected platform key."""

    name: ClassVar[str] = "openai"
    normalize_openai_schemas: ClassVar[bool] = True
    batched_calls_arrive_whole: ClassVar[bool] = True

    def _api_key(self, access_path: str | None = None) -> str:
        """The stored platform key, never a deployment env key. Blocking I/O."""
        return provider_api_key("openai-api", "OpenAI", access_path=access_path)

    @staticmethod
    def _base_url() -> str:
        return (os.getenv(BASE_URL_ENV) or DEFAULT_BASE_URL).rstrip("/")

    async def authorize(self, context: ProxyRequestContext | None = None) -> tuple[str, str]:
        key = await asyncio.to_thread(self._api_key, key_path(context))
        return key, self._base_url()
