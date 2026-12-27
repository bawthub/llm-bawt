"""OpenRouter provider adapter — API-key auth (TASK-822).

OpenRouter is a straight API-key provider: the user pastes an ``sk-or-…`` key,
we validate it against ``GET /api/v1/key`` (returns the key's label/limits),
and persist it encrypted in the :class:`CredentialStore`. No OAuth, no refresh
chain — the key is static until rotated.

Consumers:
- The claude-code bridge proxy's OpenRouter adapter resolves the key via the
  app broker endpoint ``GET /v1/providers/openrouter/token`` (never env vars).
- Model discovery (``/v1/models/upstream?provider=openrouter``) lists the
  public OpenRouter catalog; no key required for that endpoint.
"""

from __future__ import annotations

import httpx

from .account_numbers import API_KEY_PATHS
from .api_key import ApiKeyAdapter

_KEY_CHECK_URL = "https://openrouter.ai/api/v1/key"


class OpenRouterAdapter(ApiKeyAdapter):
    """API-key connection for openrouter.ai."""

    id = "openrouter"
    label = "OpenRouter"
    access_path_keys = API_KEY_PATHS["openrouter"]
    billing_mode = "metered"

    def _probe(self, key: str) -> tuple[str | None, str | None]:
        """Validate the key upstream. Returns ``(account_label, error_detail)``."""
        try:
            resp = httpx.get(
                _KEY_CHECK_URL,
                headers={"Authorization": f"Bearer {key}"},
                timeout=15.0,
            )
        except httpx.HTTPError as exc:
            return None, f"OpenRouter unreachable: {type(exc).__name__}"
        if resp.status_code == 401:
            return None, "OpenRouter rejected the API key"
        if resp.is_error:
            return None, f"OpenRouter key check returned HTTP {resp.status_code}"
        try:
            data = resp.json().get("data") or {}
        except ValueError:
            data = {}
        label = str(data.get("label") or "").strip() or "openrouter"
        return label, None
