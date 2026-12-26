"""Upstream model-catalog discovery providers.

The Add Model dialog consumes one normalized contract regardless of whether the
source is a local bridge, an SDK, or a provider HTTP endpoint.  Provider-specific
credential and response handling belongs here rather than in the models route.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
from contextlib import closing
from datetime import UTC, datetime
from typing import Any

import httpx

from agent_bridge.chatgpt_models import (
    CHATGPT_MODELS_CLIENT_VERSION,
    chatgpt_models_request,
    parse_chatgpt_models,
)

from ..utils.config import Config
from .curated_models import CURATED_CLAUDE_MODELS, CURATED_KEY, curated_claude_rows
from llm_bawt.settings_locations import MODELS_SETTINGS

from ..redis_clients import app_redis

logger = logging.getLogger(__name__)


class ModelDiscoveryError(RuntimeError):
    """Expected discovery failure with an HTTP status suitable for the API."""

    def __init__(self, message: str, *, status_code: int = 502):
        super().__init__(message)
        self.status_code = status_code


def _get_json(
    url: str,
    label: str,
    *,
    rows: str = "data",
    timeout: float = 20.0,
    unreachable: str = "Network error reaching {label}: {exc}",
    **request: Any,
) -> list[Any]:
    """The list under ``rows`` in a catalog answer; any failure is a ModelDiscoveryError.

    ``label`` names the source in the message; ``request`` is headers and
    params. An HTTP failure keeps its ``httpx.HTTPStatusError`` as the cause
    (see :func:`_http_status`).
    """
    try:
        response = httpx.get(url, timeout=timeout, **request)
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        raise ModelDiscoveryError(f"{label} returned HTTP {exc.response.status_code}") from exc
    except httpx.HTTPError as exc:
        raise ModelDiscoveryError(
            unreachable.format(label=label, exc=exc, kind=type(exc).__name__)
        ) from exc
    try:
        payload = response.json()
    except ValueError as exc:
        raise ModelDiscoveryError(f"{label} returned non-JSON data") from exc
    data = payload.get(rows) if isinstance(payload, dict) else None
    if not isinstance(data, list):
        raise ModelDiscoveryError(f"{label} returned an invalid payload")
    return data


def _http_status(exc: ModelDiscoveryError) -> int | None:
    """The upstream HTTP status behind a :func:`_get_json` failure, if it got one."""
    cause = exc.__cause__
    return cause.response.status_code if isinstance(cause, httpx.HTTPStatusError) else None


# The OpenAI /v1/models catalog is authoritative for availability but does not
# include context windows or display metadata. Enrich only models confirmed by
# that live response, using facts from OpenAI's official model documentation.
_OPENAI_DOCUMENTED_METADATA: dict[str, dict[str, Any]] = {
    "gpt-6-astra": {
        "description": "Astra — OpenAI's flagship model for complex reasoning and coding.",
        "context_length": 1_050_000,
    },
}


class ModelDiscoveryProvider(ABC):
    """Provider-specific source for normalized upstream model metadata."""

    aliases: tuple[str, ...] = ()

    @abstractmethod
    def fetch(self) -> list[dict[str, Any]]:
        """Return normalized ``id`` / ``description`` model entries."""


def _parameters(label: object) -> int | None:
    """Ollama's "1.2B" or "567.5M" as a number; None when it says nothing readable."""
    match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([KMBT])", str(label or "").strip().upper())
    return round(float(match[1]) * {"K": 1e3, "M": 1e6, "B": 1e9, "T": 1e12}[match[2]]) if match else None


def _normalize(models: Iterable[object]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for item in models:
        if not isinstance(item, dict):
            continue
        model_id = item.get("id") or item.get("model_id")
        if not model_id:
            continue
        row: dict[str, Any] = {
            "id": str(model_id),
            "description": str(
                item.get("description")
                or item.get("summary")
                or item.get("display_name")
                or item.get("name")
                or ""
            ),
        }
        context_length = item.get("context_length")
        if isinstance(context_length, int) and not isinstance(context_length, bool):
            row["context_length"] = context_length
        price = item.get("text_price")
        if isinstance(price, (int, float)) and not isinstance(price, bool) and price > 0:
            row["text_price"] = price  # comparable only within this list
        if item.get("context_estimated") is True:
            row["context_estimated"] = True
        if item.get("context_max"):
            row["context_max"] = item["context_max"]
        # The curated marker survives normalization only when true
        # (TASK-1296 D1): it tells the wizard the row is a maintained
        # fallback, not a live catalog answer.
        if item.get(CURATED_KEY) is True:
            row[CURATED_KEY] = True
        # What a local server says about a model, for setup's pick (TASK-4077).
        for fact in ("size_bytes", "parameters"):
            size = item.get(fact)
            if isinstance(size, int) and not isinstance(size, bool) and size > 0:
                row[fact] = size
        for fact in ("tools", "remote"):
            if item.get(fact) is True:
                row[fact] = True
        normalized.append(row)
    return normalized


class ExistingFetcherProvider(ModelDiscoveryProvider):
    """Catalog fetched with an API key by one of the ``fetch_*_api_models`` functions."""

    def __init__(
        self,
        *,
        aliases: tuple[str, ...],
        label: str,
        fetcher: Callable[..., tuple[bool, list[dict[str, Any]]]],
        key_envs: tuple[str, ...] = (),
        provider_id: str | None = None,
        config: Config | None = None,
        config_attr: str | None = None,
        missing_key_message: str | None = None,
    ):
        self.aliases = aliases
        self.label = label
        self._fetcher = fetcher
        self._key_envs = key_envs
        self._provider_id = provider_id
        self._config = config
        self._config_attr = config_attr
        self._missing_key_message = missing_key_message

    def fetch(self) -> list[dict[str, Any]]:
        from ..providers.api_key import STORE_ONLY_PROVIDERS

        key = None
        if self._provider_id and self._config is not None:
            from ..providers.api_key import resolve_api_key

            key = resolve_api_key(
                self._config,
                self._provider_id,
                env_vars=self._key_envs,
                config_attr=self._config_attr,
            )
        if key is None and self._provider_id not in STORE_ONLY_PROVIDERS:
            key = next((os.getenv(name) for name in self._key_envs if os.getenv(name)), None)
        if self._key_envs and not key:
            raise ModelDiscoveryError(
                self._missing_key_message or f"{self.label} discovery requires an API key",
                status_code=503,
            )
        ok, models = self._fetcher(key)
        if not ok:
            raise ModelDiscoveryError(
                f"Failed to fetch {self.label} model catalog from upstream"
            )
        return self._postprocess(_normalize(models))

    def _postprocess(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Provider-specific shaping of the normalized rows (default: none)."""
        return rows


class OpenAIDiscoveryProvider(ExistingFetcherProvider):
    """OpenAI API catalog, enriched with documented metadata it omits."""

    def _postprocess(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {**row, **_OPENAI_DOCUMENTED_METADATA.get(row["id"], {})}
            for row in rows
        ]


#: Verified bare-model windows come from the curated CLI table, not the compact
#: policy or API metadata. A model missing from it keeps the window its API
#: reports; never save a guess here, the catalog treats it as fact (TASK-3780).
CLAUDE_CODE_DEFAULT_WINDOWS = {model.id: model.context_length for model in CURATED_CLAUDE_MODELS}
#: The API reports 1M for these, but the CLI runs the bare id at 200K and needs
#: the ``[1m]`` id for the rest (measured with CLI 2.1.353).
CLAUDE_CODE_1M_ON_REQUEST = frozenset({"claude-opus-4-6", "claude-sonnet-4-6"})
CLAUDE_CODE_STANDARD_WINDOW = 200_000
CLAUDE_CODE_1M_WINDOW = 1_000_000
CLAUDE_CODE_1M_SUFFIX = "[1m]"


class AnthropicDiscoveryProvider(ExistingFetcherProvider):
    """Anthropic catalog expressed as the model ids the Claude Code CLI accepts.

    Every Anthropic catalog endpoint runs through the Claude Code harness
    (``model_catalog`` maps vendor ``anthropic`` to ``claude-code``), so the
    upstream id must be the CLI's slug, not the bare API id. Verified defaults
    are per model: recent bare Opus/Sonnet and Fable already use 1M. Explicit
    ``[1m]`` choices remain available for compatibility, not as a requirement
    to unlock that window. Other models keep the window the API reports.
    """

    def fetch(self) -> list[dict[str, Any]]:
        """API-key catalog; without a key, the connected Claude subscription's.

        A user who connected only a Claude subscription still picks Claude
        models through this alias (TASK-3523), so a missing key falls back to
        the subscription catalog. With neither, the missing-key error stands.
        """
        try:
            return super().fetch()
        except ModelDiscoveryError as exc:
            if str(exc) != self._missing_key_message:
                raise
            from ..providers.claude_oauth import get_access_token

            cred = get_access_token()
            if cred.state != "ok" or not cred.token:
                raise
        return ClaudeSubscriptionDiscoveryProvider().fetch()

    def _postprocess(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return claude_code_slugs(rows)


def claude_code_slugs(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Express API rows as Claude Code CLI ids with the window the CLI enforces.

    Shared by the API-key path and the subscription path so both offer the
    same ids for the same model (see :class:`AnthropicDiscoveryProvider`).
    """
    out: list[dict[str, Any]] = []
    for row in rows:
        if row["id"].endswith(CLAUDE_CODE_1M_SUFFIX):
            out.append(row)
            continue
        cli_window = CLAUDE_CODE_DEFAULT_WINDOWS.get(row["id"])
        window = cli_window if cli_window is not None else row.get("context_length")
        if not isinstance(window, int) or window <= CLAUDE_CODE_STANDARD_WINDOW:
            out.append({**row, "context_length": window} if cli_window is not None else row)
            continue
        label = row.get("description") or row["id"]
        full_window = min(window, CLAUDE_CODE_1M_WINDOW)
        bare_window = (
            CLAUDE_CODE_STANDARD_WINDOW if row["id"] in CLAUDE_CODE_1M_ON_REQUEST else full_window
        )
        for suffix, size in (("", bare_window), (CLAUDE_CODE_1M_SUFFIX, full_window)):
            size_label = "1M" if size == CLAUDE_CODE_1M_WINDOW else f"{size // 1000}K"
            out.append({
                **row,
                "id": f"{row['id']}{suffix}",
                "description": f"{label} · {size_label} context",
                "context_length": size,
            })
    return out


#: Beta header the Claude OAuth bearer needs on api.anthropic.com. Same value
#: the usage adapter sends (``usage/adapters/claude.py``).
CLAUDE_OAUTH_BETA = "oauth-2025-04-20"
CLAUDE_API_VERSION = "2023-06-01"
CLAUDE_MODELS_URL = "https://api.anthropic.com/v1/models"


class ClaudeSubscriptionDiscoveryProvider(ModelDiscoveryProvider):
    """Claude catalog for the app-owned subscription login (TASK-1296 D1).

    Tries ``GET /v1/models`` with the OAuth bearer. A refusal the login can't
    do anything about (401/403/404 or any other non-transient 4xx) falls back
    to the curated Claude Code list, labelled ``curated``. Server errors,
    throttling and network failures raise instead: a stale answer must not
    look like the live one.
    """

    aliases = ("claude",)

    def fetch(self) -> list[dict[str, Any]]:
        from ..providers.claude_oauth import get_access_token

        cred = get_access_token()
        if cred.state != "ok" or not cred.token:
            raise ModelDiscoveryError(
                "Claude subscription discovery requires a connected Claude login",
                status_code=503,
            )
        headers = {
            "Authorization": f"Bearer {cred.token}",
            "anthropic-beta": CLAUDE_OAUTH_BETA,
            "anthropic-version": CLAUDE_API_VERSION,
            "Accept": "application/json",
        }
        try:
            data = _get_json(CLAUDE_MODELS_URL, "Anthropic model catalog", headers=headers)
        except ModelDiscoveryError as exc:
            status = _http_status(exc)
            if status is None or status >= 500 or status in (408, 429):
                raise
            return self._curated(f"HTTP {status}")
        rows = _normalize(
            {
                "id": item.get("id"),
                "description": item.get("display_name") or "",
                "context_length": item.get("max_input_tokens"),
            }
            for item in data
            if isinstance(item, dict)
        )
        if not rows:
            return self._curated("an empty catalog")
        return claude_code_slugs(rows)

    @staticmethod
    def _curated(reason: str) -> list[dict[str, Any]]:
        logger.info(
            "Claude subscription discovery: /v1/models answered %s; "
            "offering the curated Claude Code catalog",
            reason,
        )
        return claude_code_slugs(_normalize(curated_claude_rows()))


#: ChatGPT Codex backend the subscription bearer authenticates against
#: (same base as the ``openai-oauth`` access path and the proxy adapter).
CHATGPT_CODEX_BASE_URL = "https://chatgpt.com/backend-api/codex"
_CHATGPT_LABEL = "ChatGPT subscription model catalog"


MANSION_VERSIONS_PATTERN = "agent:mansion:versions:*"
CODEX_CLI_PACKAGE = "openai-codex-cli-bin"


def _version_key(version: str) -> tuple[int, ...] | None:
    try:
        return tuple(int(part) for part in version.split("."))
    except (AttributeError, ValueError):
        return None


def published_codex_cli_version(config: Config | None = None) -> str | None:
    """Highest codex CLI version the live bridges report (TASK-2472).

    Each bridge publishes its installed harness under
    ``agent:mansion:versions:<backend>`` (TASK-2470). Declaring that version
    keeps discovery from drifting behind the CLI the bots actually run.
    Returns ``None`` when nothing is published or Redis is unavailable, so
    the caller falls back to ``CODEX_CLIENT_VERSION``.
    """
    try:
        client = app_redis(config)
        if client is None:
            return None
        best: tuple[tuple[int, ...], str] | None = None
        with closing(client):
            for key in client.scan_iter(match=MANSION_VERSIONS_PATTERN, count=100):
                try:
                    record = json.loads(client.get(key) or "")
                    version = record["versions"]["harness"][CODEX_CLI_PACKAGE]
                except (ValueError, TypeError, KeyError):
                    continue
                parsed = _version_key(version)
                if parsed and (best is None or parsed > best[0]):
                    best = (parsed, version)
        return best[1] if best else None
    except Exception:
        logger.debug("published codex CLI version unavailable", exc_info=True)
        return None


def declared_codex_client_version(config: Config | None = None) -> str:
    """The codex version model discovery declares: what the bridges run, else config."""
    return (
        published_codex_cli_version(config)
        or getattr(config, "CODEX_CLIENT_VERSION", None)
        or CHATGPT_MODELS_CLIENT_VERSION
    )


class ChatGPTSubscriptionDiscoveryProvider(ModelDiscoveryProvider):
    """ChatGPT-subscription catalog from the app's own token (TASK-1296 D2).

    Calls the Codex backend's ``/models`` directly with the app-owned
    ``openai_chatgpt`` bearer and ``chatgpt-account-id``. The Codex bridge is
    consulted only when ``CODEX_BRIDGE_MODELS_URL`` is set, for deployments
    that still run it.
    """

    aliases = ("codex",)

    def __init__(self, config: Config | None = None):
        self._config = config

    def fetch(self) -> list[dict[str, Any]]:
        bridge_url = os.getenv("CODEX_BRIDGE_MODELS_URL")
        if bridge_url:
            return CodexBridgeDiscoveryProvider(bridge_url).fetch()

        from ..providers.codex_oauth import get_access_token

        cred = get_access_token()
        if cred.state != "ok" or not cred.token or not cred.account_id:
            raise ModelDiscoveryError(
                "ChatGPT subscription discovery requires a connected ChatGPT login",
                status_code=503,
            )
        client_version = declared_codex_client_version(self._config)
        url, params, headers = chatgpt_models_request(
            base_url=CHATGPT_CODEX_BASE_URL,
            bearer=cred.token,
            account_id=cred.account_id,
            client_version=client_version,
        )
        try:
            data = _get_json(
                url, _CHATGPT_LABEL, rows="models", headers=headers, params=params,
            )
        except ModelDiscoveryError as exc:
            if _http_status(exc) in (401, 403):
                raise ModelDiscoveryError(
                    "ChatGPT rejected the subscription token while listing models",
                    status_code=503,
                ) from exc
            raise
        models = _normalize(
            {**item, "context_length": item.get("context_window")}
            for item in parse_chatgpt_models({"models": data})
        )
        if not models:
            raise ModelDiscoveryError(
                f"{_CHATGPT_LABEL} returned no available models"
            )
        return models


class ChatGPTAppDiscoveryProvider(ModelDiscoveryProvider):
    """Account-specific SIWC public catalog, never the old Codex catalog."""

    aliases = ("chatgpt-app",)

    def __init__(self, config: Config | None = None):
        self._config = config

    def fetch(self) -> list[dict[str, Any]]:
        from ..providers.chatgpt_app import ChatGPTAppAdapter
        from ..providers.chatgpt_app_auth import SignInError

        try:
            credential = ChatGPTAppAdapter(self._config).access_token()
            if not credential.get("access_token"):
                raise SignInError("Reconnect ChatGPT app in Providers")
            models = _get_json(
                "https://api.openai.com/v1/models", "ChatGPT app catalog", rows="models",
                headers={"Authorization": f"Bearer {credential['access_token']}"},
            )
        except (SignInError, ModelDiscoveryError, httpx.HTTPError, ValueError):
            raise ModelDiscoveryError("ChatGPT app model discovery unavailable; check this connection in Providers") from None
        return _normalize({
            "id": model.get("slug"), "description": model.get("display_name"),
            "context_length": model.get("context_window"),
        } for model in models if isinstance(model, dict) and model.get("visibility") == "list")


class CodexBridgeDiscoveryProvider(ModelDiscoveryProvider):
    """Authenticated ChatGPT subscription catalog from the Codex bridge.

    Not alias-addressable on its own: :class:`ChatGPTSubscriptionDiscoveryProvider`
    delegates here when ``CODEX_BRIDGE_MODELS_URL`` is configured.
    """

    aliases = ()

    def __init__(self, url: str):
        self._url = url

    def fetch(self) -> list[dict[str, Any]]:
        try:
            data = _get_json(self._url, _CHATGPT_LABEL, rows="models", timeout=10.0)
        except ModelDiscoveryError as exc:
            if _http_status(exc) is None:
                raise
            # The bridge says what went wrong upstream.
            try:
                payload = exc.__cause__.response.json()
            except ValueError:
                payload = None
            detail = (payload.get("detail") or payload.get("error")) if isinstance(payload, dict) else None
            if not detail:
                raise
            raise ModelDiscoveryError(
                f"ChatGPT subscription model discovery failed: {str(detail).strip()}"
            ) from exc
        models = _normalize(
            {
                **item,
                "context_length": item.get("context_window"),
            }
            for item in data
            if isinstance(item, dict)
        )
        if not models:
            raise ModelDiscoveryError(
                f"{_CHATGPT_LABEL} returned no available models"
            )
        return models


class KimiCodingDiscoveryProvider(ModelDiscoveryProvider):
    """Kimi For Coding subscription catalog from its OpenAI-compatible API."""

    aliases = ("kimi", "kimi_coding", "kimi-code")
    _url = "https://api.kimi.com/coding/v1/models"

    def __init__(self, config: Config | None = None):
        self._config = config

    def _key(self) -> str:
        """The stored Kimi For Coding key; legacy env only while none is stored (TASK-1476)."""
        from ..providers.connection_secrets import ConnectionUnavailable
        from ..providers.api_key import resolve_stored_api_key
        from ..providers.bridge_keys import KimiCodingKeyAdapter

        try:
            key = resolve_stored_api_key(
                self._config, KimiCodingKeyAdapter.id, KimiCodingKeyAdapter.env_vars,
            )
        except ConnectionUnavailable as exc:
            raise ModelDiscoveryError(
                f"The stored Kimi For Coding key is unusable ({exc.code}); "
                f"reconnect it in {MODELS_SETTINGS}",
                status_code=503,
            ) from None
        if not key:
            raise ModelDiscoveryError(
                "Kimi discovery requires a Kimi For Coding key; connect it in "
                f"{MODELS_SETTINGS}",
                status_code=503,
            )
        return key

    def fetch(self) -> list[dict[str, Any]]:
        key = self._key()
        headers = {"Authorization": f"Bearer {key}", "Accept": "application/json"}
        try:
            data = _get_json(self._url, "Kimi model catalog", headers=headers)
        except ModelDiscoveryError as exc:
            if _http_status(exc) == 401:
                raise ModelDiscoveryError(
                    "Kimi rejected the Kimi For Coding key while listing models",
                    status_code=503,
                ) from exc
            raise

        # Kimi currently lists Highspeed even for BASIC subscriptions, then
        # rejects inference with 401. Hide that known-unusable choice; upgraded
        # plans keep the full catalog. A usage-read failure is non-fatal and
        # falls back to the provider's model list.
        try:
            usage = httpx.get(
                "https://api.kimi.com/coding/v1/usages",
                headers=headers,
                timeout=20.0,
            )
            usage.raise_for_status()
            usage_payload = usage.json()
            membership = (
                usage_payload.get("user", {}).get("membership", {}).get("level")
                if isinstance(usage_payload, dict)
                else None
            )
            if membership == "LEVEL_BASIC":
                data = [
                    item
                    for item in data
                    if not isinstance(item, dict)
                    or item.get("id") != "kimi-for-coding-highspeed"
                ]
        except (httpx.HTTPError, ValueError, AttributeError):
            pass

        return _normalize(data)


class OpenRouterDiscoveryProvider(ModelDiscoveryProvider):
    """OpenRouter public catalog (TASK-822) — no key needed to list models."""

    aliases = ("openrouter",)
    _url = "https://openrouter.ai/api/v1/models"

    def fetch(self) -> list[dict[str, Any]]:
        data = _get_json(self._url, "OpenRouter model catalog", headers={"Accept": "application/json"})
        # Prefer the human ``name`` over OpenRouter's long-form ``description``
        # blurbs — the dialog shows one line. _normalize keeps id/context_length.
        rows = [
            {
                "id": item.get("id"),
                "description": item.get("name") or "",
                "context_length": item.get("context_length"),
            }
            for item in data
            if isinstance(item, dict)
        ]
        return _normalize(rows)


class OllamaDiscoveryProvider(ModelDiscoveryProvider):
    """Models installed on the configured Ollama server (TASK-2047).

    ``/api/tags`` gives the list and capabilities. The context window is what
    the server will really serve, never the model's maximum; one the server
    can't report yet is marked ``context_estimated`` (TASK-3734).
    Embedding-only models are left out because they cannot chat.
    """

    aliases = ("ollama",)
    empty_hint = "No models are installed on this Ollama server. Type a model name above to download it."
    _show_limit = 40
    #: Overall time for the /api/show lookups; models past it get an estimate.
    _show_budget_s = 15.0

    def __init__(self, config: Config | None = None, access: str | None = None):
        self._config = config
        self._access = access

    def fetch(self) -> list[dict[str, Any]]:
        from .ollama.routes import ESTIMATED_CONTEXT, loaded_windows, served_window
        from ..providers.ollama import OllamaAccessError, access_server

        if self._config is None:
            raise ModelDiscoveryError("Ollama discovery needs the service config", status_code=500)
        try:
            # The access picked in the dialog decides the server (TASK-3715).
            root, headers = access_server(self._config, self._access)
        except OllamaAccessError as exc:
            raise ModelDiscoveryError(str(exc), status_code=400) from exc
        models = _get_json(
            f"{root}/api/tags", f"Ollama at {root}", rows="models", headers=headers, timeout=10.0,
            unreachable="Couldn't reach {label} ({kind}). Check the server URL in Provider accounts.",
        )

        rows: list[dict[str, Any]] = []
        shows = 0
        loaded = loaded_windows(root, headers)
        deadline = time.monotonic() + self._show_budget_s
        for item in models:
            if not isinstance(item, dict) or not item.get("name"):
                continue
            capabilities = item.get("capabilities")
            if isinstance(capabilities, list) and capabilities and "completion" not in capabilities:
                continue
            details = item.get("details") if isinstance(item.get("details"), dict) else {}
            maximum = details.get("context_length")
            maximum = maximum if isinstance(maximum, int) and maximum > 0 else None
            served = None
            if shows < self._show_limit and time.monotonic() < deadline:
                shows += 1
                served = served_window(root, headers, str(item["name"]), loaded, maximum)
            context, estimated, limit = served or (min(maximum or ESTIMATED_CONTEXT, ESTIMATED_CONTEXT), True, None)
            facts = [str(v) for v in (details.get("parameter_size"), details.get("quantization_level")) if v]
            rows.append({
                "id": item["name"],
                "description": " · ".join(facts),
                "context_length": context,
                "context_estimated": estimated,
                # The most this model can be set to (TASK-3744). A cloud model runs elsewhere.
                "context_max": None if item.get("remote_host") else limit,
                "size_bytes": item.get("size"),
                "parameters": _parameters(details.get("parameter_size")),
                "tools": isinstance(capabilities, list) and "tools" in capabilities,
                "remote": bool(item.get("remote_host")),
            })
        return _normalize(rows)


class LlamaServerDiscoveryProvider(ModelDiscoveryProvider):
    """Models the connected llama.cpp server is running (TASK-3847)."""

    aliases = ("llama-server",)
    empty_hint = "This llama.cpp server has no model loaded. Start llama-server with a model, then refresh."

    def __init__(self, config: Config | None = None):
        self._config = config

    def fetch(self) -> list[dict[str, Any]]:
        from ..providers.llama_server import LlamaServerAdapter, list_models

        root = LlamaServerAdapter(self._config).server_root() if self._config is not None else None
        if root is None:
            raise ModelDiscoveryError("Connect your llama.cpp server first.", status_code=400)
        try:
            return _normalize(list_models(root))
        except httpx.HTTPStatusError as exc:
            raise ModelDiscoveryError(
                f"llama.cpp at {root} returned HTTP {exc.response.status_code} listing models"
            ) from exc
        except httpx.HTTPError as exc:
            raise ModelDiscoveryError(
                f"Couldn't reach llama.cpp at {root} ({type(exc).__name__}). Check that llama-server is running."
            ) from exc
        except ValueError as exc:
            raise ModelDiscoveryError(f"llama.cpp at {root} returned an invalid model list") from exc


def _listing_fetcher(label: str, url: str) -> Callable[[str], tuple[bool, list[dict[str, Any]]]]:
    """Fetcher for a provider whose model list is a plain OpenAI-style ``GET``."""

    def fetch(api_key: str) -> tuple[bool, list[dict[str, Any]]]:
        try:
            response = httpx.get(url, headers={"Authorization": f"Bearer {api_key}"}, timeout=20.0)
            response.raise_for_status()
            data = response.json()["data"]
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            logger.warning("%s model list failed: %s", label, type(exc).__name__)
            return False, []
        return isinstance(data, list), data if isinstance(data, list) else []

    return fetch


def fetch_openai_api_models(api_key: str) -> tuple[bool, list[dict[str, Any]]]:
    """Fetches model list from OpenAI API."""
    from openai import OpenAI  # Import lazily
    details = []
    start = time.time()
    try:
        client = OpenAI(api_key=api_key)
    except Exception as e:  # noqa: BLE001 — reported as a failed fetch
        logger.warning("OpenAI init error: %s", e)
        return False, []
    try:
        resp = client.models.list()
        for m in resp.data:
            if 'gpt' in m.id or m.owned_by in ('openai', 'system'):
                ts = getattr(m, 'created', None)
                dt = datetime.fromtimestamp(ts, tz=UTC) if ts else None
                details.append({'id': m.id, 'created': dt})
        logger.info("OpenAI model list: %d models in %.0fms", len(details), (time.time() - start) * 1000)
        return True, details
    except Exception as e:  # noqa: BLE001 — reported as a failed fetch
        logger.warning("OpenAI fetch error: %s", e)
        return False, []


def fetch_grok_api_models(api_key: str) -> tuple[bool, list[dict[str, Any]]]:
    """Fetches model list from xAI API (Grok models)."""
    from openai import OpenAI
    details = []
    start = time.time()
    try:
        client = OpenAI(api_key=api_key, base_url="https://api.x.ai/v1")
        resp = client.models.list()
        for m in resp.data:
            # Skip image/video generation models — not usable as chat models
            if 'imagine' in m.id or 'video' in m.id:
                continue
            ts = getattr(m, 'created', None)
            dt = datetime.fromtimestamp(ts, tz=UTC) if ts else None
            prices = [getattr(m, f'{side}_text_token_price', None) for side in ('prompt', 'completion')]
            price = sum(prices) if all(isinstance(p, (int, float)) for p in prices) else None
            details.append({'id': m.id, 'created': dt, 'text_price': price})
        logger.info("xAI model list: %d models in %.0fms", len(details), (time.time() - start) * 1000)
        return True, details
    except Exception as e:  # noqa: BLE001 — reported as a failed fetch
        logger.warning("xAI API error: %s", e)
        return False, []


def fetch_anthropic_api_models(api_key: str) -> tuple[bool, list[dict[str, Any]]]:
    """Fetch Claude model list from the Anthropic API.

    Used to populate the Claude Code bridge's model picker — the bridge
    has no model fallback, so users need to see a real, live list of SDK
    IDs to choose from.
    """
    try:
        from anthropic import Anthropic  # lazy import
    except Exception as e:  # noqa: BLE001 — reported as a failed fetch
        logger.warning("Anthropic SDK import error: %s", e)
        return False, []

    details: list[dict[str, Any]] = []
    start = time.time()
    try:
        client = Anthropic(api_key=api_key)
        # SDK exposes models.list() which paginates. Cap at a couple pages
        # in case Anthropic ever adds many — 100 is plenty for the picker.
        page = client.models.list(limit=100)
        for m in getattr(page, "data", []) or []:
            mid = getattr(m, "id", None)
            if not mid:
                continue
            display = getattr(m, "display_name", "") or ""
            created_at = getattr(m, "created_at", None)
            entry: dict[str, Any] = {
                "id": mid,
                "description": display,
                "created": created_at,
            }
            # The API reports the real input window; keep it so the Add Model
            # dialog never asks the user to type a number we already have.
            max_input = getattr(m, "max_input_tokens", None)
            if isinstance(max_input, int) and not isinstance(max_input, bool) and max_input > 0:
                entry["context_length"] = max_input
            details.append(entry)
        logger.info("Anthropic model list: %d models in %.0fms", len(details), (time.time() - start) * 1000)
        return True, details
    except Exception as e:  # noqa: BLE001 — reported as a failed fetch
        logger.warning("Anthropic API error: %s", e)
        return False, []


def picker_rows(provider: str, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Discovered rows as the Add model window lists them (TASK-4234).

    Each row gets a readable ``name``, and ``description`` stays only when it
    says more than the name. A Claude model and its ``[1m]`` id are one row when
    both run at the same size; the dropped id is kept in ``aliases``, so the
    window still knows the model is already added under it.
    """
    from ..media.models import display_name, spaced_gpt

    provider_key = provider.strip().lower()
    local = provider_key in (*OllamaDiscoveryProvider.aliases, *LlamaServerDiscoveryProvider.aliases)
    claude = provider_key in ("claude", "claude-code", "anthropic")
    sizes = {row["id"]: row.get("context_length") for row in rows}

    out: list[dict[str, Any]] = []
    for row in rows:
        model_id, blurb = row["id"], row.get("description") or ""
        base = model_id.removesuffix(CLAUDE_CODE_1M_SUFFIX) if claude else model_id
        is_twin = base != model_id and base in sizes
        if is_twin and sizes[base] == sizes[model_id]:
            continue
        if local:
            name = model_id
        elif claude:
            listed, blurb = blurb.split(" · ")[0].strip(), ""
            name = listed if listed and listed != base else display_name(base)
            if is_twin:
                name += " (1M)"
        elif provider_key in OpenRouterDiscoveryProvider.aliases:
            # Listed as "Vendor: Model".
            name, blurb = spaced_gpt(blurb.split(": ", 1)[-1].strip()) or display_name(model_id.split("/")[-1]), ""
        else:
            name = display_name(model_id)
            if spaced_gpt(blurb).lower() in name.lower():
                blurb = ""
        shown = {**row, "name": name, "description": blurb}
        twin = f"{model_id}{CLAUDE_CODE_1M_SUFFIX}"
        if claude and twin in sizes and sizes[twin] == sizes[model_id]:
            shown["aliases"] = [twin]
        out.append(shown)
    return out


def empty_hint(provider: str) -> str | None:
    """Provider-specific guidance for an empty catalog, if it has any."""
    provider_key = provider.strip().lower()
    for adapter in _providers():
        if provider_key in adapter.aliases:
            return getattr(adapter, "empty_hint", None)
    return None


def _providers(config: Config | None = None, access: str | None = None) -> tuple[ModelDiscoveryProvider, ...]:
    return (
        ClaudeSubscriptionDiscoveryProvider(),
        ChatGPTSubscriptionDiscoveryProvider(config),
        ChatGPTAppDiscoveryProvider(config),
        OpenAIDiscoveryProvider(
            aliases=("openai",),
            label="openai",
            fetcher=fetch_openai_api_models,
            key_envs=("OPENAI_API_KEY",),
            provider_id="openai-api",
            config=config,
            missing_key_message="OpenAI discovery requires a connected OpenAI API key",
        ),
        ExistingFetcherProvider(
            aliases=("grok", "xai"),
            label="Grok",
            fetcher=fetch_grok_api_models,
            key_envs=("XAI_API_KEY", "LLM_BAWT_XAI_API_KEY"),
            provider_id="xai",
            config=config,
            config_attr="XAI_API_KEY",
            missing_key_message="Grok discovery requires a connected xAI API key",
        ),
        AnthropicDiscoveryProvider(
            aliases=("anthropic", "claude-code"),
            label="Anthropic",
            fetcher=fetch_anthropic_api_models,
            key_envs=("LLM_BAWT_ANTHROPIC_API_KEY", "ANTHROPIC_API_KEY"),
            provider_id="anthropic-api",
            config=config,
            missing_key_message=(
                "Anthropic discovery requires a connected Anthropic API key "
                "(Claude subscription OAuth does not authenticate /v1/models)."
            ),
        ),
        KimiCodingDiscoveryProvider(config),
        ExistingFetcherProvider(
            aliases=("moonshot",),
            label="Moonshot",
            fetcher=_listing_fetcher("Moonshot", "https://api.moonshot.ai/v1/models"),
            key_envs=("MOONSHOT_API_KEY", "LLM_BAWT_MOONSHOT_API_KEY"),
            provider_id="moonshot",
            config=config,
            missing_key_message="Moonshot discovery requires a connected Moonshot key",
        ),
        ExistingFetcherProvider(
            aliases=("zai",),
            label="Z.AI",
            fetcher=_listing_fetcher("Z.AI", "https://api.z.ai/api/paas/v4/models"),
            key_envs=("ZAI_API_KEY", "Z_AI_API_KEY"),
            provider_id="zai",
            config=config,
            missing_key_message="Z.AI discovery requires a connected Z.AI key",
        ),
        OpenRouterDiscoveryProvider(),
        OllamaDiscoveryProvider(config, access),
        LlamaServerDiscoveryProvider(config),
    )


def discover_models(
    provider: str, config: Config | None = None, access: str | None = None
) -> list[dict[str, Any]]:
    """Resolve a provider alias and return its normalized live catalog.

    ``access`` picks the access path for providers with one server per access (Ollama).
    """

    provider_key = provider.strip().lower()
    for adapter in _providers(config, access):
        if provider_key in adapter.aliases:
            return adapter.fetch()
    supported = sorted(alias for adapter in _providers() for alias in adapter.aliases)
    raise ModelDiscoveryError(
        f"Unknown provider '{provider}'. Use {', '.join(supported)}.",
        status_code=400,
    )
