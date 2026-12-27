"""Normalized model endpoint catalog and harness-aware dispatch resolver."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

from sqlalchemy import Engine, text

from . import claude_accounts
from .providers.account_numbers import api_key_path, is_extra_key_path


def _is_extra_account_path(key: str) -> bool:
    """Paid by a second or later Claude account or API key."""
    return claude_accounts.is_extra_account_path(key) or is_extra_key_path(key)


def _first_key_path(key: str) -> str:
    """The path as named for the provider's first API key."""
    found = api_key_path(key)
    return found[0] if found else key


def _without_extra_accounts(endpoints):
    """Drop endpoints of later Claude accounts (TASK-3033) and API keys (TASK-4548).

    Those are only reached by exact endpoint (a bot pins one). A bare model key
    keeps resolving to what it did before the account or key was added.
    """
    return tuple(
        endpoint for endpoint in endpoints
        if not _is_extra_account_path(endpoint.access_path.key)
    ) or tuple(endpoints)


class ModelResolutionError(ValueError):
    """Base error for normalized model resolution."""


class ModelNotFoundError(ModelResolutionError):
    """Raised when a model/endpoint reference is unknown."""


class AmbiguousModelError(ModelResolutionError):
    """Raised when a model has multiple viable endpoints without enough context."""


class IncompatibleModelError(ModelResolutionError):
    """Raised when an endpoint cannot be driven by the requested harness."""


def resolve_model_config(
    config: Any,
    ref: str | int,
    harness: str | None = None,
    default: Any = None,
) -> Any:
    """Use Config.resolve_model with a compatibility path for test/legacy configs."""
    resolver = getattr(config, "resolve_model", None)
    if callable(resolver):
        return resolver(ref, harness=harness, default=default)
    return (
        getattr(config, "defined_models", {}).get("models", {}).get(str(ref), default)
    )


def bot_model_ref(config: Any, bot: Any) -> str | None:
    """Return a bot's canonical endpoint ref, with legacy alias fallback.

    Normalized profiles bind a bot to ``endpoint_id``.  The mirrored
    ``default_model`` is only a model key and can be ambiguous when that model
    has multiple access paths, so runtime routing must prefer the endpoint.
    """
    endpoint_id = getattr(bot, "endpoint_id", None)
    if endpoint_id is not None:
        ensure_catalog = getattr(config, "ensure_model_catalog", None)
        catalog = ensure_catalog() if callable(ensure_catalog) else None
        if catalog is not None:
            endpoint = catalog.resolve_endpoint(
                endpoint_id,
                harness=getattr(bot, "harness", None),
            )
            return endpoint.ref
    return getattr(bot, "default_model", None)


# Common provider long-context pricing boundary (input tokens). Crossing it can
# reprice every token in the request, not only the excess. Display-only.
DEFAULT_PRICING_THRESHOLD = 200_000


def effective_pricing_threshold(stored: int | None) -> int | None:
    """Catalog value -> warning threshold: unset = default, 0 = disabled."""
    if stored is None:
        return DEFAULT_PRICING_THRESHOLD
    return stored if stored > 0 else None


@dataclass(frozen=True)
class ModelIdentity:
    id: int
    key: str
    vendor: str
    display_name: str
    description: str | None = None
    default_context_window: int | None = None
    default_tool_support: str | None = None
    compact_threshold: int | None = None
    pricing_threshold: int | None = None


@dataclass(frozen=True)
class AccessPath:
    id: int
    key: str
    vendor: str
    protocol: str
    base_url: str | None
    auth_mechanism: str
    engine_kind: str | None = None
    system_prompt_overrides: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ModelEndpoint:
    id: int
    model: ModelIdentity
    access_path: AccessPath
    upstream_model_id: str | None
    serving_config: Mapping[str, Any] = field(default_factory=dict)
    context_window_override: int | None = None
    tool_support_override: str | None = None
    pricing: Mapping[str, Any] | None = None

    @property
    def ref(self) -> str:
        return f"{self.model.key}@{self.access_path.key}"


class ProtocolCompatibility:
    """Single source of truth for harness/access-path compatibility."""

    HARNESS_PROTOCOLS: Mapping[str, str] = {
        "chat": "chat-completions",
        "codex": "responses",
        "claude-code": "anthropic-messages",
        "claude-proxy": "anthropic-messages",
        # TASK-1726: the app's own background (maintenance) clients. Served by
        # ``service.background_clients``; never a subscription OAuth path.
        "background": "chat-completions",
    }
    # TASK-2046: harnesses that are internal clients, not a bot's runtime.
    NON_BOT_RUNTIME_HARNESSES = frozenset({"background"})
    BACKGROUND_PROTOCOLS = frozenset(
        {"anthropic-messages", "chat-completions", "responses"}
    )
    BACKGROUND_AUTH = frozenset({"api-key", "none", "configured"})
    # TASK-3175: chat bots also run on Messages paths reached with a key (or
    # none): Anthropic API, Z.AI, Moonshot, OpenRouter, local. Subscription
    # OAuth stays agent-bridge only.
    CHAT_EXTRA_PROTOCOLS = frozenset({"anthropic-messages"})
    PROXY_TARGETS = frozenset(
        {"anthropic-messages", "chat-completions", "responses"}
    )

    @classmethod
    def normalize_harness(cls, harness: str | None) -> str | None:
        value = (harness or "").strip().lower()
        return value or None

    @classmethod
    def is_compatible(cls, harness: str | None, access_path: AccessPath) -> bool:
        normalized = cls.normalize_harness(harness)
        if normalized is None:
            return True
        if normalized not in cls.HARNESS_PROTOCOLS:
            return False
        if normalized == "claude-code":
            return (
                access_path.vendor == "anthropic"
                and access_path.protocol == "anthropic-messages"
                and (
                    _first_key_path(access_path.key) == "anthropic-api"
                    or claude_accounts.is_claude_account_path(access_path.key)
                )
            )
        if normalized == "claude-proxy":
            # Eligibility must use the same provider decision as dispatch:
            # a supported protocol alone does not give the bridge an adapter.
            return (
                access_path.vendor != "anthropic"
                and access_path.protocol in cls.PROXY_TARGETS
                and ModelCatalog._provider_prefix(access_path) is not None
            )
        if normalized == "background":
            return (
                access_path.protocol in cls.BACKGROUND_PROTOCOLS
                and access_path.auth_mechanism in cls.BACKGROUND_AUTH
            )
        if normalized == "codex":
            # The Codex bridge owns ChatGPT subscription OAuth. Standard
            # Responses providers (including OpenAI platform API keys) run
            # through the Claude bridge's provider proxy instead.
            return access_path.key == "openai-oauth"
        if normalized == "chat" and access_path.protocol in cls.CHAT_EXTRA_PROTOCOLS:
            return access_path.auth_mechanism in cls.BACKGROUND_AUTH
        return cls.HARNESS_PROTOCOLS[normalized] == access_path.protocol

    @classmethod
    def bot_harnesses(cls, access_path: AccessPath) -> list[str]:
        """Bot runtimes this route can serve, so pickers use the same rule."""
        return [
            harness for harness in cls.HARNESS_PROTOCOLS
            if harness not in cls.NON_BOT_RUNTIME_HARNESSES
            and cls.is_compatible(harness, access_path)
        ]


class ModelCatalog:
    """Immutable, indexed endpoint catalog with harness-aware resolution."""

    def __init__(self, endpoints: Iterable[ModelEndpoint] = ()) -> None:
        endpoint_list = tuple(endpoints)
        self._by_id = {endpoint.id: endpoint for endpoint in endpoint_list}
        self._by_ref = {endpoint.ref: endpoint for endpoint in endpoint_list}
        by_model: dict[str, list[ModelEndpoint]] = {}
        for endpoint in endpoint_list:
            by_model.setdefault(endpoint.model.key, []).append(endpoint)
        self._by_model = {key: tuple(rows) for key, rows in by_model.items()}
        self._endpoints = endpoint_list

    def __len__(self) -> int:
        return len(self._endpoints)

    def model_keys(self) -> tuple[str, ...]:
        return tuple(sorted(self._by_model))

    def endpoints(self, harness: str | None = None) -> tuple[ModelEndpoint, ...]:
        if harness is None:
            return self._endpoints
        return tuple(
            endpoint
            for endpoint in self._endpoints
            if ProtocolCompatibility.is_compatible(harness, endpoint.access_path)
        )

    def endpoint_by_ref(self, ref: str | None) -> ModelEndpoint | None:
        """Exact ``model@access_path`` lookup — never guesses from a bare model key."""
        return self._by_ref.get(str(ref or "").strip())

    def resolve_endpoint(
        self,
        ref: str | int | ModelEndpoint,
        harness: str | None = None,
    ) -> ModelEndpoint:
        if isinstance(ref, ModelEndpoint):
            candidates = (ref,)
        elif isinstance(ref, int):
            endpoint = self._by_id.get(ref)
            if endpoint is None:
                raise ModelNotFoundError(f"Unknown model endpoint id: {ref}")
            candidates = (endpoint,)
        else:
            normalized = str(ref or "").strip()
            if not normalized:
                raise ModelNotFoundError("Model reference is empty")
            endpoint = self._by_ref.get(normalized)
            if endpoint is None and normalized.isdigit():
                endpoint = self._by_id.get(int(normalized))
            candidates = (
                (endpoint,)
                if endpoint is not None
                else self._by_model.get(normalized, ())
            )
            if not candidates:
                raise ModelNotFoundError(f"Unknown model reference: {normalized}")

        compatible = tuple(
            endpoint
            for endpoint in candidates
            if ProtocolCompatibility.is_compatible(harness, endpoint.access_path)
        )
        if not compatible:
            requested = (
                ProtocolCompatibility.normalize_harness(harness) or "unspecified"
            )
            raise IncompatibleModelError(
                f"Model reference {ref!r} has no endpoint compatible with harness={requested}"
            )
        if len(compatible) > 1:
            compatible = _without_extra_accounts(compatible)
        if len(compatible) > 1 and ProtocolCompatibility.normalize_harness(harness) == "chat":
            # A bare model key served both ways keeps meaning its
            # chat-completions route, as before Messages paths joined chat.
            primary = tuple(e for e in compatible if e.access_path.protocol == "chat-completions")
            compatible = primary or compatible
        if len(compatible) > 1:
            refs = ", ".join(endpoint.ref for endpoint in compatible)
            raise AmbiguousModelError(
                f"Model reference {ref!r} is ambiguous ({refs}); pass harness or endpoint ref"
            )
        return compatible[0]

    def resolve(
        self,
        ref: str | int | ModelEndpoint,
        harness: str | None = None,
    ) -> dict[str, Any]:
        endpoint = self.resolve_endpoint(ref, harness=harness)
        return self._dispatch_config(endpoint, harness=harness)

    def compatibility_mapping(self) -> dict[str, dict[str, Any]]:
        """Legacy alias map for iteration-only callers during the cutover."""
        result: dict[str, dict[str, Any]] = {}
        for key, endpoints in self._by_model.items():
            if len(endpoints) > 1 and len(_without_extra_accounts(endpoints)) == 1:
                # A bare model key keeps meaning the first account or key.
                result[key] = self._dispatch_config(_without_extra_accounts(endpoints)[0], harness=None)
                for endpoint in endpoints:
                    if _is_extra_account_path(endpoint.access_path.key):
                        result[endpoint.ref] = self._dispatch_config(endpoint, harness=None)
            elif len(endpoints) == 1:
                result[key] = self._dispatch_config(endpoints[0], harness=None)
            else:
                for endpoint in endpoints:
                    result[endpoint.ref] = self._dispatch_config(endpoint, harness=None)
        return result

    @staticmethod
    def _provider_prefix(access_path: AccessPath) -> str | None:
        if access_path.key == "openai-oauth":
            return "openai_chatgpt"
        if access_path.key == "openai-chatgpt-app":
            return "chatgpt_app"
        if _first_key_path(access_path.key) == "openai-responses":
            return "openai"
        if access_path.vendor == "xai":
            return "xai"
        if access_path.vendor == "zai":
            return "zai"
        if access_path.vendor == "moonshot":
            return "moonshot"
        if access_path.vendor == "kimi":
            return "kimi_coding"
        if access_path.vendor == "openrouter":
            # Upstream ids themselves contain slashes (qwen/qwen3-coder);
            # the bridge splits on the FIRST slash only, so nesting is safe.
            return "openrouter"
        if access_path.vendor == "local" and access_path.protocol == "anthropic-messages":
            # Ollama / llama-server native Anthropic surface (LocalAdapter).
            # The chat-completions local paths (ollama/llama-cpp/vllm engine
            # kinds) are served by the app's own clients, not the proxy.
            return "local"
        return None

    @classmethod
    def _dispatch_config(
        cls,
        endpoint: ModelEndpoint,
        harness: str | None,
    ) -> dict[str, Any]:
        normalized_harness = ProtocolCompatibility.normalize_harness(harness)
        compat_extra = endpoint.serving_config.get("compat_extra")
        config = dict(compat_extra) if isinstance(compat_extra, dict) else {}
        for key, value in endpoint.serving_config.items():
            if key != "compat_extra":
                config[key] = value

        upstream = endpoint.upstream_model_id
        concrete_model = upstream
        backend: str | None = None
        if endpoint.access_path.engine_kind == "llama-cpp":
            model_type = "gguf"
        elif endpoint.access_path.engine_kind in {"vllm", "ollama"}:
            model_type = endpoint.access_path.engine_kind
        elif endpoint.access_path.vendor == "xai":
            model_type = "grok"
        elif endpoint.access_path.vendor == "openai":
            model_type = "openai"
        elif endpoint.access_path.vendor == "anthropic":
            model_type = "claude-code"
        else:
            model_type = "openai-compatible"

        if normalized_harness is None:
            prefix = cls._provider_prefix(endpoint.access_path)
            if prefix and upstream and endpoint.access_path.protocol != "chat-completions":
                concrete_model = f"{prefix}/{upstream}"
        elif normalized_harness == "codex":
            model_type = "agent_backend"
            backend = "codex"
        elif normalized_harness in {"claude-code", "claude-proxy"}:
            model_type = "claude-code"
            backend = "claude-code"
            prefix = cls._provider_prefix(endpoint.access_path)
            if prefix and upstream:
                concrete_model = f"{prefix}/{upstream}"
        elif normalized_harness == "chat":
            if endpoint.access_path.engine_kind == "llama-cpp":
                model_type = "gguf"
            elif endpoint.access_path.engine_kind in {"vllm", "ollama"}:
                model_type = endpoint.access_path.engine_kind
            elif endpoint.access_path.vendor == "xai":
                model_type = "grok"
            elif endpoint.access_path.vendor == "openai":
                model_type = "openai"
            if endpoint.access_path.protocol == "anthropic-messages":
                model_type = "anthropic-messages"
        elif normalized_harness == "background":
            if endpoint.access_path.protocol == "anthropic-messages":
                model_type = "anthropic-messages"

        config.update(
            {
                "type": model_type,
                "model_id": concrete_model,
                "endpoint_id": endpoint.id,
                "model_key": endpoint.model.key,
                "access_path": endpoint.access_path.key,
                "access_vendor": endpoint.access_path.vendor,
                # TASK-1295: the bridge checks a proxy turn's model prefix
                # against this, the same rule that built ``model_id``.
                "access_path_provider": cls._provider_prefix(endpoint.access_path),
                "protocol": endpoint.access_path.protocol,
                "base_url": endpoint.access_path.base_url,
                "auth_mechanism": endpoint.access_path.auth_mechanism,
                "engine_kind": endpoint.access_path.engine_kind,
                "harness": normalized_harness,
                "upstream_model_id": upstream,
            }
        )
        if backend:
            config["backend"] = backend
        provider_system_prompt = endpoint.access_path.system_prompt_overrides.get(
            normalized_harness or ""
        )
        if isinstance(provider_system_prompt, str) and provider_system_prompt.strip():
            config["provider_system_prompt"] = provider_system_prompt.strip()
        if endpoint.model.description:
            config["description"] = endpoint.model.description
        context_window = (
            endpoint.context_window_override or endpoint.model.default_context_window
        )
        if context_window is not None:
            config["context_window"] = context_window
        if endpoint.model.compact_threshold is not None:
            config["compact_threshold"] = endpoint.model.compact_threshold
        pricing_threshold = effective_pricing_threshold(endpoint.model.pricing_threshold)
        if pricing_threshold is not None:
            config["pricing_threshold"] = pricing_threshold
        tool_support = (
            endpoint.tool_support_override or endpoint.model.default_tool_support
        )
        if tool_support is not None:
            config["tool_support"] = tool_support
        if endpoint.pricing is not None:
            config["pricing"] = dict(endpoint.pricing)
        return config


class ModelCatalogStore:
    """Load the normalized catalog from PostgreSQL in one query."""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    def load(self) -> ModelCatalog:
        with self.engine.connect() as conn:
            rows = (
                conn.execute(
                    text("""
                SELECT
                    e.id AS endpoint_id,
                    e.upstream_model_id,
                    e.serving_config,
                    e.context_window_override,
                    e.tool_support_override,
                    e.pricing,
                    m.id AS model_id,
                    m.key AS model_key,
                    m.vendor AS model_vendor,
                    m.display_name,
                    m.description,
                    m.default_context_window,
                    m.default_tool_support,
                    m.compact_threshold,
                    m.pricing_threshold,
                    a.id AS access_path_id,
                    a.key AS access_path_key,
                    a.vendor AS access_vendor,
                    a.protocol,
                    a.base_url,
                    a.auth_mechanism,
                    a.engine_kind,
                    a.system_prompt_overrides
                FROM model_endpoints e
                JOIN models m ON m.id = e.model_id
                JOIN access_paths a ON a.id = e.access_path_id
                ORDER BY m.key, a.key
            """)
                )
                .mappings()
                .all()
            )

        endpoints = []
        for row in rows:
            model = ModelIdentity(
                id=int(row["model_id"]),
                key=row["model_key"],
                vendor=row["model_vendor"],
                display_name=row["display_name"],
                description=row["description"],
                default_context_window=row["default_context_window"],
                default_tool_support=row["default_tool_support"],
                compact_threshold=row["compact_threshold"],
                pricing_threshold=row.get("pricing_threshold"),
            )
            access_path = AccessPath(
                id=int(row["access_path_id"]),
                key=row["access_path_key"],
                vendor=row["access_vendor"],
                protocol=row["protocol"],
                base_url=row["base_url"],
                auth_mechanism=row["auth_mechanism"],
                engine_kind=row["engine_kind"],
                system_prompt_overrides=row["system_prompt_overrides"] or {},
            )
            endpoints.append(
                ModelEndpoint(
                    id=int(row["endpoint_id"]),
                    model=model,
                    access_path=access_path,
                    upstream_model_id=row["upstream_model_id"],
                    serving_config=row["serving_config"] or {},
                    context_window_override=row["context_window_override"],
                    tool_support_override=row["tool_support_override"],
                    pricing=row["pricing"],
                )
            )
        return ModelCatalog(endpoints)
