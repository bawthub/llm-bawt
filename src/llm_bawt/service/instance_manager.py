"""LLM client and bot instance management mixin.

Extracted from background_service.py — handles model resolution,
LLMBawt caching, memory clients, and background client lifecycle.
"""

from __future__ import annotations

from typing import Any

from ..bot_types import agent_backend_for_model_def
from ..bots import BotManager
from ..model_catalog import (
    ModelNotFoundError,
    ModelResolutionError,
    bot_model_ref,
    resolve_model_config,
)
from ..utils.bot_identity import optional_default_bot_id
from .logging import get_service_logger

log = get_service_logger(__name__)

# Health row raised while background jobs run on the backup because the
# configured maintenance model can't be served (TASK-3470).
MISSING_PRIMARY_ROW = "maintenance_model"


class InstanceManagerMixin:
    """Mixin providing model/bot instance management for BackgroundService."""

    def _on_model_unloaded(self, model_alias: str):
        """Called when a model is unloaded - clears related caches."""
        log.debug(f"Model '{model_alias}' unloaded - clearing caches")

        with self._bg_client_lock:
            self._client_cache.pop(model_alias, None)
            keys_to_remove = [key for key in self._llm_bawt_cache if key[0] == model_alias]
            for key in keys_to_remove:
                del self._llm_bawt_cache[key]
            self._invalidate_chat_build(model_alias=model_alias)

        log.debug(f"Cleared {len(keys_to_remove)} cached instances for model '{model_alias}'")

    def invalidate_bot_instances(self, bot_id: str) -> int:
        """Invalidate cached ServiceLLMBawt instances for a bot across models/users."""
        normalized_bot_id = (bot_id or "").strip().lower()
        if not normalized_bot_id:
            return 0
        with self._bg_client_lock:
            keys_to_remove = [key for key in self._llm_bawt_cache if key[1] == normalized_bot_id]
            for key in keys_to_remove:
                del self._llm_bawt_cache[key]
            self._invalidate_chat_build(bot_id=normalized_bot_id)
        if keys_to_remove:
            log.debug(
                "Cleared %s cached instances for bot '%s'",
                len(keys_to_remove),
                normalized_bot_id,
            )
        return len(keys_to_remove)

    def _invalidate_chat_build(self, *, bot_id: str | None = None, model_alias: str | None = None) -> None:
        """Under the cache-state lock, revoke a matching in-flight publication."""
        key = getattr(self, "_chat_build_key", None)
        if key is not None and (bot_id is None or key[1] == bot_id) and (model_alias is None or key[0] == model_alias):
            self._chat_build_key = None

    def _clear_chat_cache(self) -> int:
        """Clear instances and revoke publication, under the cache-state lock."""
        cleared = len(self._llm_bawt_cache)
        self._llm_bawt_cache.clear()
        self._invalidate_chat_build()
        return cleared

    def invalidate_all_instances(self) -> int:
        """Invalidate all cached ServiceLLMBawt instances."""
        with self._bg_client_lock:
            cleared = self._clear_chat_cache()
        if cleared:
            log.debug("Cleared all cached instances (%s)", cleared)
        return cleared

    def invalidate_model_catalog(self) -> int:
        """Retire cache entries, not clients still held by in-flight requests."""
        with self._bg_client_lock:
            self._catalog_generation = getattr(self, "_catalog_generation", 0) + 1
            cleared = self._clear_chat_cache()
            self._client_cache.clear()
            self._bg_client_cache.clear()
        return cleared

    def clear_session_model_overrides(self, bot_id: str | None = None, user_id: str | None = None) -> int:
        """Clear session model overrides, optionally scoped by bot and/or user."""
        normalized_bot = (bot_id or "").strip().lower() if bot_id is not None else None
        normalized_user = (user_id or "").strip() if user_id is not None else None

        with self._bg_client_lock:
            keys_to_remove = [
                key for key in self._session_model_overrides
                if (normalized_bot is None or key[0] == normalized_bot)
                and (normalized_user is None or key[1] == normalized_user)
            ]
            for key in keys_to_remove:
                del self._session_model_overrides[key]

        if keys_to_remove:
            scope = []
            if normalized_bot is not None:
                scope.append(f"bot={normalized_bot}")
            if normalized_user is not None:
                scope.append(f"user={normalized_user}")
            detail = " ".join(scope) if scope else "all sessions"
            log.info("Cleared %s session model override(s) for %s", len(keys_to_remove), detail)

        return len(keys_to_remove)

    def _load_available_models(self):
        """Load list of available models from config.

        Builds the canonical model catalog for the service:
        1. All models from models.yaml / DB
        2. Virtual model aliases for agent-backend bots
        3. A mapping from bot slug → backend model for agent-backend bots
           (stored separately — does NOT mutate bot objects)
        """
        models = self.config.defined_models.get("models", {})
        # Built here and assigned below: running turns read both during a reload.
        available = list(models.keys())

        # Agent-backend bot → virtual model mapping (no bot mutation)
        agent_backend_models: dict[str, str] = {}

        bot_manager = BotManager(self.config)
        for bot in bot_manager.list_bots():
            backend_name = getattr(bot, "agent_backend", None)
            if not backend_name:
                continue
            backend_config = getattr(bot, "agent_backend_config", {}) or {}
            # Register the virtual model definition if not already a real model
            if backend_name not in models:
                models[backend_name] = {
                    "type": "agent_backend",
                    "backend": backend_name,
                    "bot_config": backend_config,
                    "tool_support": "none",
                }
                if backend_name not in available:
                    available.append(backend_name)
                log.info(
                    "Registered virtual model '%s' for agent backend (bot=%s)",
                    backend_name,
                    bot.slug,
                )
            # Track the mapping without mutating the bot object
            agent_backend_models[bot.slug] = backend_name
        self._available_models = available
        self._agent_backend_models: dict[str, str] = agent_backend_models

        # Resolve default model: bot default → config default → first available
        # TASK-2404: a botless install (before first-run setup) has no default.
        default_slug = self._default_bot_override or optional_default_bot_id(self.config)
        # A deleted default counts as none too: raising here stops the app from starting.
        default_bot = bot_manager.get_bot(default_slug) if default_slug else None
        if default_bot:
            backend_name = self._agent_backend_models.get(default_bot.slug)
            if backend_name:
                # Agent default bot: prefer its real catalog model when it
                # resolves to a compatible entry; else the virtual alias.
                default_alias = bot_model_ref(self.config, default_bot)
                # Canonical endpoint refs (``model@access-path``) are valid
                # resolver inputs even when the compatibility model list exposes
                # only the unqualified key. Catalog resolution is authoritative.
                try:
                    resolved_backend = agent_backend_for_model_def(
                        resolve_model_config(
                            self.config,
                            default_alias,
                            harness=getattr(default_bot, "harness", None),
                            default={},
                        )
                    )
                except Exception:  # noqa: BLE001
                    resolved_backend = None
                if default_alias and resolved_backend == backend_name:
                    self._default_model = default_alias
                else:
                    self._default_model = backend_name
            elif default_bot.default_model and default_bot.default_model in self._available_models:
                self._default_model = default_bot.default_model
        if not self._default_model:
            config_default = getattr(self.config, "DEFAULT_MODEL_ALIAS", None)
            if config_default and config_default in self._available_models:
                self._default_model = config_default
        if not self._default_model and self._available_models:
            self._default_model = self._available_models[0]

        log.debug(
            "Loaded %d models (default=%s, agent_backends=%s)",
            len(self._available_models), self._default_model,
            list(self._agent_backend_models.values()),
        )

    def _resolve_request_model(
        self,
        requested_model: str | None,
        bot_id: str,
        local_mode: bool,
    ) -> tuple[str, list[str]]:
        """Resolve the model alias for a request.

        This is the single authoritative resolution point. The CLI in service
        mode sends only the user's explicit --model (or None).

        Priority:
        1. Agent-backend bots are locked to their backend model
        2. Explicit requested model (if available on service)
        3. Bot's default_model (from bot_profiles DB)
        4. Service default model
        5. First available model (with warning)

        Returns:
            Tuple of (resolved_model_alias, list_of_warnings)
        """
        warnings: list[str] = []
        bot_manager = BotManager(self.config)
        bot = bot_manager.get_bot(bot_id) or bot_manager.get_default_bot()

        # 1. Agent-backend bots are locked to their bot-configured model.
        #    Prefer the REAL catalog alias from bot.default_model (canonical
        #    model identity — shows the actual model in turn logs / SSE /
        #    task attribution).  Fall back to the legacy virtual backend
        #    alias (e.g. 'claude-code') only when default_model is missing
        #    or incompatible.
        backend_name = self._agent_backend_models.get(bot.slug if bot else bot_id)
        if backend_name:
            if requested_model and requested_model != backend_name:
                warnings.append(
                    f"Bot '{bot_id}' uses agent backend; ignoring requested model '{requested_model}'"
                )
            try:
                default_alias = bot_model_ref(self.config, bot) if bot else None
            except Exception:  # noqa: BLE001
                default_alias = getattr(bot, "default_model", None) if bot else None
            # ``bot_model_ref`` deliberately returns the canonical endpoint
            # ref, which need not exist in the legacy compatibility key list.
            try:
                resolved_backend = agent_backend_for_model_def(
                    resolve_model_config(
                        self.config,
                        default_alias,
                        harness=getattr(bot, "harness", None),
                        default={},
                    )
                )
            except Exception:  # noqa: BLE001
                resolved_backend = None
            if default_alias and resolved_backend == backend_name:
                return default_alias, warnings
            log.warning(
                "Agent bot '%s' has missing/incompatible default_model=%r for "
                "backend '%s'; falling back to virtual alias '%s'. Set the "
                "bot's Model to a %s catalog entry.",
                bot_id, default_alias, backend_name, backend_name, backend_name,
            )
            if backend_name in self._available_models:
                return backend_name, warnings

        # 2. Explicit requested model
        model = requested_model.strip() if requested_model else None
        if model:
            if resolve_model_config(
                self.config, model, harness=getattr(bot, "harness", None), default=None,
            ) is not None:
                return model, warnings
            # Requested model not available — fall through with warning
            warnings.append(f"Model '{model}' not available on service")

        # 3. Bot's pinned endpoint (or legacy default_model without a pin).
        #    A multi-endpoint model's bare key is absent from the compatibility
        #    map, so checking only default_model silently selects the service
        #    default instead. Never fall back to a different provider for a
        #    broken pin; catalog resolution must fail visibly.
        if bot and getattr(bot, "endpoint_id", None) is not None:
            ensure_catalog = getattr(self.config, "ensure_model_catalog", None)
            if not callable(ensure_catalog) or ensure_catalog() is None:
                raise ValueError(f"No model catalog available for bot '{bot_id}' endpoint pin")
            bot_default = bot_model_ref(self.config, bot)
            if warnings:
                warnings[-1] += f", using bot default '{bot_default}'"
            return bot_default, warnings
        if bot and bot.default_model and bot.default_model in self._available_models:
            if warnings:
                warnings[-1] += f", using bot default '{bot.default_model}'"
            return bot.default_model, warnings

        # 4. Service default model
        if self._default_model and self._default_model in self._available_models:
            if warnings:
                warnings[-1] += f", using service default '{self._default_model}'"
            return self._default_model, warnings

        # 5. First available
        if self._available_models:
            fallback = self._available_models[0]
            msg = f"No preferred model available, using '{fallback}'"
            log.warning(msg)
            warnings.append(msg)
            return fallback, warnings

        raise ValueError("No models available on service.")

    def get_memory_client(self, bot_id: str, user_id: str | None = None):
        """Get or create memory client for a bot/user pair."""
        cache_key = (bot_id, user_id)

        cached = self._memory_clients.get(cache_key)
        if cache_key in self._memory_clients:
            return cached

        with self._memory_clients_lock:
            if cache_key in self._memory_clients:
                return self._memory_clients[cache_key]
            try:
                from ..memory.client import get_memory_client
                self._memory_clients[cache_key] = get_memory_client(
                    config=self.config,
                    bot_id=bot_id,
                    user_id=user_id,
                )
                log.memory_operation("client_init", bot_id, details="MemoryClient created")
            except Exception as e:
                log.warning(f"Memory client unavailable for {bot_id}: {e}")
                self._memory_clients[cache_key] = None
            return self._memory_clients[cache_key]

    def _get_llm_bawt(self, model_alias: str, bot_id: str, user_id: str, local_mode: bool = False,
                      *, pinned: bool = False):
        """Run the serialized cached lookup from a synchronous worker.

        The caller gets its own copy for the turn (``for_turn``), never the
        cached instance, so turns running at the same time can't mix.

        ``pinned`` uses exactly ``model_alias`` and leaves the user's pending
        switch and session model override untouched (scheduled chat turns).
        """
        with self._chat_instance_lock:
            try:
                return self._resolve_chat_instance(model_alias, bot_id, user_id, local_mode,
                                                   pinned=pinned).for_turn()
            finally:
                with self._bg_client_lock:
                    self._chat_build_key = None

    def warm_chat_instance(self, model_alias: str, bot_id: str, user_id: str, local_mode: bool = False):
        """A turn's copy of the instance the next turn would use, if it is already
        built, else None. Changes nothing: a pending model switch stays pending,
        and no model is built or unloaded."""
        owner = (bot_id, user_id)
        pending = self._model_lifecycle.pending_switch(owner=owner)
        with self._bg_client_lock:
            model_alias = pending or self._session_model_overrides.get(owner) or model_alias
        cached = self._llm_bawt_cache.get(
            (self._canonical_model_ref(model_alias, bot_id), bot_id, user_id, local_mode))
        return cached.for_turn() if cached is not None else None

    def _canonical_model_ref(self, model_alias: str, bot_id: str) -> str:
        """Return the exact ``model@access_path`` ref for this bot's harness.

        Refs pass through. Unknown names stay as-is for legacy virtual models;
        an ambiguous or incompatible name fails this request only.
        """
        if not model_alias or "@" in model_alias:
            return model_alias
        ensure_catalog = getattr(self.config, "ensure_model_catalog", None)
        catalog = ensure_catalog() if callable(ensure_catalog) else None
        if catalog is None:
            return model_alias
        bot = BotManager(self.config).get_bot(bot_id)
        harness = getattr(bot, "harness", None)
        # The bot's own binding wins: a proxy harness can reach several access
        # paths for the same key, so harness alone may not pick one.
        bound_id = getattr(bot, "endpoint_id", None)
        if bound_id is not None:
            try:
                bound = catalog.resolve_endpoint(bound_id, harness=harness)
            except ModelResolutionError:
                bound = None
            if bound is not None and bound.model.key == model_alias:
                return bound.ref
        try:
            endpoint = catalog.resolve_endpoint(model_alias, harness=harness)
        except ModelNotFoundError:
            return model_alias
        return endpoint.ref

    def _resolve_chat_instance(self, model_alias: str, bot_id: str, user_id: str, local_mode: bool,
                               pinned: bool = False):
        """Get or create an LLMBawt instance with caching.

        This method enforces single-model loading through the ModelLifecycleManager.
        If a different model is requested, the current model will be unloaded first.

        Model selection priority:
        1. Pending model switch (from switch_model tool) - becomes the new session model
        2. Current session model override (from previous switch)
        3. Model from API request
        """
        from .core import ServiceLLMBawt

        # Session key for model overrides (per bot+user)
        session_key = (bot_id, user_id)

        # Check for pending model switch (from switch_model tool). A pinned
        # request neither consumes nor follows the user's switch (TASK-2817).
        pending = override = None
        if not pinned:
            pending = self._model_lifecycle.clear_pending_switch(owner=session_key)
            with self._bg_client_lock:
                if pending:
                    self._session_model_overrides[session_key] = pending
                override = self._session_model_overrides.get(session_key)
                model_alias = override or model_alias
        # A bare model key can name several endpoints (one per harness). Pin it
        # to this bot's endpoint before it becomes a cache key or the
        # process-wide primary, which other bots' requests resolve without a
        # harness (TASK-2726).
        model_alias = self._canonical_model_ref(model_alias, bot_id)
        with self._bg_client_lock:
            cache_key = (model_alias, bot_id, user_id, local_mode)
            self._chat_build_key = cache_key
        if pending:
            log.info(f"🔄 Switching to model: {pending}")
        elif override is not None:
            log.debug(f"Using session model override: {model_alias}")

        # Check if we need to switch models (different model requested).
        # Only unload when the PREVIOUS model holds local resources
        # (GGUF/vLLM) — mirrors ModelLifecycleManager.register_client.
        # API clients and agent backends are stateless; unloading them
        # would needlessly thrash caches now that agent bots resolve to
        # distinct real aliases (e.g. opus-4-7 vs gpt-5.4-codex).
        current_model = self._model_lifecycle.current_model
        if current_model and current_model != model_alias:
            try:
                prev_def = resolve_model_config(self.config, current_model, default={})
            except ModelResolutionError as exc:
                # Only the unload decision reads it; another bot's model must
                # never fail this request.
                log.debug(f"Previous model {current_model} unresolvable: {exc}")
                prev_def = {}
            if prev_def.get("type") in ("gguf", "vllm", "llamacpp"):
                log.info(f"🔄 Model: {current_model} → {model_alias}")
                # Unloading triggers _on_model_unloaded which clears caches
                self._model_lifecycle.unload_current_model()
            else:
                log.debug(f"Model switch: {current_model} → {model_alias} (no unload needed)")

        if (cached := self._llm_bawt_cache.get(cache_key)) is not None:
            # Memory augmentation is part of instance identity in both directions.
            discard = False
            if not local_mode:
                # Non-local instance whose memory init failed (e.g. transient DB
                # outage).  _db_available=False + memory=None means the init
                # exception path was hit — discard so we retry the connection.
                # (requires_memory=False sets _db_available=True, so won't match.)
                from ..utils.config import has_database_credentials
                has_memory = getattr(cached, "memory", None) is not None
                db_available = getattr(cached, "_db_available", False)
                if not has_memory and not db_available and has_database_credentials(self.config):
                    log.info(
                        "Discarding cached instance with failed memory init for %s/%s/%s — retrying",
                        model_alias, bot_id, user_id,
                    )
                    discard = True

            if discard:
                self._llm_bawt_cache.pop(cache_key, None)
            else:
                log.cache_hit("llm_bawt", f"{model_alias}/{bot_id}/{user_id}")
                log.debug(f"Reusing cached ServiceLLMBawt instance for {cache_key}")
                return cached

        log.cache_miss("llm_bawt", f"{model_alias}/{bot_id}/{user_id}")

        # Get model type for logging and cache decisions
        resolution_bot = BotManager(self.config).get_bot(bot_id)
        model_def = resolve_model_config(
            self.config,
            model_alias,
            harness=getattr(resolution_bot, "harness", None),
            default={},
        )
        model_type = model_def.get("type", "unknown")

        # Check if we already have a client for this model in the client cache
        # If so, reuse it.
        # Skip for models behind a bridge — they're lightweight and hold per-bot
        # state (_bot_config with session_key) that must not be shared.
        existing_client = None
        shareable = model_type not in ("agent_backend", "claude-code", "gguf", "vllm")
        if shareable:
            existing_client = self._client_cache.get(model_alias)

        # Only log model loading if we don't have the client cached
        if not existing_client:
            log.model_loading(model_alias, model_type, cached=False)
        else:
            log.model_loading(model_alias, model_type, cached=True)
        try:
            # Create a copy of config for each ServiceLLMBawt instance
            # This is necessary because it modifies config.SYSTEM_MESSAGE
            # based on the bot's system prompt
            instance_config = self.config.model_copy(deep=True)
            llm_bawt = ServiceLLMBawt(
                resolved_model_alias=model_alias,
                config=instance_config,
                local_mode=local_mode,
                bot_id=bot_id,
                user_id=user_id,
                existing_client=existing_client,  # Reuse cached client if available
            )
            # An invalidation may finish while history is loading. The caller
            # can finish, but must not put the stale instance back in the cache.
            with self._bg_client_lock:
                if self._chat_build_key == cache_key:
                    self._llm_bawt_cache[cache_key] = llm_bawt
                    if shareable:
                        self._client_cache.setdefault(model_alias, llm_bawt.client)
            # Note: BaseLLMBawt.__init__ already registers with lifecycle manager

        except Exception as e:
            log.model_error(model_alias, str(e))
            raise

        return llm_bawt

    def _maintenance_reasoning_effort(self) -> str | None:
        """Global ``maintenance_reasoning_effort``, read per call (TASK-1729)."""
        from ..runtime_setting_resolution import resolve_global_runtime_setting

        value = resolve_global_runtime_setting(self.config, "maintenance_reasoning_effort")
        return (str(value).strip() or None) if value else None

    def _get_background_client(
        self, model_override: str | None = None, *, job: str = "background",
        allow_fallback: bool = False, heuristic_fallback: bool = False, use_backup: bool = True,
        bot_id: str | None = None,
    ) -> tuple[Any | None, str | None]:
        """Background client wrapped so every call's outcome is recorded for ``job``.

        ``bot_id`` is the bot the job works for, when there is one: its calls are charged to it.

        An unusable configured model is a failure. With no model selected,
        ``heuristic_fallback`` describes what the caller actually does instead.

        ``allow_fallback`` is set only by callers whose model came from settings
        (not one a caller named): then a provider spending limit replays the
        call on ``maintenance_model_fallback``. See ``maintenance_fallback``.
        ``use_backup=False`` keeps that switch state but fails the call with
        ``PrimaryDown`` instead of using the backup (TASK-3291).

        A settings-resolved model that can't be served at all (deleted from
        the catalog, no client) also goes to the backup, and the
        ``maintenance_model`` health row says so until it serves again (TASK-3470).

        A job model BawtHub picked itself goes through ``job_model``, which keeps a
        local or private bot's chats from reaching a new company (TASK-4773).
        """
        from .health.maintenance import (
            UNAVAILABLE, MonitoredClient, maintenance_health, record_unconfigured,
        )

        preferred = self._preferred_background_model(model_override)
        if not preferred:
            record_unconfigured(job, "maintenance_model", fallback=heuristic_fallback)
            return None, None
        if allow_fallback or model_override is None:
            from .jobs.job_model import job_model

            picked = job_model(self.config, preferred, bot_id)
            if picked.ref is None:
                return None, None  # job_model put the reason on its health row
            preferred, allow_fallback = picked.ref, allow_fallback and not picked.guarded
        client, model_alias, model_def = self._resolve_background_endpoint(preferred)
        provider, credential = self._background_credential_labels(model_alias, model_def)
        if client is None and allow_fallback and use_backup:
            backup = self._unusable_primary_backup(job, preferred, bot_id)
            if backup is not None:
                return backup
        elif client is not None and allow_fallback:
            maintenance_health().clear(MISSING_PRIMARY_ROW)
        if client is None:
            maintenance_health().record_failure(
                job, UNAVAILABLE, "no usable background client for the configured job model",
                model=model_alias or preferred, provider=provider, credential=credential,
            )
            return None, None
        monitored = MonitoredClient(client, job=job, model=model_alias, provider=provider,
                                    credential=credential, bot_id=bot_id,
                                    reasoning_effort=self._maintenance_reasoning_effort)
        if not allow_fallback or not provider:
            return monitored, model_alias
        return self._with_maintenance_fallback(monitored, job, model_alias, provider,
                                               use_backup=use_backup, bot_id=bot_id), model_alias

    def _unusable_primary_backup(
        self, job: str, preferred: str, bot_id: str | None = None,
    ) -> tuple[Any, str] | None:
        """Serve ``job`` on ``maintenance_model_fallback`` when the primary can't be built.

        Any provider will do: unlike a spending limit, nothing about the primary's
        provider is exhausted. Returns ``None`` when the backup is unusable too.
        """
        from ..runtime_settings import resolve_job_model
        from .maintenance_fallback import FALLBACK_SETTING
        from .health.maintenance import MonitoredClient, maintenance_health

        alias = resolve_job_model(self.config, FALLBACK_SETTING)
        if not alias:
            return None
        client, backup_alias, backup_def = self._resolve_background_endpoint(alias)
        if client is None or backup_alias is None:
            return None
        provider, credential = self._background_credential_labels(backup_alias, backup_def)
        maintenance_health().record_unconfigured(
            MISSING_PRIMARY_ROW,
            f"maintenance model '{preferred}' is not in the catalog or has no client; "
            f"background jobs are using the backup '{backup_alias}'. Pick a model in settings",
        )
        log.warning("Maintenance job %s: model '%s' unusable, using backup '%s'",
                    job, preferred, backup_alias)
        return MonitoredClient(client, job=job, model=backup_alias, provider=provider,
                               credential=credential, bot_id=bot_id,
                               reasoning_effort=self._maintenance_reasoning_effort), backup_alias

    def _with_maintenance_fallback(self, primary: Any, job: str, model_alias: str,
                                   provider: str, *, use_backup: bool = True, bot_id: str | None = None) -> Any:
        """Wrap ``primary`` so a spending limit reaches the configured backup (slice B)."""
        from ..runtime_settings import resolve_job_model
        from .maintenance_fallback import (
            COOLDOWN_SETTING, FALLBACK_SETTING, Backup, FallbackClient,
            default_state_health, default_store,
        )
        from .health.maintenance import MonitoredClient, maintenance_health

        def incompatible(alias: str | None, why: str) -> None:
            maintenance_health().record_failure(
                job, "fallback_unavailable", f"backup {FALLBACK_SETTING}: {why}",
                model=alias, provider=None, credential=None)

        def open_backup(primary_provider: str) -> Backup | None:
            alias = resolve_job_model(self.config, FALLBACK_SETTING)
            if not alias:
                incompatible(None, "not set")
                return None
            client, backup_alias, backup_def = self._resolve_background_endpoint(alias)
            if client is None or backup_alias is None:
                incompatible(alias, "not in the catalog or no API client")
                return None
            backup_provider, credential = self._background_credential_labels(backup_alias, backup_def)
            if not backup_provider or backup_provider == primary_provider:
                incompatible(backup_alias, "must be on a different provider than the primary")
                return None
            return Backup(client=MonitoredClient(client, job=job, model=backup_alias,
                                                 provider=backup_provider, credential=credential, bot_id=bot_id,
                                                 reasoning_effort=self._maintenance_reasoning_effort),
                          model=backup_alias, provider=backup_provider)

        def cooldown() -> float:
            from ..runtime_setting_resolution import resolve_global_runtime_setting

            return max(0.0, float(resolve_global_runtime_setting(self.config, COOLDOWN_SETTING) or 0))

        return FallbackClient(primary, job=job, model=model_alias, provider=provider,
                              open_backup=open_backup, store=default_store(self.config),
                              cooldown_seconds=cooldown, state_health=default_state_health(),
                              on_incompatible=incompatible, use_backup=use_backup)

    def _background_credential_labels(
        self, model_alias: str | None, model_def: dict | None = None,
    ) -> tuple[str | None, str | None]:
        """Provider id and stored credential *name* (never the secret) for a job model.

        Pass the ``model_def`` the client was built from: re-resolving a bare
        model key can pick a different endpoint or fail as ambiguous.
        """
        if not model_alias:
            return None, None
        try:
            from .background_clients import provider_label, resolve_background_model

            if model_def is None:
                model_def = resolve_background_model(self.config, model_alias) or {}
            provider = model_def.get("provider") or provider_label(self.config, model_def)
            if not provider:
                return None, None
            from ..providers.base import CredentialStore
            record = CredentialStore(self.config).load(str(provider))
            return str(provider), (record.account or record.auth_method) if record else None
        except Exception:  # noqa: BLE001 - labels are best-effort, never fail the job
            return None, None

    def _preferred_background_model(self, model_override: str | None = None) -> str | None:
        """The model a background job asks for: the caller's, else the job settings."""
        from ..runtime_settings import resolve_job_model

        return (
            model_override
            or resolve_job_model(self.config, "extraction_model")
            or resolve_job_model(self.config, "maintenance_model")
        )

    def _resolve_background_endpoint(
        self, preferred: str,
    ) -> tuple[Any | None, str | None, dict | None]:
        """Resolve a selected model alias without re-reading the job settings."""

        # TASK-857: background jobs are GLOBAL (TASK-522), resolved with no bot
        # identity. TASK-1726: the ``background`` harness (after ``chat``) also
        # admits api-key/no-auth anthropic-messages and responses endpoints;
        # ``background_clients`` picks the client by protocol, never by name.
        from .background_clients import (
            UnsupportedBackgroundModel, build_background_client, resolve_background_model,
        )

        generation = getattr(self, "_catalog_generation", 0)
        try:
            model_def = resolve_background_model(self.config, preferred)
        except Exception as e:
            log.error(f"Background model '{preferred}' cannot serve background jobs: {e}")
            return None, None, None
        if not model_def:
            log.error(f"Background model '{preferred}' not found in catalog")
            return None, None, None

        # Keyed pool: reuse this model's client if already built. Each resolved
        # model gets its own stable, reused client — created once, then only
        # read — so concurrent background jobs resolving different models no
        # longer thrash a single slot (TASK-281). Keyed by the catalog's
        # canonical model key, not the raw preferred string. Lock-free read;
        # dict.get is atomic under the GIL.
        model_alias = str(model_def.get("model_key") or preferred)
        # One client per endpoint: the same model on two access paths (a
        # primary and its backup) must not share a client.
        cache_key = f"{model_alias}@{model_def['access_path']}" if model_def.get("access_path") else model_alias
        # TASK-1795: callers size budgets off the alias returned here. The bare
        # model key is ambiguous once the model has a second access path, so
        # they get the endpoint ref this client was built from.
        cached = self._bg_client_cache.get(cache_key)
        if cached is not None:
            return cached, cache_key, model_def

        try:
            client, kind = build_background_client(self.config, model_def, model_alias)
        except UnsupportedBackgroundModel as e:
            log.warning("Background model '%s' is unsupported: %s", preferred, e)
            return None, None, None
        except Exception as e:
            log.error("Failed to create background client for '%s': %s", model_alias, e)
            return None, None, None
        # Insert under the lock so two concurrent cold-start callers for the
        # same model don't double-build; the loser reuses the winner.
        with self._bg_client_lock:
            if generation == getattr(self, "_catalog_generation", 0):
                client = self._bg_client_cache.setdefault(cache_key, client)
        log.info("Background client ready: %s (%s)", cache_key, kind)
        return client, cache_key, model_def
