"""Runtime settings and bot profile routes."""

import asyncio
import json
import logging
from datetime import datetime, timezone
from types import EllipsisType

from sqlalchemy import func, or_, text
from sqlmodel import Session, select

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import JSONResponse

from ... import bot_profile_changes as profile_changes
from ... import ready_tools
from ...bot_profile_changes import ProfileFieldsChanged, ProfileRowChanged
from ...bot_runtime_history import last_choice_by_runtime, runtime_snapshot
from ...bot_tags import BehaviorTag
from ...bot_tags.errors import BotTagError, GrantLocked, TagSetChanged
from ...bot_tags.store import BotTagStore
from ...bot_tags.vocabulary import API_ASSIGNER
from ...bot_types import normalize_bot_type
from ...task_turn_context import TASK_TURN_CONTEXT_HEADER, TaskTurnContextError, open_task_turn_context
from ...runtime_settings import (
    RUNTIME_SETTING_KEY_MAX_LENGTH,
    BotAlreadyExists,
    BotProfileNotFound,
    RuntimeSetting,
    RuntimeSettingsResolver,
    cleanup_orphaned_bot_data,
)
from ...bot_create_transaction import BotCreateTransaction
from ...setting_definitions import (
    AGENT_COMPACT_SIZE,
    AGENT_COMPACT_SIZE_MIN,
    JOB_MODEL_OWN,
    JOB_MODEL_SOURCE,
    SETTING_DEFINITIONS,
    STORAGE_RUNTIME_SETTING,
)
from ...utils.bot_identity import optional_default_bot_id
from ...utils.bot_partition import BotSlugRefused
from ...memory.memory_pauses import SETTING as MEMORY_SETTING
from ...memory.memory_pauses import settings_changed
from ...orphan_partitions import PartitionExecutionHalted
from ...providers.base import CREDENTIAL_SETTING_PREFIXES, is_credential_setting_key
from ...working_memory.contracts import WorkingMemoryError
from ...working_memory.policy import WorkingMemoryPolicy
from ..profile_route_gate import ProfileRouteGate, ProfileSaveGuard, RouteIneligible
from ..profile_switch_gate import ProfileSwitchGate
from ...delivery.turn_admission import SystemGateRefused
from ..runtime_switch_rotation import (
    RUNTIME_SWITCH_SOURCE,
    rotate_active_threads,
    runtime_family,
    runtime_family_changed,
    thread_switched_event,
)
from ..dependencies import (
    get_bot_profile_store,
    get_runtime_settings_store,
    get_service,
)
from ..schemas import (
    BotCreateRequest,
    BotProfileListResponse,
    BotProfilePatchRequest,
    BotProfileResponse,
    BotProfileUpsertRequest,
    RuntimeSettingRecord,
    RuntimeSettingsListResponse,
    RuntimeSettingItem,
    RuntimeSettingBatchUpsertRequest,
    RuntimeSettingsResponse,
    RuntimeSettingUpsertRequest,
)
from ..viewer.projection import CHAT_BOT_SETTINGS, chat_settings
from .bot_visibility import EVERY_BOT, SeenBots, current_view
from .instruction_guard import refuse_profile_edit_after_outside_content
from .service_auth import LimitedTo, require_service_token
from .bot_profile_validation import (
    _humanize_bot_constraint_error,
    _request_to_profile_payload,
    _harness_family,
    _validate_profile_payload,
)

logger = logging.getLogger(__name__)

router = APIRouter()
RETIRED_BALANCE_SETTINGS = frozenset({"anthropic_api_monthly_budget_usd", "anthropic_api_balance_anchor"})
#: The install's rows a signed-in person's own screens read. The rest are BawtHub's
#: bookkeeping, some with the owner's name or email, and only an admin's to see.
SHARED_GLOBAL_KEYS = frozenset(SETTING_DEFINITIONS) | {
    "agent.dispatch_url_override", "bawthub.production_url", "inactive_usage_providers",
}


def _optional_default_bot(service) -> str | None:
    # TASK-2404: global-scope settings must work before first-run setup.
    return service._default_bot_override or optional_default_bot_id(service.config)


def _normalize_scope(scope_type: str, scope_id: str | None, default_bot: str | None) -> tuple[str, str]:
    st = (scope_type or "").strip().lower()
    if st not in {"global", "bot"}:
        raise HTTPException(status_code=400, detail="scope_type must be 'global' or 'bot'")
    if st == "global":
        return "global", "*"
    sid = (scope_id or default_bot or "").strip().lower()
    if not sid:
        raise HTTPException(status_code=400, detail="scope_id is required for bot scope")
    return "bot", sid


def _refuse_credential_key(key: str) -> None:
    """Refuse credential and security-control keys on the public settings API.

    Credential rows are written only through the provider/integration APIs
    (TASK-1520). Security controls (TASK-2369) would let an unauthenticated
    caller switch off the protection guarding this same API, so they change
    only through their own service-token routes, database access or env.
    """
    if is_credential_setting_key(key):
        raise HTTPException(
            status_code=403,
            detail="Credential settings are managed through the provider and integration APIs",
        )
    if is_protected_setting_key(key):
        raise HTTPException(
            status_code=403,
            detail="Security settings cannot be changed through the settings API",
        )


def is_protected_setting_key(key: str) -> bool:
    """Security-control keys the settings API never writes or deletes (TASK-2369)."""
    from ...api_auth import mcp, mode  # noqa: PLC0415
    from ...bot_admin_access import SETTING_KEY as BOT_ADMIN_ACCESS_KEY  # noqa: PLC0415
    from ..bridge_gate import SETTING_PREFIX  # noqa: PLC0415
    from ..crawl4ai_token_export import GENERATION_KEY  # noqa: PLC0415

    key = key.strip().lower()
    return key.startswith(SETTING_PREFIX) or key in {
        GENERATION_KEY,
        BOT_ADMIN_ACCESS_KEY,
        # PUT /v1/admin/api-auth writes these.
        mode.SETTING_KEY,
        mode.DENYLIST_KEY,
        mcp.SETTING_KEY,
        "workspace.bridge_url",
    }


def _refuse_setting_identity_length(scope_id: str, key: str) -> None:
    """Refuse a key or scope id longer than its ``runtime_settings`` column (TASK-2204)."""
    if len(key) > RUNTIME_SETTING_KEY_MAX_LENGTH:
        raise HTTPException(
            status_code=400,
            detail=f"Setting key is longer than {RUNTIME_SETTING_KEY_MAX_LENGTH} characters",
        )
    if len(scope_id) > RUNTIME_SETTING_KEY_MAX_LENGTH:
        raise HTTPException(
            status_code=400,
            detail=f"Setting scope id is longer than {RUNTIME_SETTING_KEY_MAX_LENGTH} characters",
        )


def _refuse_compact_size(engine, scope_type: str, slug: str, value: object, conn=None) -> None:
    """Refuse a compact size Claude Code or the bot's model can't use, and say why."""
    if scope_type != "bot":
        raise HTTPException(status_code=400, detail=(
            "Compact size is set per bot. The size for every bot is agent_compact_threshold."))
    if value is None or value == 0:  # 0 = no limit, as in the global setting
        return
    if value < AGENT_COMPACT_SIZE_MIN:
        raise HTTPException(status_code=400, detail=(
            f"Compact size must be at least {AGENT_COMPACT_SIZE_MIN:,} tokens, or 0 for no BawtHub limit: Claude Code can't go lower."))
    query = text("""
        SELECT COALESCE(e.context_window_override, m.default_context_window) AS size, m.display_name AS name
        FROM bot_profiles b JOIN model_endpoints e ON e.id = b.endpoint_id JOIN models m ON m.id = e.model_id
        WHERE b.slug = :slug
    """)
    if conn is not None:
        model = conn.execute(query, {"slug": slug}).first()
    else:
        with engine.connect() as own:
            model = own.execute(query, {"slug": slug}).first()
    if model is not None and value > model.size:
        raise HTTPException(status_code=400, detail=(
            f"Compact size can't be more than {model.size:,} tokens: that is all {model.name} can hold."))


def _refuse_job_model_source(scope_type: str, slug: str, value: object) -> None:
    """Refuse running a bot's background jobs on its own model when that model can't do them."""
    from ..jobs.job_model import bot_model, own_model_problem

    if scope_type != "bot":
        raise HTTPException(status_code=400, detail=(
            "This is set per bot. The shared job model is maintenance_model."))
    config = get_service().config
    # A bot being created isn't readable yet; a model that can't do jobs shows on its health row.
    if value == JOB_MODEL_OWN and bot_model(config, slug)[0] and (problem := own_model_problem(config, slug)):
        raise HTTPException(status_code=400, detail=f"{problem}. Keep the shared job model, or change the bot's model.")


def _validate_setting_writes(engine, writes: list[tuple[str, str, str, object]], *, conn=None) -> None:
    """Refuse a setting write that a feature gate forbids, before anything is stored.

    ``working_memory_enabled`` (TASK-1281, docs/WORKING_MEMORY.md 7) is bot-scoped;
    true needs a non-protected claude-code bot. Credential keys are refused
    outright (TASK-1520). A registered setting takes only its own type; null is
    a stored "unset".
    """
    for scope_type, scope_id, key, value in writes:
        _refuse_setting_identity_length(scope_id, key)
        _refuse_credential_key(key)
        definition = SETTING_DEFINITIONS.get(key)
        if definition and value is not None and not definition.accepts(value):
            raise HTTPException(status_code=400, detail=f"Invalid value for {key}: expected {definition.type}")
    policy = WorkingMemoryPolicy(engine)
    for scope_type, scope_id, key, value in writes:
        if key == AGENT_COMPACT_SIZE:
            _refuse_compact_size(engine, scope_type, scope_id, value, conn)
        if key == JOB_MODEL_SOURCE:
            _refuse_job_model_source(scope_type, scope_id, value)
        if key in RETIRED_BALANCE_SETTINGS:
            # One writer for API credit: the per-provider counter (TASK-1461).
            raise HTTPException(status_code=400, detail="Set API balances with PUT /v1/usage/{provider}/balance")
        if key in (ready_tools.SHARED_KEY, ready_tools.OWN_KEY) and (
                problem := ready_tools.check_write(key, value)):
            raise HTTPException(status_code=400, detail=problem)
        try:
            policy.validate_setting_write(scope_type, scope_id, key, value, conn=conn)
        except WorkingMemoryError as exc:
            raise HTTPException(status_code=400, detail=exc.message) from exc


def _profile_tags(engine, slugs: list[str] | None = None) -> dict[str, list[str]] | None:
    """Assigned tags per bot (one read), or None when they cannot be read.

    A tag read failure must not fail a profile read or a committed write, so it
    reports the tags unavailable (``tags: null``) instead.
    """
    try:
        store = BotTagStore(engine)
        if slugs is not None and len(slugs) == 1:
            return {slugs[0]: store.tags_for(slugs[0])}
        return store.tags_by_bot()
    except Exception as exc:
        logger.warning("Bot tags unavailable for the profile response: %s", type(exc).__name__)
        return None


def _coming_ids(engine) -> dict[str, str]:
    """The ID each bot waiting for its rename will get (TASK-4564)."""
    from ...renaming import bot_renames

    try:
        with engine.connect() as conn:
            return bot_renames.pending_slugs(conn)
    except Exception as exc:
        logger.warning("Waiting renames unavailable for the profile response: %s", type(exc).__name__)
        return {}


def _to_profile_response(profile, settings: dict[str, object] | None = None,
                         tags: dict[str, list[str]] | None = None,
                         coming_ids: dict[str, str] | None = None) -> BotProfileResponse:
    return BotProfileResponse(
        slug=profile.slug,
        name=profile.name,
        description=profile.description,
        system_prompt=profile.system_prompt,
        prompt_override_id=getattr(profile, "prompt_override_id", None),
        requires_memory=profile.requires_memory,
        voice_optimized=profile.voice_optimized,
        tts_mode=profile.tts_mode,
        include_summaries=profile.include_summaries,
        include_in_global_search=profile.include_in_global_search,
        tags=None if tags is None else tags.get(profile.slug, []),
        uses_tools=profile.uses_tools,
        uses_search=profile.uses_search,
        uses_home_assistant=profile.uses_home_assistant,
        default_model=profile.default_model,
        color=profile.color,
        cli_color=getattr(profile, "cli_color", None),
        avatar=profile.avatar,
        avatar_render=getattr(profile, "avatar_render", None),
        default_voice=profile.default_voice,
        # An older version's plaintext Talk secret is moved at startup; if that
        # failed it is still here, and must not leave the app.
        nextcloud_config=({k: v for k, v in profile.nextcloud_config.items() if k != "secret"}
                          if profile.nextcloud_config else None),
        bot_type=normalize_bot_type(getattr(profile, "bot_type", None), profile.agent_backend),
        harness=getattr(profile, "harness", None),
        endpoint_id=getattr(profile, "endpoint_id", None),
        secondary_endpoint_id=getattr(profile, "secondary_endpoint_id", None),
        agent_backend=profile.agent_backend,
        agent_backend_config=profile.agent_backend_config,
        house=getattr(profile, "house", None),
        house_pinned=bool(getattr(profile, "house_pinned", False)),
        settings=chat_settings(settings or {}) if current_view().limited else settings or {},
        created_at=profile.created_at,
        updated_at=profile.updated_at,
        renaming_to=(coming_ids or {}).get(profile.slug),
    )


def _bot_profile_setting_keys() -> frozenset[str]:
    """Global runtime-setting keys a bot profile may show (TASK-1415).

    The global scope also holds connection records, ops evidence and app-wide
    config, none of which are bot settings. Only keys declared in the typed
    setting registry (runtime-setting storage) are inherited. It also declares a
    few global-only policies (for example ``summarization_job``); they are not
    secrets, so they may appear.
    """
    return frozenset(key for key, definition in SETTING_DEFINITIONS.items()
                     if definition.storage == STORAGE_RUNTIME_SETTING)


def _effective_bot_settings(service, slug: str, shared=None) -> dict[str, object]:
    """Return the bot settings the runtime would use, resolved by its own resolver.

    ``shared`` is a resolver whose global settings are reused, for a whole list.

    Global rows contribute only registry-declared settings; credential rows never
    appear, whichever scope they were written to (TASK-1415).
    """
    from ...bots import BotManager

    normalized = (slug or "").strip().lower()
    bot = BotManager(service.config).get_bot(normalized)
    effective: dict[str, object] = dict(getattr(bot, "settings", {}) or {})

    resolver = (shared.for_bot(normalized) if shared is not None
                else RuntimeSettingsResolver(service.config, bot_id=normalized))
    allowed = _bot_profile_setting_keys()
    effective.update({key: value for key, (value, source) in resolver.stored_values().items()
                      if source == "bot_override" or key in allowed})
    return {key: value for key, value in effective.items() if not is_credential_setting_key(key)}


def _runtime_for_event(engine, profile) -> dict[str, object] | None:
    """The saved bot's runtime for the change event; the save is committed, so a failed read never fails it."""
    try:
        return runtime_snapshot(engine, profile)
    except Exception:
        logger.exception("Could not read how %s runs for its change event", profile.slug)
        return None


def _identity_for_event(service, slug: str) -> dict[str, object] | None:
    """The bot's name, voice and the ID it is about to get, as its profile shows them; None when it is gone."""
    try:
        store = get_bot_profile_store(service.config)
        profile = store.get(slug)
        return profile and {"name": profile.name, "default_voice": profile.default_voice,
                            "renaming_to": _coming_ids(store.engine).get(slug)}
    except Exception:
        logger.exception("Could not read the name of %s for its change event", slug)
        return None


async def _publish_bot_profile_changed(service, slug: str, runtime: dict[str, object] | None = None,
                                       *, renamed_from: str | None = None,
                                       portrait: str | None | EllipsisType = ...) -> None:
    """Notify open UI windows after the database write and cache reload succeed.

    ``runtime`` is how the bot now runs (:func:`runtime_snapshot`), sent by a
    profile save so an open bot editor follows it without a refetch.
    ``renamed_from`` is the ID the bot had until now (TASK-4564); ``identity`` is
    its name, voice and coming ID, for an open editor. ``portrait`` is sent when
    only the portrait changed: its new version, None once removed, so windows
    update the bot list without reading it again. A person who can't see
    the bot gets none of this event (``viewer/projection.py``).
    """
    subscriber = service._redis_subscriber
    if subscriber is None:
        logger.warning("Bot profile changed for %s but the event stream is unavailable", slug)
        return
    identity = await asyncio.to_thread(_identity_for_event, service, slug)
    try:
        stream_id = await subscriber.publish_global_config_event({
            "_type": "bot_profile_changed", "bot_id": slug,
            **({"identity": identity} if identity else {}),
            **({"runtime": runtime} if runtime is not None else {}),
            **({"renamed_from": renamed_from} if renamed_from else {}),
            **({"portrait": portrait} if portrait is not ... else {}),
        })
        if stream_id is None:
            logger.warning("Bot profile changed for %s but the event was not published", slug)
    except Exception:
        # A transient Redis failure must not turn a committed profile write into
        # an HTTP error that callers might retry. SSE hello reconciles on reconnect.
        logger.exception("Bot profile changed for %s but event publication failed", slug)


async def _end_voice_calls(service, slug: str, *, now_private: bool = False) -> None:
    """TASK-3317: end any open call on a deleted bot, on every device.

    Otherwise its mic stays open and sends what it hears to a bot that no
    longer exists. Best effort: the change is already committed.
    ``now_private`` ends only the calls of people who aren't admins, for whom
    a private bot doesn't exist either (TASK-4325).

    Goes through BawtHub's voice proxy (the same server the task tools use),
    which knows the voice backend on every install, Home Audio or not.
    """
    import httpx
    from agent_bridge.shared_tls import shared_tls

    from ...bawthub_auth import service_auth
    from ...service_urls import web_url

    change = "Private" if now_private else "Deleted"
    try:
        async with httpx.AsyncClient(verify=shared_tls()) as http:
            response = await http.post(
                web_url() + f"/api/v1/internal/voice/bots/{slug}/end-calls",
                params={"now_private": "true"} if now_private else None,
                # The proxy admits /v1/internal only for a verified service caller.
                headers={"X-Agent-Cron": "bot-private" if now_private else "bot-delete"},
                timeout=3, auth=service_auth())
            response.raise_for_status()
            ended = response.json().get("ended", 0)
        if ended:
            logger.info("%s bot %s: ended %s open call(s)", change, slug, ended)
    except Exception as exc:  # noqa: BLE001 - never fail a committed change
        logger.warning("%s bot %s but could not end its open calls (%s)",
                       change, slug, type(exc).__name__)


# TASK-3403: attempts and the pause before each retry. 409/422 are final.
_BAWTHUB_CLEANUP_DELAYS = (0.0, 1.0, 3.0)


async def _remove_bawthub_rows(slug: str, before: str, *, keep_data: bool = False) -> dict:
    """TASK-3403: after a purge, BawtHub removes its own rows naming the bot.

    ``keep_data`` (a profile-only delete, TASK-3536): BawtHub only unassigns
    the bot's open task cards and keeps everything else.

    Its notifications, task-chat links, workspaces and the like, from before
    ``before`` (ISO time the delete began), so a bot recreated under the slug
    keeps its new rows; task history stays. BawtHub refuses while the profile
    still exists. Never raises: the purge is already committed. Retries a
    transient failure, and a failure that remains is returned for the caller
    with the retry call (the BawtHub call is idempotent).
    """
    import httpx
    from agent_bridge.shared_tls import shared_tls
    from urllib.parse import quote

    from ...bawthub_auth import service_auth
    from ...service_urls import web_url

    url = web_url() + f"/api/system/bots/{quote(slug, safe='')}/deleted"
    params = {"before": before, **({"keep_data": "1"} if keep_data else {})}
    error = "unknown"
    for delay in _BAWTHUB_CLEANUP_DELAYS:
        if delay:
            await asyncio.sleep(delay)
        try:
            async with httpx.AsyncClient(verify=shared_tls()) as http:
                response = await http.post(
                    url, params=params, headers={"X-Agent-Cron": "bot-delete"},
                    timeout=10, auth=service_auth())
            if response.status_code in (409, 422):
                error = f"HTTP {response.status_code}"
                break
            response.raise_for_status()
            removed = response.json().get("removed") or {}
            if removed:
                logger.info("Deleted bot %s: removed BawtHub rows %s", slug, removed)
            return {"status": "done", "removed": removed}
        except Exception as exc:  # noqa: BLE001 - never fail a committed delete
            error = type(exc).__name__
    logger.warning("Deleted bot %s but could not remove its BawtHub rows (%s)", slug, error)
    return {"status": "failed", "error": error,
            "retry": f"POST /v1/bots/{quote(slug, safe='')}/bawthub-cleanup?before={quote(before)}"
                     + ("&keep_data=true" if keep_data else "")}


def _reload_bot_registry() -> None:
    """Reload in-memory bot registry from YAML + DB overrides."""
    from ...bots import invalidate_bots_cache, _check_reload

    invalidate_bots_cache()
    _check_reload()


def _reload_after_delete(slug: str) -> None:
    """Reload the registry and make sure the deleted bot is gone from it.

    A failed reload keeps the previous bots for its retry interval; the
    deleted one must not answer as known meanwhile (TASK-3317).
    """
    from ...bots import forget_bot

    _reload_bot_registry()
    forget_bot(slug)


def _reload_service_model_catalog(service) -> None:
    """Rebuild available-model and agent-backend mappings after bot changes."""
    reload_models = getattr(service, "_load_available_models", None)
    if callable(reload_models):
        reload_models()


def _invalidate_bot_instance_cache(service, bot_id: str) -> int:
    """Drop cached ServiceLLMBawt instances for a bot so prompt changes apply."""
    invalidate = getattr(service, "invalidate_bot_instances", None)
    if callable(invalidate):
        return int(invalidate(bot_id))

    normalized = (bot_id or "").strip().lower()
    if not normalized:
        return 0
    keys_to_remove = [key for key in service._llm_bawt_cache if key[1] == normalized]
    for key in keys_to_remove:
        del service._llm_bawt_cache[key]
    return len(keys_to_remove)


def _clear_session_model_overrides(service, bot_id: str | None = None, user_id: str | None = None) -> int:
    """Clear sticky per-session model overrides so bot/default model changes take effect."""
    clear_overrides = getattr(service, "clear_session_model_overrides", None)
    if callable(clear_overrides):
        return int(clear_overrides(bot_id=bot_id, user_id=user_id))

    # Backward-compatible fallback for older service objects.
    if not hasattr(service, "_session_model_overrides"):
        return 0

    normalized_bot = (bot_id or "").strip().lower() if bot_id is not None else None
    normalized_user = (user_id or "").strip() if user_id is not None else None
    keys_to_remove = []
    for key in service._session_model_overrides:
        key_bot, key_user = key
        if normalized_bot is not None and key_bot != normalized_bot:
            continue
        if normalized_user is not None and key_user != normalized_user:
            continue
        keys_to_remove.append(key)

    for key in keys_to_remove:
        del service._session_model_overrides[key]
    return len(keys_to_remove)


def _apply_bot_change(service, slug: str, *, deleted: bool = False) -> None:
    """Make a committed bot save or delete live in this process. Reads the DB."""
    if deleted:
        _reload_after_delete(slug)
    else:
        _reload_bot_registry()
    _reload_service_model_catalog(service)
    _invalidate_bot_instance_cache(service, slug)
    _clear_session_model_overrides(service, bot_id=slug)
    if not deleted:
        settings_changed(service.config, slug)


def _memory_switched(service, writes: list[tuple[str, str, str]]) -> None:
    """After settings writes ``(scope, id, key)``: memory going on or off is noted when it happens."""
    switched = {sid if st == "bot" else None for st, sid, key in writes if key == MEMORY_SETTING}
    for bot_id in [None] if None in switched else sorted(switched):
        settings_changed(service.config, bot_id)


def _invalidate_all_instance_cache(service) -> int:
    """Drop all cached ServiceLLMBawt instances."""
    invalidate = getattr(service, "invalidate_all_instances", None)
    if callable(invalidate):
        return int(invalidate())
    cleared = len(service._llm_bawt_cache)
    service._llm_bawt_cache.clear()
    return cleared


async def _provision_bot_storage(service, slug: str) -> None:
    """Create a new bot's message/memory partitions as part of creating it.

    History, timeline and session reads address the bot's partition directly,
    so a bot nobody has written to yet would otherwise fail its first empty
    read. Idempotent. The profile row is already committed, so a failure is
    logged and the bot's first backend write still provisions.
    """
    from ...utils.db import get_shared_engine
    from ...memory.postgresql import ensure_bot_partitions

    def provision() -> None:
        engine = get_shared_engine(service.config)
        if engine is None:
            return
        with engine.begin() as conn:
            ensure_bot_partitions(conn, slug)

    try:
        await asyncio.to_thread(provision)
    except Exception:
        logger.exception("Could not provision storage for new bot %s", slug)


async def _refuse_unrunnable_backend(service, payload: dict[str, object], previous) -> None:
    """TASK-2692: don't switch an unhoused bot to a harness nothing here runs."""
    backend = str(payload.get("agent_backend") or "").strip()
    house = payload["house"] if "house" in payload else getattr(previous, "house", None)
    if not backend or house:
        return
    if previous is not None and (getattr(previous, "agent_backend", None) or "") == backend:
        return
    from agent_bridge.consumer_liveness import backend_runnable, unavailable_message

    if not await backend_runnable(getattr(service.config, "REDIS_URL", None), backend):
        raise HTTPException(status_code=400, detail=unavailable_message(backend))


async def _persist_bot_profile(
    payload: dict[str, object],
    *,
    create_only: bool,
    runtime_settings: dict[str, object] | None = None,
    require_existing: bool = False,
    on_create=None,
    before_create=None,
) -> BotProfileResponse:
    service = get_service()
    store = get_bot_profile_store(service.config)
    if store.engine is None:
        raise HTTPException(status_code=503, detail="Bot profiles DB unavailable")

    slug = str(payload.get("slug") or "").strip().lower()
    if not slug:
        raise HTTPException(status_code=400, detail="Bot slug is required")
    previous = await asyncio.to_thread(store.get, slug)
    if create_only and previous is not None:
        raise HTTPException(status_code=409, detail=f"Bot '{slug}' already exists")

    requested_model = payload.get("default_model") if create_only else None
    if previous is not None and "secondary_endpoint_id" not in payload:
        # TASK-2836: an omitted secondary is retained by the store, so validate
        # the value that will actually be saved; a harness-family change drops
        # it instead, like PATCH, so it can't leave an invalid fallback behind.
        stored = getattr(previous, "secondary_endpoint_id", None)
        family_changed = ("harness" in payload and _harness_family(payload.get("harness"))
                          != _harness_family(getattr(previous, "harness", None)))
        payload["secondary_endpoint_id"] = None if family_changed else stored
    await asyncio.to_thread(_validate_profile_payload, payload)
    await _refuse_unrunnable_backend(service, payload, previous)
    if requested_model is not None and payload.get("default_model") != requested_model:
        raise HTTPException(status_code=422, detail="default_model must match the chosen endpoint")

    # Derive a self-hosted render when the avatar changed or has no render.
    # A create (including first-run setup) must work without avatar egress:
    # keep the raw value for native emoji / same-origin fallback.
    if "avatar" in payload:
        from ...media.avatar import resolve_avatar_render

        new_avatar = payload.get("avatar")
        needs_render = (
            previous is None
            or previous.avatar != new_avatar
            or not getattr(previous, "avatar_render", None)
        )
        if needs_render:
            payload["avatar_render"] = await asyncio.to_thread(
                resolve_avatar_render,
                new_avatar if isinstance(new_avatar, str) else None,
                allow_remote=not create_only,
            )

    # Provider health is probed here, before the save's transaction, so no
    # network call runs under the bot's admission lock (TASK-1302 A1′).
    # The probe and the save are blocking DB/network work: run them off the
    # event loop (TASK-2801).
    route_gate = await asyncio.to_thread(ProfileRouteGate.for_payload, service.config, store.engine, payload)
    guard = ProfileSaveGuard(ProfileSwitchGate(), route_gate)

    def _write():
        if create_only:
            # Initialize the settings table before opening the one write
            # transaction; schema bootstrap can issue DDL on a fresh install.
            settings_store = get_runtime_settings_store(service.config)
            if settings_store.engine is None:
                raise HTTPException(status_code=503, detail="Runtime settings DB unavailable")
            return BotCreateTransaction(store).create(
                payload, runtime_settings or {}, guard,
                lambda conn, writes: _validate_setting_writes(store.engine, writes, conn=conn),
                on_create=on_create,
                **({"before_create": before_create} if before_create is not None else {}),
            )
        return store.upsert(payload, guard=guard, require_existing=require_existing)

    def _write_and_apply():
        # Setup may have committed a claimable welcome alongside the profile:
        # update process-local routing before anything else can run.
        saved = _write()
        _apply_bot_change(service, saved.slug)
        return saved

    try:
        profile = await asyncio.to_thread(_write_and_apply)
    except BotAlreadyExists as existing:
        raise HTTPException(status_code=409, detail=str(existing)) from existing
    except BotSlugRefused as refused:  # too long, or too close to another bot's; nothing written
        raise HTTPException(status_code=refused.status_code, detail=str(refused)) from refused
    except BotProfileNotFound as missing:
        raise HTTPException(status_code=404, detail=str(missing)) from missing
    except HTTPException:
        raise
    except SystemGateRefused as refused:  # a switch onto a held runtime; nothing written
        raise HTTPException(status_code=refused.status_code, detail=str(refused))
    except RouteIneligible as refused:  # a new route with no usable credential; nothing written
        raise HTTPException(status_code=refused.status_code, detail=refused.reason)
    except ProfileRowChanged:  # a PATCH merged onto a stale row; the PATCH route re-merges
        raise
    except ProfileFieldsChanged as stale:  # expected_fields no longer match; nothing written
        raise HTTPException(status_code=stale.status_code, detail={
            "code": stale.code, "message": str(stale), "current": stale.current})
    except TagSetChanged as stale:  # expected_tags no longer match; nothing written
        raise HTTPException(status_code=stale.status_code, detail={
            "code": stale.code, "message": str(stale), "current_tags": stale.current})
    except GrantLocked as locked:  # a grant tag outside the grant route (TASK-1609)
        raise HTTPException(status_code=locked.status_code, detail={
            "code": locked.code, "message": str(locked), "tags": locked.tags})
    except BotTagError as refused:  # an unknown or malformed tag; nothing written
        raise HTTPException(status_code=refused.status_code, detail=str(refused))
    except Exception as exc:  # surface DB constraint violations as 400s
        msg = _humanize_bot_constraint_error(exc)
        if msg is not None:
            raise HTTPException(status_code=400, detail=msg)
        raise
    if create_only:
        await _provision_bot_storage(service, profile.slug)

    def _finish():
        rotated = _rotate_threads_on_runtime_switch(store.engine, previous, profile)
        runtime = _runtime_for_event(store.engine, profile) if previous is not None else None
        tags = _profile_tags(store.engine, [profile.slug])
        # Unreadable tags count as private, as everywhere else.
        private = previous is not None and "private" in (tags or {}).get(profile.slug, ["private"])
        return rotated, runtime, private, _to_profile_response(
            profile, settings=_effective_bot_settings(service, profile.slug), tags=tags,
            coming_ids=_coming_ids(store.engine))

    rotated_threads, runtime, private, response = await asyncio.to_thread(_finish)
    await _publish_bot_profile_changed(service, profile.slug, runtime)
    if private:
        await _end_voice_calls(service, profile.slug, now_private=True)
    await _publish_runtime_switch_threads(service, profile.slug, rotated_threads)
    if create_only and getattr(profile, "avatar", None) and not getattr(profile, "avatar_render", None):
        # TASK-3686: the create stayed egress-free; fetch the render afterwards.
        schedule_avatar_render_fill(service, [profile.slug])
    return response


_AVATAR_FILL_TASKS: set[asyncio.Task] = set()


async def fill_avatar_renders(service, slugs: list[str] | None = None) -> list[str]:
    """Resolve missing avatar renders off the request path and tell open windows."""
    from ...media.avatar_backfill import fill_missing_avatar_renders

    store = get_bot_profile_store(service.config)
    filled = await asyncio.to_thread(fill_missing_avatar_renders, store.engine, slugs)
    if filled:
        await asyncio.to_thread(_reload_bot_registry)
        for slug in filled:
            _invalidate_bot_instance_cache(service, slug)
            await _publish_bot_profile_changed(service, slug)
    return filled


def schedule_avatar_render_fill(service, slugs: list[str] | None = None) -> None:
    """Start fill_avatar_renders in the background; failures are only logged."""
    async def _run():
        try:
            await fill_avatar_renders(service, slugs)
        except Exception:  # noqa: BLE001 - cosmetic; native glyph stays
            logger.warning("Avatar render fill failed", exc_info=True)

    task = asyncio.create_task(_run(), name="avatar-render-fill")
    _AVATAR_FILL_TASKS.add(task)
    task.add_done_callback(_AVATAR_FILL_TASKS.discard)


def _rotate_threads_on_runtime_switch(engine, previous, profile) -> list[tuple[str | None, str]]:
    """Start fresh threads when a save crosses runtime families (chat <-> agent).

    The profile write is already committed, so a rotation failure is logged,
    not raised: a 500 here would invite retries of a write that succeeded.
    """
    if not runtime_family_changed(previous, profile):
        return []
    try:
        return rotate_active_threads(engine, profile.slug)
    except Exception:
        logger.exception(
            "Bot %s changed runtime %s -> %s but thread rotation failed; "
            "the old thread stays active",
            profile.slug, runtime_family(previous), runtime_family(profile),
        )
        return []


async def _publish_runtime_switch_threads(
    service, slug: str, rotated: list[tuple[str | None, str]],
) -> None:
    """Tell each affected user's UI about its fresh thread (best-effort)."""
    subscriber = service._redis_subscriber
    if subscriber is None or not rotated:
        return
    for user_id, new_session_id in rotated:
        if not user_id:
            continue
        try:
            await subscriber.publish_tool_event(
                slug, user_id,
                thread_switched_event(slug, user_id, new_session_id, RUNTIME_SWITCH_SOURCE),
            )
        except Exception:
            logger.exception("thread_switched publish failed for %s/%s", slug, user_id)


@router.get("/v1/settings", response_model=RuntimeSettingsResponse, tags=["System"])
def list_runtime_settings(
    scope_type: str = Query("bot", description="global or bot"),
    scope_id: str | None = Query(None, description="bot slug for bot scope"),
    limited: LimitedTo = None,
):
    """List runtime settings for a scope."""
    service = get_service()
    st, sid = _normalize_scope(scope_type, scope_id, _optional_default_bot(service))
    store = get_runtime_settings_store(service.config)
    if store.engine is None:
        raise HTTPException(status_code=503, detail="Runtime settings DB unavailable")
    data = store.get_scope_settings(st, sid)
    shared = SHARED_GLOBAL_KEYS if st == "global" else CHAT_BOT_SETTINGS
    items = [
        RuntimeSettingItem(key=k, value=v)
        for k, v in sorted(data.items())
        if not is_credential_setting_key(k) and (limited is None or k in shared)
    ]
    return RuntimeSettingsResponse(scope_type=st, scope_id=sid, settings=items)


@router.get("/v1/settings/all", response_model=RuntimeSettingsListResponse, tags=["System"])
def list_all_runtime_settings(
    scope_type: str | None = Query(None, description="Filter by scope type: global or bot"),
    scope_id: str | None = Query(None, description="Filter by scope id ('*' for global)"),
    key: str | None = Query(None, description="Filter by exact key"),
    key_prefix: str | None = Query(None, description="Filter by key prefix"),
    limit: int = Query(200, ge=1, le=1000, description="Max rows to return"),
    offset: int = Query(0, ge=0, description="Pagination offset"),
    limited: LimitedTo = None,
    bots: SeenBots = EVERY_BOT,
):
    """List runtime settings across all scopes, without other people's own ones, hidden bots' or backend tuning."""
    service = get_service()
    store = get_runtime_settings_store(service.config)
    if store.engine is None:
        raise HTTPException(status_code=503, detail="Runtime settings DB unavailable")

    normalized_scope_type = scope_type.strip().lower() if scope_type else None
    if normalized_scope_type and normalized_scope_type not in {"global", "bot"}:
        raise HTTPException(status_code=400, detail="scope_type must be 'global' or 'bot'")

    normalized_scope_id = scope_id.strip().lower() if scope_id else None
    normalized_key = key.strip() if key else None
    normalized_key_prefix = key_prefix.strip() if key_prefix else None

    # Credential rows never appear here, whatever the filters (TASK-1520).
    conditions: list = [
        ~func.lower(func.trim(RuntimeSetting.key)).startswith(prefix)
        for prefix in CREDENTIAL_SETTING_PREFIXES
    ]
    if limited is not None:
        conditions.append(or_(RuntimeSetting.scope_type != "user",
                              RuntimeSetting.scope_id == limited.strip().lower()))
        conditions.append(or_(RuntimeSetting.scope_type != "bot",
                              RuntimeSetting.scope_id.in_(bots.only) & RuntimeSetting.key.in_(CHAT_BOT_SETTINGS)))
        conditions.append(or_(RuntimeSetting.scope_type != "global", RuntimeSetting.key.in_(SHARED_GLOBAL_KEYS)))
    if normalized_scope_type:
        conditions.append(RuntimeSetting.scope_type == normalized_scope_type)
    if normalized_scope_id:
        conditions.append(RuntimeSetting.scope_id == normalized_scope_id)
    if normalized_key:
        conditions.append(RuntimeSetting.key == normalized_key)
    if normalized_key_prefix:
        conditions.append(RuntimeSetting.key.startswith(normalized_key_prefix))

    statement = select(RuntimeSetting).where(*conditions)
    count_statement = select(func.count()).select_from(RuntimeSetting).where(*conditions)

    statement = statement.order_by(RuntimeSetting.scope_type, RuntimeSetting.scope_id, RuntimeSetting.key)

    with Session(store.engine) as session:
        total_count = int(session.exec(count_statement).one() or 0)
        rows = session.exec(statement.offset(offset).limit(limit)).all()

    items = []
    for row in rows:
        try:
            value = json.loads(row.value_json)
        except Exception:
            value = row.value_json
        items.append(
            RuntimeSettingRecord(
                scope_type=row.scope_type,
                scope_id=row.scope_id,
                key=row.key,
                value=value,
                updated_at=row.updated_at,
            )
        )

    return RuntimeSettingsListResponse(
        settings=items,
        total_count=total_count,
        filters={
            "scope_type": normalized_scope_type,
            "scope_id": normalized_scope_id,
            "key": normalized_key,
            "key_prefix": normalized_key_prefix,
            "limit": limit,
            "offset": offset,
        },
    )


@router.put("/v1/settings", tags=["System"])
def upsert_runtime_setting(request: RuntimeSettingUpsertRequest):
    """Upsert one runtime setting for global or bot scope."""
    service = get_service()
    st, sid = _normalize_scope(request.scope_type, request.scope_id, _optional_default_bot(service))
    store = get_runtime_settings_store(service.config)
    if store.engine is None:
        raise HTTPException(status_code=503, detail="Runtime settings DB unavailable")
    _validate_setting_writes(store.engine, [(st, sid, request.key, request.value)])
    store.set_value(st, sid, request.key, request.value)
    if st == "bot":
        _invalidate_bot_instance_cache(service, sid)
    else:
        _invalidate_all_instance_cache(service)
    _memory_switched(service, [(st, sid, request.key)])
    return {
        "success": True,
        "scope_type": st,
        "scope_id": sid,
        "key": request.key,
        "value": request.value,
    }


@router.delete("/v1/settings", tags=["System"])
def delete_runtime_setting(
    scope_type: str = Query(..., description="global or bot"),
    key: str = Query(..., description="Setting key"),
    scope_id: str | None = Query(None, description="bot slug for bot scope"),
):
    """Delete one runtime setting."""
    _refuse_credential_key(key)
    service = get_service()
    st, sid = _normalize_scope(scope_type, scope_id, _optional_default_bot(service))
    store = get_runtime_settings_store(service.config)
    if store.engine is None:
        raise HTTPException(status_code=503, detail="Runtime settings DB unavailable")
    deleted = store.delete_value(st, sid, key)
    if st == "bot":
        _invalidate_bot_instance_cache(service, sid)
    else:
        _invalidate_all_instance_cache(service)
    _memory_switched(service, [(st, sid, key)])
    return {
        "success": True,
        "scope_type": st,
        "scope_id": sid,
        "key": key,
        "deleted": bool(deleted),
    }


@router.post("/v1/settings/batch", tags=["System"])
def batch_upsert_runtime_settings(request: RuntimeSettingBatchUpsertRequest):
    """Batch upsert runtime settings."""
    service = get_service()
    store = get_runtime_settings_store(service.config)
    if store.engine is None:
        raise HTTPException(status_code=503, detail="Runtime settings DB unavailable")

    scoped = [
        (*_normalize_scope(item.scope_type, item.scope_id, _optional_default_bot(service)), item)
        for item in request.items
    ]
    # Every item is validated before any is applied.
    _validate_setting_writes(store.engine, [(st, sid, item.key, item.value) for st, sid, item in scoped])
    # One transaction: a database error on any item leaves every setting as it
    # was, and caches are invalidated only after the commit (TASK-2204).
    store.set_values([(st, sid, item.key, item.value) for st, sid, item in scoped])
    applied: list[dict] = []
    touched_bots: set[str] = set()
    touched_global = False
    for st, sid, item in scoped:
        if st == "bot":
            touched_bots.add(sid)
        else:
            touched_global = True
        applied.append(
            {
                "scope_type": st,
                "scope_id": sid,
                "key": item.key,
            }
        )
    if touched_global:
        _invalidate_all_instance_cache(service)
    else:
        for bot_id in touched_bots:
            _invalidate_bot_instance_cache(service, bot_id)
    _memory_switched(service, [(st, sid, item.key) for st, sid, item in scoped])
    return {"success": True, "applied_count": len(applied), "applied": applied}


@router.get("/v1/bots/profiles", response_model=BotProfileListResponse, tags=["System"])
def list_bot_profiles(
    q: str | None = Query(None, description="Text filter against slug, name, and description"),
    uses_tools: bool | None = Query(None, description="Filter by uses_tools"),
    uses_search: bool | None = Query(None, description="Filter by uses_search"),
    include_in_global_search: bool | None = Query(None, description="Filter by include_in_global_search"),
    requires_memory: bool | None = Query(None, description="Filter by requires_memory"),
    voice_optimized: bool | None = Query(None, description="Filter by voice_optimized"),
    uses_home_assistant: bool | None = Query(None, description="Filter by uses_home_assistant"),
    default_model: str | None = Query(None, description="Filter by default model alias"),
    limit: int = Query(200, ge=1, le=1000, description="Max rows to return"),
    offset: int = Query(0, ge=0, description="Pagination offset"),
    bots: SeenBots = EVERY_BOT,
):
    """List DB-backed bot personality profiles with filters."""
    service = get_service()
    store = get_bot_profile_store(service.config)
    if store.engine is None:
        raise HTTPException(status_code=503, detail="Bot profiles DB unavailable")

    query_text = q.strip().lower() if q else None
    model_filter = default_model.strip() if default_model else None
    rows = bots.keep(store.list_all(), lambda row: row.slug)

    filtered = []
    for row in rows:
        if query_text:
            haystack = " ".join(
                [
                    (row.slug or ""),
                    (row.name or ""),
                    (row.description or ""),
                ]
            ).lower()
            if query_text not in haystack:
                continue
        if uses_tools is not None and row.uses_tools != uses_tools:
            continue
        if uses_search is not None and row.uses_search != uses_search:
            continue
        if include_in_global_search is not None and row.include_in_global_search != include_in_global_search:
            continue
        if requires_memory is not None and row.requires_memory != requires_memory:
            continue
        if voice_optimized is not None and row.voice_optimized != voice_optimized:
            continue
        if uses_home_assistant is not None and row.uses_home_assistant != uses_home_assistant:
            continue
        if model_filter is not None and row.default_model != model_filter:
            continue
        filtered.append(row)

    total_count = len(filtered)
    page = filtered[offset : offset + limit]
    tags = _profile_tags(store.engine)
    shared = RuntimeSettingsResolver(service.config)

    coming_ids = _coming_ids(store.engine)
    return BotProfileListResponse(
        profiles=[
            _to_profile_response(profile, settings=_effective_bot_settings(service, profile.slug, shared),
                                 tags=tags, coming_ids=coming_ids)
            for profile in page
        ],
        total_count=total_count,
        filters={
            "q": query_text,
            "uses_tools": uses_tools,
            "uses_search": uses_search,
            "include_in_global_search": include_in_global_search,
            "requires_memory": requires_memory,
            "voice_optimized": voice_optimized,
            "uses_home_assistant": uses_home_assistant,
            "default_model": model_filter,
            "limit": limit,
            "offset": offset,
        },
    )


#: The signed-in person BawtHub's proxy binds on profile writes (TASK-1337 contract).
_USER_ID_QUERY = Query(None, max_length=128,
                       description="The signed-in user making this change; recorded as changed_by.")


def profile_actor(http_request: Request, user_id: str | None, claimed: str | None = None) -> str:
    """Who is changing a bot profile, for the audit row (TASK-1610).

    A bot's signed turn capability names ``bot:<id>``; otherwise the user
    BawtHub's proxy bound; otherwise the body's ``updated_by`` or ``api`` for
    unauthenticated local callers. A verified identity always beats the claim.
    """
    capability = http_request.headers.get(TASK_TURN_CONTEXT_HEADER)
    if capability:
        try:
            bot_id = open_task_turn_context(capability).bot_id.strip().lower()
        except TaskTurnContextError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        return f"bot:{bot_id}"
    if user_id and user_id.strip():
        return user_id.strip()
    return claimed or API_ASSIGNER


# Creates a plain delete may purge while young (TASK-3327): only a bot's own
# signed turn proves the creator was an agent. The owner's UI, the service
# client and any unidentified caller keep profile-only deletes.
DISPOSABLE_CREATED_VIA = frozenset({"bot", profile_changes.VIA_TEST})


def signed_bot(http_request: Request) -> str | None:
    """The agent whose valid signed turn capability came with the request, else None.

    Only the verified capability counts: a ``user_id`` or body claim that
    merely looks like ``bot:<id>`` is never an agent (TASK-3327).
    """
    capability = http_request.headers.get(TASK_TURN_CONTEXT_HEADER)
    if not capability:
        return None
    try:
        return open_task_turn_context(capability).bot_id.strip().lower() or None
    except TaskTurnContextError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc


def _created_via(http_request: Request, user_id: str | None, test_bot: bool = False) -> str:
    """'bot' for a signed agent turn ('test' if it makes a test bot), 'user' for a bound user, else 'api'."""
    if signed_bot(http_request):
        return profile_changes.VIA_TEST if test_bot else "bot"
    if isinstance(user_id, str) and user_id.strip():
        return "user"
    return "api"


def _stamp_actor(payload: dict[str, object], actor: str) -> dict[str, object]:
    payload[profile_changes.CHANGED_BY] = actor
    if "tags" in payload:
        payload["tags_assigned_by"] = actor
    return payload


@router.post("/v1/bots", response_model=BotProfileResponse, tags=["System"])
async def create_bot(request: BotCreateRequest, http_request: Request,
                     user_id: str | None = _USER_ID_QUERY):
    """Create a new bot profile. Returns 409 when slug already exists."""
    actor = profile_actor(http_request, user_id)
    payload = _stamp_actor(_request_to_profile_payload(request.slug, request), actor)
    payload[profile_changes.CREATED_VIA] = _created_via(http_request, user_id, request.test_bot)
    return await _persist_bot_profile(payload, create_only=True,
                                      runtime_settings=request.runtime_settings)


@router.get("/v1/bots/{slug}/profile", response_model=BotProfileResponse, tags=["System"])
def get_bot_profile(slug: str):
    """Get bot personality profile by slug."""
    service = get_service()
    store = get_bot_profile_store(service.config)
    if store.engine is None:
        raise HTTPException(status_code=503, detail="Bot profiles DB unavailable")

    profile = store.get(slug)
    if profile is None:
        raise HTTPException(status_code=404, detail="Bot profile not found")
    response = _to_profile_response(profile, settings=_effective_bot_settings(service, profile.slug),
                                    tags=_profile_tags(store.engine, [profile.slug]),
                                    coming_ids=_coming_ids(store.engine))
    response.last_choice_by_runtime = last_choice_by_runtime(store.engine, profile)
    return response


@router.put("/v1/bots/{slug}/profile", response_model=BotProfileResponse, tags=["System"])
async def upsert_bot_profile(slug: str, request: BotProfileUpsertRequest, http_request: Request,
                             user_id: str | None = _USER_ID_QUERY):
    """Update an existing bot personality profile; POST owns creation."""
    await refuse_profile_edit_after_outside_content(http_request, request.model_fields_set)
    payload = _stamp_actor(_request_to_profile_payload(slug, request),
                           profile_actor(http_request, user_id))
    return await _persist_bot_profile(payload, create_only=False, require_existing=True)


@router.patch("/v1/bots/{slug}/profile", response_model=BotProfileResponse, tags=["System"])
async def patch_bot_profile(slug: str, request: BotProfilePatchRequest, http_request: Request,
                            user_id: str | None = _USER_ID_QUERY):
    """Partially update a bot profile. Only provided fields are changed.

    The store gets the whole merged row, so the merge is pinned to the row it
    was read from: if another write lands in between, the store refuses and the
    merge is redone on the fresh row (TASK-1521), up to ``_PATCH_ATTEMPTS``.
    """
    await refuse_profile_edit_after_outside_content(http_request, request.model_fields_set)
    service = get_service()
    store = get_bot_profile_store(service.config)
    if store.engine is None:
        raise HTTPException(status_code=503, detail="Bot profiles DB unavailable")

    actor = profile_actor(http_request, user_id, request.updated_by)
    for attempt in range(1, _PATCH_ATTEMPTS + 1):
        existing = await asyncio.to_thread(store.get, slug.strip().lower())
        if not existing:
            raise HTTPException(status_code=404, detail=f"Bot '{slug}' not found")
        payload = _patch_payload(existing, request, actor)
        try:
            return await _persist_bot_profile(payload, create_only=False)
        except ProfileRowChanged as stale:
            if attempt == _PATCH_ATTEMPTS:
                raise HTTPException(status_code=stale.status_code, detail={
                    "code": stale.code, "message": str(stale)})
            logger.info("Bot profile %s changed under a PATCH; re-merging (attempt %d)",
                        existing.slug, attempt)
    raise AssertionError("unreachable")


#: How many times a PATCH re-merges onto a row another write changed underneath it.
_PATCH_ATTEMPTS = 3


def _patch_payload(existing, request: BotProfilePatchRequest,
                   actor: str | None = None) -> dict[str, object]:
    """The stored row with the request's explicitly-set fields merged over it."""
    # Build payload from existing + only the fields that were explicitly set
    payload: dict[str, object] = {
        "slug": existing.slug,
        "name": existing.name,
        "description": existing.description,
        "system_prompt": existing.system_prompt,
        "prompt_override_id": existing.prompt_override_id,
        "requires_memory": existing.requires_memory,
        "voice_optimized": existing.voice_optimized,
        "tts_mode": existing.tts_mode,
        "include_summaries": existing.include_summaries,
        "include_in_global_search": existing.include_in_global_search,
        "uses_tools": existing.uses_tools,
        "uses_search": existing.uses_search,
        "uses_home_assistant": existing.uses_home_assistant,
        "default_model": existing.default_model,
        "harness": getattr(existing, "harness", None),
        "endpoint_id": getattr(existing, "endpoint_id", None),
        "secondary_endpoint_id": getattr(existing, "secondary_endpoint_id", None),
        "color": existing.color,
        "cli_color": getattr(existing, "cli_color", None),
        "avatar": existing.avatar,
        "default_voice": existing.default_voice,
        # bot_type intentionally omitted here — it is derived from the final
        # merged agent_backend below, never copied from the (possibly stale)
        # stored value. See the derivation note after the field loop.
        "agent_backend": existing.agent_backend,
        "agent_backend_config": existing.agent_backend_config,
        "house": getattr(existing, "house", None),
        "house_pinned": bool(getattr(existing, "house_pinned", False)),
    }
    for field_name in request.model_fields_set - {"updated_by"}:
        payload[field_name] = getattr(request, field_name)
    payload[profile_changes.NAME_SENT] = "name" in request.model_fields_set
    # TASK-2836: the quota-fallback secondary is chosen for one harness; a
    # harness change drops it unless this PATCH names a new one.
    if ("secondary_endpoint_id" not in request.model_fields_set
            and _harness_family(payload.get("harness")) != _harness_family(getattr(existing, "harness", None))):
        payload["secondary_endpoint_id"] = None
    actor =actor or request.updated_by or API_ASSIGNER
    if "tags" in request.model_fields_set:
        # A full-set replace (BOT_TAGS.md §8). The legacy flag mirrors
        # ``not private``, so naming both is only allowed when they agree.
        mirror = BehaviorTag.PRIVATE not in request.tags
        if ("include_in_global_search" in request.model_fields_set
                and request.include_in_global_search is not mirror):
            raise HTTPException(status_code=422, detail=(
                "include_in_global_search must equal 'private' not in tags when both are sent; "
                "send tags alone"))
        payload["tags_assigned_by"] = actor
    payload[profile_changes.CHANGED_BY] = actor
    payload[profile_changes.ROW_VERSION] = existing.updated_at

    # bot_type is DERIVED from agent_backend (the single source of truth), not
    # carried over from the stored row (TASK-516). A PATCH that touches an
    # unrelated field (persona, model) must not resurrect a stale bot_type: if
    # the existing row was already inconsistent (agent-typed with no backend),
    # copying its bot_type back in would make _validate_profile_payload reject
    # the edit before the store could heal it — the exact loop that blocked
    # two live bots. Derive from the FINAL merged agent_backend so clearing the
    # backend in this same PATCH also demotes agent→chat. Only an explicit
    # bot_type in the request overrides (the store guard still enforces that an
    # explicit 'agent' has a backend).
    if "bot_type" not in request.model_fields_set:
        payload["bot_type"] = normalize_bot_type(None, payload.get("agent_backend"))
    return payload


@router.post("/v1/admin/reload-bots", tags=["Admin"])
def reload_bots():
    """Reload bot registry and explicitly request policy refresh in app/MCP."""
    from ...bot_access.refresh import request_policy_refresh
    from ...bot_access.snapshot import SnapshotUnavailable

    service = get_service()
    try:
        policy_result = request_policy_refresh(get_bot_profile_store(service.config).engine)
    except SnapshotUnavailable:
        raise HTTPException(status_code=503, detail="Bot access policy refresh unavailable") from None
    if policy_result["status"] != "installed":
        raise HTTPException(
            status_code=504 if policy_result["status"] == "timeout" else 503,
            detail={"code": "policy_refresh_unavailable", "message": "Bot access policy refresh unavailable",
                    "bot_access_policy": "refresh_requested", "bot_access_policy_app": policy_result},
        )
    _reload_bot_registry()
    _reload_service_model_catalog(service)
    cleared_instances = _invalidate_all_instance_cache(service)
    cleared_session_overrides = _clear_session_model_overrides(service)
    return {
        "status": "reloaded",
        "bot_access_policy": "refresh_requested",
        "bot_access_policy_app": policy_result,
        "cleared_instances": cleared_instances,
        "cleared_session_model_overrides": cleared_session_overrides,
    }


def _guarded_purge_or_raise(config, slug: str, manifest_digest: str | None, *, delete_profile: bool,
                            throwaway: bool = False):
    """Run the TASK-2045 confirmed purge; map refusals to the 1897 contract.

    ``throwaway`` (TASK-3321) purges with no preview digest; the executor
    refuses a bot older than the throwaway window (409 not_throwaway).
    """
    from ...agent_backends import workspace_files
    from ...bot_purge_execute import PurgeRefused, execute_bot_purge
    from ...utils.db import get_shared_engine

    try:
        mode = {"throwaway": True} if throwaway else {}
        result = execute_bot_purge(get_shared_engine(config), slug, manifest_digest=manifest_digest,
                                   delete_profile=delete_profile, **mode)
        workspace_files.say_again()
        return result
    except ValueError as exc:  # invalid slug
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except PurgeRefused as exc:
        status = 404 if exc.code == "not_found" else exc.status
        raise HTTPException(status_code=status, detail={
            "code": exc.code, "message": f"{exc} Nothing was deleted."}) from exc


def _is_disposable(config, slug: str) -> bool:
    """A young bot an agent created in its own signed turn: a plain delete purges it (TASK-3327).

    The executor rechecks the age under its locks; ``created_via`` never changes.
    """
    from ...bot_purge_execute import THROWAWAY_MAX_AGE_HOURS

    store = get_bot_profile_store(config)
    if store.engine is None or store.engine.dialect.name != "postgresql":
        return False
    from sqlalchemy import text

    with store.engine.connect() as conn:
        return bool(conn.execute(text(
            "SELECT created_via = ANY(:kinds) AND created_at >= now() - make_interval(hours => :h) "
            "FROM bot_profiles WHERE slug=:s"),
            {"s": slug, "h": THROWAWAY_MAX_AGE_HOURS, "kinds": sorted(DISPOSABLE_CREATED_VIA)}).scalar())


@router.delete("/v1/bots/{slug}/profile", tags=["System"])
async def delete_bot_profile(
    slug: str,
    http_request: Request,
    purge: bool | None = Query(None, description=(
        "true: also purge all bot data (requires manifest_digest). false: delete the profile only "
        "and keep the data. Omitted: profile only, except a test bot (below).")),
    manifest_digest: str | None = Query(None, description="Digest of GET purge-preview?delete_profile=true"),
    throwaway: bool = Query(False, description=(
        "Delete a test bot created within the last 48 hours together with all its data in one call, "
        "with no preview. An older bot is refused and nothing is deleted.")),
):
    """Delete a bot profile. ``?purge=true`` deletes it with its data in one guarded transaction.

    Needs BawtHub's service token, except that a bot in its own signed turn may
    delete a test bot (below), never one a person made.

    ``?throwaway=true`` is the one-call cleanup for a test fixture (TASK-3321).
    Without either, only the profile goes and its data is kept, except for a
    test bot (TASK-3327): one an agent created in its own signed turn within
    the throwaway window, deleted in an agent's signed turn without
    ``purge=false``. That one goes with its data. Any unsigned delete (the
    UI, the service client, an unidentified caller) keeps it; unsigned
    callers use ``throwaway=true`` explicitly.
    """
    service = get_service()
    normalized_slug = slug.strip().lower()
    if purge and throwaway:
        raise HTTPException(status_code=422, detail="Pass purge=true or throwaway=true, not both")
    signed = signed_bot(http_request)
    test_bot = bool(signed) and (throwaway or purge is None) and await asyncio.to_thread(
        _is_disposable, service.config, normalized_slug)
    if purge is None and test_bot:
        throwaway = True
    if not (test_bot and throwaway):
        await require_service_token(http_request, http_request.headers.get("authorization"))
    purge_result = None
    # Before the purge: BawtHub rows older than this are the deleted bot's.
    started = datetime.now(timezone.utc).isoformat()
    if purge or throwaway:
        # One transaction deletes data, tags and profile, or nothing at all.
        # The purge is a long synchronous transaction: keep it off the loop (TASK-2801).
        purge_result = await asyncio.to_thread(
            _guarded_purge_or_raise, service.config, normalized_slug,
            None if throwaway else manifest_digest, delete_profile=True, throwaway=throwaway)
    if purge_result is not None:
        await asyncio.to_thread(_apply_bot_change, service, normalized_slug, deleted=True)
        await _publish_bot_profile_changed(service, normalized_slug)
        await _end_voice_calls(service, normalized_slug)
        # A profile-only delete keeps the bot's data on purpose; a purge doesn't.
        cleanup = await _remove_bawthub_rows(normalized_slug, started)
        return {"success": True, "slug": normalized_slug, "purge": purge_result,
                "bawthub_cleanup": cleanup}

    store = get_bot_profile_store(service.config)
    if store.engine is None:
        raise HTTPException(status_code=503, detail="Bot profiles DB unavailable")
    from ...bot_slug_aliases import BotHasAliases, aliases_for

    def _delete() -> bool:
        with store.engine.connect() as conn:
            retired = aliases_for(conn, normalized_slug)
        if retired:
            raise HTTPException(status_code=409, detail=(
                f"{normalized_slug} still has retired slug aliases ({', '.join(retired)}); remove them first"))
        try:
            # Without a purge the bot's data is retained, so its privacy tags stay.
            return store.delete(slug, drop_privacy_tags=False)
        except BotHasAliases as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    deleted = await asyncio.to_thread(_delete)
    if not deleted:
        raise HTTPException(status_code=404, detail="Bot profile not found")

    await asyncio.to_thread(_apply_bot_change, service, normalized_slug, deleted=True)

    await _publish_bot_profile_changed(service, normalized_slug)
    await _end_voice_calls(service, normalized_slug)
    # TASK-3536: the data stays, but its open cards can't stay owned by a missing bot.
    cleanup = await _remove_bawthub_rows(normalized_slug, started, keep_data=True)
    # Its event streams are live traffic, not kept data.
    from ...bot_reference_sweep import clear_redis_streams
    await asyncio.to_thread(clear_redis_streams, normalized_slug, service.config)
    return {"success": True, "slug": normalized_slug, "bawthub_cleanup": cleanup}


@router.post("/v1/bots/{slug}/bawthub-cleanup", tags=["System"])
async def retry_bawthub_cleanup(
    slug: str,
    before: str = Query(..., description="The `before` from the delete's failed bawthub_cleanup"),
    keep_data: bool = Query(False, description="Profile-only delete: only unassign open cards"),
):
    """TASK-3403: retry BawtHub's cleanup after a purge whose cleanup failed.

    Only for a bot that no longer exists here; BawtHub checks that too.
    """
    service = get_service()
    normalized_slug = slug.strip().lower()
    store = get_bot_profile_store(service.config)
    if await asyncio.to_thread(store.get, normalized_slug) is not None:
        raise HTTPException(status_code=409, detail=f"{normalized_slug} still exists")
    try:
        datetime.fromisoformat(before)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="before must be an ISO 8601 time") from exc
    return {"slug": normalized_slug, "bawthub_cleanup": await _remove_bawthub_rows(normalized_slug, before, keep_data=keep_data)}


@router.post("/v1/bots/{slug}/purge-data", tags=["System"], dependencies=[Depends(require_service_token)])
def purge_bot_data_endpoint(
    slug: str,
    manifest_digest: str | None = Query(None, description="Digest of GET purge-preview (no delete_profile)"),
):
    """Purge bot-owned data, keeping its profile and tags; requires a fresh preview digest."""
    service = get_service()
    normalized_slug = slug.strip().lower()
    if not normalized_slug:
        raise HTTPException(status_code=400, detail="Invalid slug")
    result = _guarded_purge_or_raise(service.config, normalized_slug, manifest_digest, delete_profile=False)
    _invalidate_bot_instance_cache(service, normalized_slug)
    return result


@router.post("/v1/bots/cleanup-orphans", tags=["System"], dependencies=[Depends(require_service_token)])
def cleanup_orphans(
    dry_run: bool = Query(True, description="Preview a bounds-based partition manifest"),
    manifest_digest: str | None = Query(None, description="Digest from an exact preview; required to execute"),
):
    """Preview orphan partitions, or confirm that exact manifest to execute.

    This route never deletes shared rows. A changed manifest fails before any
    mutation; each child is revalidated under short, bounded locks.
    """
    service = get_service()
    try:
        result = cleanup_orphaned_bot_data(service.config, dry_run=dry_run,
                                           manifest_digest=manifest_digest)
    except PartitionExecutionHalted as exc:
        receipt = exc.receipt()
        # Even completed-with-warning uses 207: do not let a successful DB
        # result hide a journal-finalization failure. The body carries both.
        return JSONResponse(status_code=207, content=receipt)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if "error" in result:
        raise HTTPException(status_code=503, detail=result["error"])
    return result
