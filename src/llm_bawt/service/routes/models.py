"""Model and bot listing routes."""

import asyncio
import logging
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from ...bots import BotManager, bot_registry_error
from ...steer_capabilities import bot_steer_caps
from ...voice_resolution import global_default_voice, resolve_bot_voice
from ...entity_presentation import stable_entity_color
from ...message_authorship import normalize_entity_id
from ..dependencies import get_service
from ..model_catalog_reload import ModelCatalogUnavailable, reload_model_catalog
from ...providers.registry import access_path_connections, route_eligibility
from .bot_visibility import EVERY_BOT, SeenBots
from .service_auth import require_service_token
from ..schemas import (
    BotInfo,
    BotsResponse,
    ModelDetail,
    ModelInfo,
    ModelPricing,
    ModelsResponse,
    ModelSwitchRequest,
    ModelSwitchResponse,
)

logger = logging.getLogger(__name__)
router = APIRouter()


def _upstream_lookup(provider: str, config=None, access: str | None = None) -> list[dict]:
    """Fetch one provider's current normalized catalog without stale fallback."""
    from ..model_discovery import ModelDiscoveryError, discover_models

    try:
        return (
            discover_models(provider, config, access)
            if config is not None
            else discover_models(provider)
        )
    except ModelDiscoveryError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


def _coerce_pricing(raw: object) -> ModelPricing | None:
    """Best-effort coerce a stored ``extra['pricing']`` blob into ModelPricing.

    Pricing is user-entered JSONB, so a malformed value must never wedge the
    whole /v1/models listing — return None on anything unparseable, and keep
    only the known numeric rate keys.
    """
    if not isinstance(raw, dict):
        return None
    fields = ("input", "output", "cache_read", "cache_write")
    rates: dict[str, float] = {}
    for key in fields:
        val = raw.get(key)
        if val is None or isinstance(val, bool):
            continue
        try:
            rates[key] = float(val)
        except (TypeError, ValueError):
            continue
    return ModelPricing(**rates) if rates else None


def _public_model_type(info: dict | None) -> str | None:
    """Return the UI-facing provider type for a model definition."""
    if not info:
        return None
    model_type = info.get("type")
    if model_type == "agent_backend" and str(info.get("backend") or "").lower() == "codex":
        return "codex"
    return model_type


@router.get("/v1/models", response_model=ModelsResponse, tags=["OpenAI Compatible"])
def list_models():
    """List available models (OpenAI-compatible)."""
    service = get_service()
    defined = service.config.defined_models.get("models", {})
    infos = {alias: defined.get(alias, {}) for alias in service._available_models}
    # TASK-1302 A3: each alias names the route it rides and that route's
    # eligibility, so alias-valued pickers show API key vs subscription and
    # connection state from the same rule the bot save enforces.
    connections = access_path_connections(
        service.config,
        sorted({info["access_path"] for info in infos.values() if info.get("access_path")}),
    )
    catalog = service.config.ensure_model_catalog()
    models = []
    for alias, info in infos.items():
        path_key = info.get("access_path")
        models.append(ModelInfo(
            id=alias,
            type=_public_model_type(info),
            model_id=info.get("model_id"),
            description=info.get("description"),
            pricing=_coerce_pricing(info.get("pricing")),
            pricing_threshold=info.get("pricing_threshold"),
            endpoint_id=info.get("endpoint_id"),
            access_path=path_key,
            eligibility=(
                route_eligibility(path_key, info.get("auth_mechanism"), connections[path_key])
                if path_key else None
            ),
            harnesses=_bot_harnesses(catalog, info.get("endpoint_id")),
        ))
    return ModelsResponse(data=models)


def _bot_harnesses(catalog, endpoint_id) -> list[str] | None:
    """Bot runtimes the alias's endpoint serves; None when it has no endpoint."""
    from ...model_catalog import ModelResolutionError, ProtocolCompatibility

    if catalog is None or not isinstance(endpoint_id, int):
        return None
    try:
        endpoint = catalog.resolve_endpoint(endpoint_id)
    except ModelResolutionError:
        return None
    return ProtocolCompatibility.bot_harnesses(endpoint.access_path)


@router.get("/v1/models/upstream", tags=["Models"])
def list_upstream_models(
    provider: str = Query(
        ...,
        description="Provider catalog: openai | codex | grok | anthropic | kimi",
    ),
    access: str | None = Query(None, description="Access path key; picks the Ollama server"),
):
    """List available models from a provider's upstream catalog.

    Used by the Add Model dialog so users can pick from real model IDs instead
    of typing blind. Codex is bridge-backed; OpenAI, Grok, Anthropic, and Kimi
    use their current provider catalogs. Discovery failures surface directly.

    Returns ``{provider, models: [{id, name, description, context_length?, aliases?}]}``.
    """
    provider_key = (provider or "").strip().lower()
    if not provider_key:
        raise HTTPException(status_code=400, detail="provider is required")
    from ..model_discovery import empty_hint, picker_rows

    models = picker_rows(provider_key, _upstream_lookup(provider_key, get_service().config, access))
    body: dict = {"provider": provider_key, "models": models}
    hint = empty_hint(provider_key) if not models else None
    if hint:
        body["empty_hint"] = hint
    return body


@router.get("/v1/models/ollama/library", tags=["Models"])
async def search_ollama_library(q: str = Query("", max_length=300), source: Literal["ollama", "huggingface"] = "ollama"):
    """Models Ollama can run that match ``q``, in its own library (TASK-3715) or on Hugging Face (TASK-5064).

    One source per request, so one that is slow or down never holds up the other.
    """
    from ..ollama import huggingface, library as ollama_library

    try:
        return {"models": await (huggingface if source == "huggingface" else ollama_library).search(q)}
    except ollama_library.OllamaPullError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ollama_library.LibraryUnavailable as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@router.get("/v1/models/ollama/library/versions", tags=["Models"])
async def list_ollama_library_versions(name: str = Query(..., max_length=500), access: str | None = None):
    """A model's downloads with size, context window and whether each fits the graphics card.

    ``name`` is an Ollama library name or a Hugging Face link; 404 says why it can't be used.
    """
    from ..first_run import install_facts
    from ..ollama import huggingface, library as ollama_library
    from ..ollama.bot_fit import mark_fits
    from ...providers.ollama import ACCESS_PATH_KEY, OllamaAccessError, access_server

    try:
        found = await (huggingface if ollama_library.hf_target(name) else ollama_library).versions(name)
        config = get_service().config
        try:
            root, _headers = await asyncio.to_thread(access_server, config, access or ACCESS_PATH_KEY)
        except OllamaAccessError:
            return found
        return {**found, "versions": mark_fits(found["versions"], root, await asyncio.to_thread(install_facts, config))}
    except ollama_library.OllamaPullError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ollama_library.LibraryNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ollama_library.LibraryUnavailable as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


class OllamaPullRequest(BaseModel):
    model: str
    #: The Ollama access picked in the dialog; its server gets the model.
    access: str | None = None
    #: The library's context window, handed back when the finished model is added.
    context_length: int | None = None


@router.get("/v1/models/ollama/pulls", tags=["Models"])
async def list_ollama_pulls():
    """Running and recently ended Ollama downloads (TASK-3733).

    Changes arrive as ``ollama_pulls_changed`` events with this same body.
    """
    return get_service()._ollama_pulls.snapshot()


@router.post("/v1/models/ollama/pulls", tags=["Models"], dependencies=[Depends(require_service_token)])
async def start_ollama_pull(request: OllamaPullRequest):
    """Download a library model onto the selected access's Ollama server.

    The server owns the download: it outlives this request and an app restart.
    A download already running for the same access and model is joined.
    """
    from ..ollama.pull import OllamaPullError, model_name
    from ...providers.ollama import ACCESS_PATH_KEY, OllamaAccessError, access_server

    try:
        name = model_name(request.model)
    except OllamaPullError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    service = get_service()
    access = (request.access or "").strip() or ACCESS_PATH_KEY
    try:
        await asyncio.to_thread(access_server, service.config, access)
    except OllamaAccessError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return await service._ollama_pulls.start(access, name, request.context_length)


@router.delete("/v1/models/ollama/pulls/{pull_id}", tags=["Models"], dependencies=[Depends(require_service_token)])
async def remove_ollama_pull(pull_id: str):
    """Cancel a running download, or clear an ended one from the list."""
    return await get_service()._ollama_pulls.remove(pull_id)


class OllamaContextRequest(BaseModel):
    model: str = Field(min_length=1, max_length=300)
    context_length: int = Field(ge=1024, le=16 * 1024 * 1024)
    access: str | None = None


def _ollama_context(request: OllamaContextRequest, action):
    from ..ollama.context import OllamaContextError
    from ...providers.ollama import ACCESS_PATH_KEY, OllamaAccessError, access_server

    try:
        root, headers = access_server(get_service().config, (request.access or "").strip() or ACCESS_PATH_KEY)
        return action(root, headers, request.model.strip(), request.context_length)
    except OllamaAccessError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except OllamaContextError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@router.post("/v1/models/ollama/context/try", tags=["Models"], dependencies=[Depends(require_service_token)])
def try_ollama_context(request: OllamaContextRequest):
    """Load a model at one context size and report its memory and speed (TASK-3744)."""
    from ..ollama.context import try_size

    return _ollama_context(request, try_size)


@router.post("/v1/models/ollama/context", tags=["Models"], dependencies=[Depends(require_service_token)])
def set_ollama_context(request: OllamaContextRequest):
    """The name that serves the model at this context size, made on the server when needed."""
    from ..ollama.context import set_size

    return {"model": _ollama_context(request, set_size)}


@router.get("/v1/models/current", tags=["Models"])
def get_current_model():
    """Get the currently active model."""
    service = get_service()
    current = service.model_lifecycle.current_model
    if not current:
        return {"model": None, "message": "No model currently loaded"}
    info = service.model_lifecycle.get_model_info(current)
    detail = ModelDetail(
        id=current,
        type=_public_model_type(info),
        model_id=info.get("model_id", info.get("repo_id")) if info else None,
        description=info.get("description") if info else None,
        current=True,
    )
    return {"model": detail}

@router.post("/v1/models/switch", response_model=ModelSwitchResponse, tags=["Models"])
def switch_model(request: ModelSwitchRequest):
    """Switch to a different model. Takes effect on the next request."""
    service = get_service()
    previous = service.model_lifecycle.current_model
    success, message = service.model_lifecycle.switch_model(request.model)
    if not success:
        raise HTTPException(status_code=400, detail=message)
    return ModelSwitchResponse(
        success=True,
        message=message,
        previous_model=previous,
        new_model=request.model,
    )


@router.post("/v1/models/reload", tags=["Models"])
def reload_models_catalog():
    """Reload model catalog from DB and refresh service model availability."""
    try:
        return reload_model_catalog()
    except ModelCatalogUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/v1/bots", response_model=BotsResponse, tags=["System"])
def list_bots(bots_seen: SeenBots = EVERY_BOT):
    """The configured bots this caller may see."""
    service = get_service()
    bot_manager = BotManager(service.config)
    listed = bot_manager.list_bots()
    if bot_registry_error() and not listed:
        # An unreadable DB is not "no bots": a 200 [] sends clients to first-run
        # setup. The cause (DB error text) stays in the service log.
        raise HTTPException(status_code=503, detail="Bot registry unavailable; retrying")
    global_voice = global_default_voice(service.config)
    aliases = _read_slug_aliases(service.config)
    capabilities = _read_role_capabilities(service.config)
    portraits = _read_portrait_versions(service.config)
    bots = []
    for bot in bots_seen.keep(listed, lambda bot: bot.slug):
        voice = resolve_bot_voice(bot.default_voice, global_voice)
        bots.append(BotInfo(
            slug=bot.slug,
            name=bot.name,
            description=bot.description,
            system_prompt=bot.system_prompt,
            prompt_override_id=getattr(bot, "prompt_override_id", None),
            requires_memory=bot.requires_memory,
            voice_optimized=bot.voice_optimized,
            tts_mode=bot.tts_mode,
            include_summaries=bot.include_summaries,
            include_in_global_search=bot.include_in_global_search,
            tags=bot.tags,
            capabilities=None if capabilities is None or bot.tags is None else sorted(
                {cap for tag in bot.tags for cap in capabilities.get(tag, ())}),
            test_bot=getattr(bot, "test_bot", False),
            default_voice=bot.default_voice,
            effective_voice=voice.voice,
            effective_voice_source=voice.source,
            uses_tools=bot.uses_tools,
            uses_search=bot.uses_search,
            uses_home_assistant=bot.uses_home_assistant,
            default_model=bot.default_model,
            color=bot.color,
            display_color=bot.color or stable_entity_color("bot", normalize_entity_id(bot.slug)),
            cli_color=getattr(bot, "cli_color", None),
            avatar=bot.avatar,
            avatar_render=getattr(bot, "avatar_render", None),
            portrait=portraits.get(bot.slug),
            bot_type=bot.bot_type,
            harness=bot.harness,
            endpoint_id=bot.endpoint_id,
            secondary_endpoint_id=getattr(bot, "secondary_endpoint_id", None),
            agent_backend=bot.agent_backend,
            agent_backend_config=bot.agent_backend_config or {},
            steer_capabilities=sorted(bot_steer_caps(bot)),
            aliases=None if aliases is None else aliases.get(bot.slug, []),
        ))
    return BotsResponse(data=bots)


def _read_role_capabilities(config) -> dict[str, tuple[str, ...]] | None:
    """Capabilities by role tag; None when they cannot be read."""
    from ...bot_tags.store import BotTagStore
    from ..dependencies import get_bot_profile_store

    try:
        engine = get_bot_profile_store(config).engine
        return None if engine is None else BotTagStore(engine).capabilities_by_tag()
    except Exception:  # noqa: BLE001 - surfaced as null
        logger.warning("Role capabilities unavailable", exc_info=True)
        return None


def _read_portrait_versions(config) -> dict[str, str]:
    """Portrait tags by bot; empty when they cannot be read, so the emoji shows."""
    from ...media.bot_portraits import BotPortraitStore
    from ..dependencies import get_bot_profile_store

    try:
        engine = get_bot_profile_store(config).engine
        return {} if engine is None else BotPortraitStore(engine).versions()
    except Exception:  # noqa: BLE001 - a missing picture must not cost the list
        logger.warning("Bot portraits unavailable", exc_info=True)
        return {}


def _read_slug_aliases(config) -> dict[str, list[str]] | None:
    """Retired slugs by bot; None (not {}) when they cannot be read (TASK-1900)."""
    from ...bot_slug_aliases import aliases_by_bot
    from ..dependencies import get_bot_profile_store

    try:
        engine = get_bot_profile_store(config).engine
        if engine is None:
            return None
        with engine.connect() as conn:
            return aliases_by_bot(conn)
    except Exception:  # noqa: BLE001 - surfaced as null; clients fail closed
        logger.warning("Bot slug aliases unavailable", exc_info=True)
        return None
