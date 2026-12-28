"""FastAPI routes for the unified media generation API.

Endpoints:
  POST   /v1/media/generations          — Submit a generation job
  GET    /v1/media/generations           — List generations (paginated)
  GET    /v1/media/generations/{id}      — Get status/result
  DELETE /v1/media/generations/{id}      — Delete generation + files (a chat picture stays in its chat)
  GET    /v1/media/generations/{id}/content   — Stream raw media file
  GET    /v1/media/generations/{id}/thumbnail — Serve poster frame

The models themselves are in ``media_models.py``.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import mimetypes
import time
from datetime import datetime, timezone

import httpx
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import Response

from ...media.clients import MediaClient, blocked_by_safety, media_provider_registry, provider_reason
from ...media import availability as media_availability
from ...media.asset_kinds import image_format
from ...media.db import MediaGenerationStore, Viewer, new_generation_id
from ...media.generation_service import MediaGenerationService
from ...media.models import MediaModelGone, MediaModelStore, raise_if_dropped
from ...media.gpu_handoff_store import (
    TTS_RESTART_KEY_PREFIX,
    TTS_SLEEP_KEY_PREFIX,
    TTS_WAKE_KEY_PREFIX,
    GpuHandoffStore,
)
from ...media.gpu_preflight import GpuPreflight
from ...media.schemas import (
    MediaGenerationListResponse,
    MediaGenerationRequest,
    MediaGenerationResponse,
    MediaOutput,
    MediaProviderCapabilitiesResponse,
    MediaProviderListResponse,
    PromptExpansionRequest,
    PromptExpansionResponse,
)
from ...media.storage import MediaStorage
from ...sessions.private_attachments import bot_is_private
from ...utils.db import get_shared_engine
from ..dependencies import get_media_generation_store, get_ops_service, get_service
from ..http_errors import safe_error_text
from ..usage import utility_usage
from .media_handoff import router as handoff_router
from .media_models import publish_library
from .media_models import router as models_router
from .service_auth import LimitedTo, limited_to, web_user
from .settings import signed_bot

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Media"])
router.include_router(handoff_router)
router.include_router(models_router)

# Module-level non-DB helpers initialised lazily
_storage: MediaStorage | None = None
_generation_service = MediaGenerationService()
_video_clients: dict[str, MediaClient] = {}
# Track active polling tasks so they can be cancelled on shutdown
_poll_tasks: dict[str, asyncio.Task] = {}
#: Pause between checks of a video job; it doubles, up to the maximum, while checks fail.
POLL_SECONDS, MAX_POLL_SECONDS = 5, 60


def _get_store() -> MediaGenerationStore:
    service = get_service()
    return get_media_generation_store(service.config)


def _get_storage() -> MediaStorage:
    global _storage
    if _storage is None:
        _storage = MediaStorage()
    return _storage


def _viewer(request: Request) -> Viewer:
    """Whose window or which bot this is: a private bot's pictures stay its own."""
    # A person who isn't an admin sees no private bot, so not even the pictures it made for them.
    person = web_user(request) if limited_to(request) is None else None
    return Viewer(bot=signed_bot(request), user=person)


def _visible_row(gen_id: str, request: Request) -> dict:
    row = _get_store().get_by_id(gen_id)
    if not row or not _viewer(request).may_see(row):
        raise HTTPException(status_code=404, detail=f"Generation {gen_id} not found")
    return row


def _read_picture(asset_id: str, variant: str) -> tuple[bytes, str]:
    """A picture a bot made, read from where the chat shows it."""
    from ...media import get_media_store
    from ...media.store import MediaAssetNotFound

    try:
        return get_media_store().read_variant(asset_id, variant)
    except (MediaAssetNotFound, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail="Media file not found") from exc


def _get_video_client(provider: str) -> MediaClient:
    canonical = media_provider_registry.canonical_provider(provider)
    client = _video_clients.get(canonical)
    if client is None:
        client = media_provider_registry.create_client(canonical, "video")
        _video_clients[canonical] = client
    return client


async def _stored_image_as_data_url(row: dict, storage: MediaStorage) -> str:
    if row.get("asset_id"):
        raw, mime = await asyncio.to_thread(_read_picture, row["asset_id"], "original")
        return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"
    file_path = row.get("file_path")
    if not file_path or row.get("status") != "completed":
        raise ValueError(f"Generation {row.get('id')} has no completed image output")
    if row.get("media_type") != "image":
        raise ValueError(f"Generation {row.get('id')} is not an image")
    raw = await asyncio.to_thread(storage.read, file_path)
    mime = row.get("mime_type") or f"image/{image_format(raw) or 'jpeg'}"
    return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"


# ------------------------------------------------------------------
# Helpers: row -> response
# ------------------------------------------------------------------

def _may_delete(row: dict, limited: str | None) -> bool:
    """Anyone sees the gallery; a person who isn't an admin removes only what they made."""
    return limited is None or row.get("owner_user_id") == limited


def _row_to_response(row: dict, limited: str | None = None) -> MediaGenerationResponse:
    """Convert a database row dict to a MediaGenerationResponse."""
    outputs: list[MediaOutput] = []
    linked = bool(row.get("asset_id"))
    # A linked picture exists, whatever a release from before linking wrote here after a rollback.
    status, error = ("completed", None) if linked else (row["status"], row.get("error"))
    if status == "completed" and (linked or row.get("file_path")):
        gen_id = row["id"]
        output = MediaOutput(
            file_path=row.get("file_path"),
            thumbnail_path=row.get("thumbnail_path"),
            file_size_bytes=row.get("file_size_bytes"),
            mime_type=row.get("mime_type"),
            content_url=f"/v1/media/generations/{gen_id}/content",
            thumbnail_url=(f"/v1/media/generations/{gen_id}/thumbnail"
                           if linked or row.get("thumbnail_path") else None),
            width=row.get("width"),
            height=row.get("height"),
            actual_duration=row.get("actual_duration"),
        )
        outputs.append(output)

    return MediaGenerationResponse(
        id=row["id"],
        status=status,
        media_type=row["media_type"],
        prompt=row["prompt"],
        original_prompt=row.get("original_prompt"),
        negative_prompt=row.get("negative_prompt"),
        revised_prompt=row.get("revised_prompt"),
        progress=row.get("progress", 0),
        outputs=outputs,
        provider=media_provider_registry.canonical_provider(row.get("provider")),
        model=row.get("model"),
        aspect_ratio=row.get("aspect_ratio"),
        duration=row.get("duration"),
        resolution=row.get("resolution"),
        error=error,
        created_at=row["created_at"].isoformat() if isinstance(row.get("created_at"), datetime) else str(row.get("created_at", "")),
        completed_at=row["completed_at"].isoformat() if isinstance(row.get("completed_at"), datetime) else (str(row["completed_at"]) if row.get("completed_at") else None),
        made_in_chat=linked,
        can_delete=_may_delete(row, limited),
    )


# ------------------------------------------------------------------
# Background polling
# ------------------------------------------------------------------

def _follow_video_job(gen_id: str, provider: str) -> None:
    _poll_tasks[gen_id] = asyncio.create_task(_poll_video_job(gen_id, provider))


async def resume_generations() -> None:
    """Pick up what an app restart interrupted: follow videos the provider is
    still making (or finished meanwhile), and fail what can't be recovered."""
    store = _get_store()
    for row in await asyncio.to_thread(store.unfinished):
        if row["media_type"] == "video" and row.get("provider_job_id"):
            _follow_video_job(row["id"], row["provider"])
        else:
            await asyncio.to_thread(store.update, row["id"], {
                "status": "failed", "error": "The app restarted before this finished. Generate it again."})


async def _poll_video_job(gen_id: str, provider: str) -> None:
    """Follow one video until its file is stored or it fails.

    A failed check, download or save is retried with growing pauses until the
    job's time is up: the clip is already paid for."""
    # Local offloading can take up to an hour.
    minutes = 60 if media_provider_registry.canonical_provider(provider) == "local-video" else 10
    give_up_at = time.monotonic() + minutes * 60
    delay = POLL_SECONDS
    try:
        while True:
            await asyncio.sleep(delay)
            try:
                if await _advance_video_job(gen_id, provider):
                    return
                delay, reason = POLL_SECONDS, ""
            except Exception as exc:  # noqa: BLE001 - retried until the deadline
                delay, reason = min(delay * 2, MAX_POLL_SECONDS), f": {safe_error_text(exc)}"
                logger.warning("Generation %s: check failed, retrying in %ss%s", gen_id, delay, reason)
            if time.monotonic() >= give_up_at:
                logger.error("Generation %s timed out%s", gen_id, reason)
                await asyncio.to_thread(_get_store().update, gen_id, {
                    "status": "failed", "error": f"Generation timed out after {minutes} minutes{reason}"})
                return
    finally:
        _poll_tasks.pop(gen_id, None)


async def _advance_video_job(gen_id: str, provider: str) -> bool:
    """One check of a video job; True once there is nothing left to do."""
    store, storage, client = _get_store(), _get_storage(), _get_video_client(provider)
    row = await asyncio.to_thread(store.get_by_id, gen_id)
    if row is None:
        return True  # deleted
    with utility_usage.capture(row.get("private_bot_id")):  # the finished clip is charged here
        result = await client.poll_status(row["provider_job_id"])
    if result.status == "completed" and not result.media_url:
        result.status, result.error = "failed", "The provider finished without returning a video"
    if result.status == "failed":
        logger.warning("Generation %s failed: %s", gen_id, result.error)
        await asyncio.to_thread(store.update, gen_id, {
            "status": "failed", "progress": result.progress, "error": result.error or "Generation failed"})
        return True
    if result.status != "completed":
        await asyncio.to_thread(store.update, gen_id, {
            "status": result.status, "progress": result.progress, "revised_prompt": result.revised_prompt})
        return False

    # The row says "completed" only once the file is stored.
    logger.info("Downloading video for %s from %s", gen_id, result.media_url[:80])
    video_data = await client.download(result.media_url)
    rel_path, _sha256 = await storage.write_async(video_data, "videos", ".mp4")
    thumbnail = await storage.extract_poster_frame(rel_path)
    await asyncio.to_thread(store.update, gen_id, {
        "status": "completed",
        "progress": 100,
        "file_path": rel_path,
        "file_size_bytes": len(video_data),
        "mime_type": "video/mp4",
        "completed_at": datetime.now(timezone.utc),
        "width": result.width,
        "height": result.height,
        "actual_duration": result.actual_duration,
        "revised_prompt": result.revised_prompt,
        **({"thumbnail_path": thumbnail} if thumbnail else {}),
    })
    if hasattr(client, "remove_job"):
        try:
            await client.remove_job(row["provider_job_id"])
        except Exception:
            logger.warning("Could not remove local video staging file for %s", gen_id, exc_info=True)
    logger.info("Generation %s completed: %s (%d bytes)", gen_id, rel_path, len(video_data))
    return True


def _submit_failure(error: Exception) -> str:
    """Why nothing was made, as a sentence for the failed tile.

    The provider's own words are added unless its safety check blocked it:
    those only carry a request number and a support address.
    """
    blocked = isinstance(error, httpx.HTTPStatusError) and blocked_by_safety(error)
    why = provider_reason(error, quote=not blocked).strip() or "it couldn't be made"
    return why[0].upper() + why[1:] + ("" if why[-1] in ".!?" else ".")


async def _store_image_job(gen_id: str, img_data: bytes) -> None:
    """Persist normalized image bytes returned by any synchronous provider."""
    store = _get_store()
    storage = _get_storage()
    try:
        image_type = image_format(img_data) or "jpeg"
        extension = ".jpg" if image_type == "jpeg" else f".{image_type}"
        rel_path, _sha256 = await storage.write_async(img_data, "images", extension)
        await asyncio.to_thread(store.update, gen_id, {
            "status": "completed",
            "progress": 100,
            "file_path": rel_path,
            "thumbnail_path": rel_path,
            "file_size_bytes": len(img_data),
            "mime_type": f"image/{image_type}",
            "completed_at": datetime.now(timezone.utc),
        })
        logger.info("Image generation %s completed: %s (%d bytes)", gen_id, rel_path, len(img_data))
    except Exception as e:
        logger.exception("Failed to store image for %s", gen_id)
        await asyncio.to_thread(store.update, gen_id, {"status": "failed", "error": str(e)})
    finally:
        _poll_tasks.pop(gen_id, None)


# ------------------------------------------------------------------
# Endpoints
# ------------------------------------------------------------------

@router.get("/v1/media/providers", response_model=MediaProviderListResponse)
async def list_media_providers(media_type: str | None = Query(default=None)):
    """Return provider/model/capability metadata for clients.

    A provider without its API key, or local video without its GPU service, is
    listed with ``configured=False`` and the plain-words ``unavailable_reason``,
    so Studio can say why it is off.
    """
    store = MediaModelStore()
    rows = await asyncio.to_thread(store.rows)
    defaults = {kind: await asyncio.to_thread(store.default, kind, rows) for kind in ("image", "video")}
    providers = []
    for capability in media_provider_registry.list_capabilities(media_type):
        reason = await asyncio.to_thread(media_availability.unavailable_reason, capability.provider)
        if capability.provider == "local-video" and not await _get_video_client("local-video").reachable():
            reason = media_availability.LOCAL_VIDEO_OFF
        models = {kind: [row.model_id for row in rows
                         if row.kind == kind and row.provider == capability.provider and not row.ended]
                  for kind in capability.media_types}
        providers.append(MediaProviderCapabilitiesResponse.model_validate({
            **capability.to_dict(), "configured": reason is None, "unavailable_reason": reason, "models": models,
            "default_models": {
                kind: chosen.model_id if (chosen := defaults[kind]) and chosen.model_id in names else names[0]
                for kind, names in models.items() if names},
        }))
    # The default model's provider when it can run, else a keyed one, else local.
    ready = {p.provider for p in providers if p.configured}
    preferred = defaults["video" if media_type == "video" else "image"]
    order = (*([preferred.provider] if preferred else []), *media_availability.PROVIDER_KEYS, *sorted(ready))
    default = next((p for p in order if p in ready), "grok")
    return MediaProviderListResponse(providers=providers, default_provider=default)


async def _local_video_model(action: str) -> dict:
    try:
        return await getattr(_get_video_client("local-video"), action)()
    except httpx.TransportError as exc:
        raise HTTPException(status_code=503, detail=media_availability.LOCAL_VIDEO_OFF) from exc


@router.get("/v1/media/local-video/model")
async def local_video_model_status():
    return await _local_video_model("model_status")


def _fence_request_id(key: str | None, prefix: str) -> str | None:
    return key[len(prefix):] if key and key.startswith(prefix) else None


def _power_fence(key: str | None) -> dict | None:
    for action, prefix in (("sleep", TTS_SLEEP_KEY_PREFIX), ("wake", TTS_WAKE_KEY_PREFIX)):
        request_id = _fence_request_id(key, prefix)
        if request_id:
            return {"action": action, "request_id": request_id}
    return None


@router.get("/v1/media/local-video/gpu")
async def local_video_gpu_status():
    """Observations, not a switch permit. Stale/failed telemetry is explicit."""
    ledger = await asyncio.to_thread(
        GpuHandoffStore, get_shared_engine(get_service().config),
    )
    state = await asyncio.to_thread(ledger.status)
    try:
        active_video_jobs = await asyncio.to_thread(ledger.active_video_jobs)
        video_claims = await asyncio.to_thread(ledger.video_claims)
    except Exception:
        active_video_jobs, video_claims = None, None
    client = _get_video_client("local-video")
    try:
        gpu = await client.gpu_telemetry()
    except Exception as exc:
        gpu = {"ready": False, "error": f"GPU bridge telemetry unavailable: {type(exc).__name__}"}
    try:
        model = await client.model_status()
    except Exception:
        model = None
    calibration = await asyncio.to_thread(ledger.calibration)
    calibration_generation = await asyncio.to_thread(ledger.calibration_reservation)
    from agent_bridge.shared_tls import shared_tls
    async with httpx.AsyncClient(verify=shared_tls()) as http:
        def operations():
            # Unfiltered: the agent list hides the handoff's own Moshi operations.
            return get_ops_service(get_service().config).list_operation_summaries(include_disabled=True)

        preflight = await GpuPreflight(
            config=get_service().config, http=http, ops=lambda: asyncio.to_thread(operations),
        ).assess(state=state, gpu=gpu, model=model, active_video_jobs=active_video_jobs, calibration=calibration)
    return {
        "owner": state.owner, "phase": state.phase, "generation": state.generation,
        "pending_target": state.target, "pending_actions": state.actions,
        "next_action": state.next_action, "pending_action": state.pending_action,
        "last_job_id": state.last_job_id, "last_error": state.last_error,
        "tts_restart_request_id": _fence_request_id(state.tts_restart_key, TTS_RESTART_KEY_PREFIX),
        # TASK-1678: the sleep/wake whose status read releases the fence, so a
        # restarted voice backend resumes polling it instead of starting another.
        "tts_power": _power_fence(state.tts_restart_key),
        "gpu": gpu, "model": model, "active_video_jobs": active_video_jobs, "video_claims": video_claims,
        "preflight": preflight,
        "handoff_available": True,
        "calibration": calibration, "calibration_generation": calibration_generation,
    }


@router.post("/v1/media/local-video/model/install")
async def install_local_video_model():
    return await _local_video_model("install_model")


@router.delete("/v1/media/local-video/model")
async def remove_local_video_model():
    return await _local_video_model("remove_model")


def _original_prompt(request: MediaGenerationRequest) -> str | None:
    """Keep the pre-expansion text only when it differs from what was sent."""
    original = (request.original_prompt or "").strip()
    return original if original and original != request.prompt.strip() else None


@router.post("/v1/media/prompts/expand", response_model=PromptExpansionResponse)
async def expand_media_prompt(request: PromptExpansionRequest, http_request: Request):
    """Rewrite a short idea into a detailed prompt with the registry template
    and the global maintenance_model. Nothing is stored; Studio shows the result
    for editing and sends it back with ``original_prompt`` on submit."""
    from ...media.prompt_expansion import PromptExpansionError, expand_prompt
    from .llm import complete_utility

    bot_id = signed_bot(http_request)
    try:
        expanded = await asyncio.to_thread(
            expand_prompt,
            prompt=request.prompt,
            media_type=request.media_type,
            duration=request.duration,
            aspect_ratio=request.aspect_ratio,
            source_image=request.source_image,
            complete=lambda req: complete_utility(req, caller="prompt_expansion", bot_id=bot_id),
        )
    except PromptExpansionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return PromptExpansionResponse(
        prompt=expanded.prompt,
        original_prompt=expanded.original_prompt,
        model=expanded.model,
        template_key=expanded.template_key,
    )


@router.post("/v1/media/generations", response_model=MediaGenerationResponse)
async def create_generation(request: MediaGenerationRequest, http_request: Request):
    """Submit a provider-routed media generation job."""
    store = _get_store()
    storage = _get_storage()

    source_image = request.source_image
    reference: dict = {}
    if request.reference_generation_id:
        if source_image:
            raise HTTPException(
                status_code=400,
                detail="Provide source_image or reference_generation_id, not both",
            )
        reference = await asyncio.to_thread(_visible_row, request.reference_generation_id, http_request)
        try:
            source_image = await _stored_image_as_data_url(reference, storage)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        chosen, aspect_ratio, resolution = await asyncio.to_thread(
            _generation_service.resolve_request,
            provider=request.provider,
            media_type=request.media_type,
            model=request.model,
            aspect_ratio=request.aspect_ratio,
            resolution=request.resolution,
            has_source_image=bool(source_image),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    provider, model = chosen.provider, chosen.model_id

    if provider == "local-video":
        ledger = await asyncio.to_thread(GpuHandoffStore, get_shared_engine(get_service().config))
        handoff = await asyncio.to_thread(ledger.status)
        calibration = request.calibration_generation
        required_owner = "video_calibration" if calibration is not None else "video"
        video_admission = handoff.phase == "idle" or (handoff.phase == "offered" and handoff.target == "voice")
        reservation = (await asyncio.to_thread(ledger.calibration_reservation)
                       if video_admission and handoff.owner == "video_calibration" and calibration is not None else None)
        if (not video_admission or handoff.owner != required_owner
                or (calibration is not None and reservation != calibration)):
            raise HTTPException(status_code=409, detail="GPU does not belong to video; a consented handoff is required")
        from ...media.gpu_profile import require_calibration_profile
        try:
            require_calibration_profile({"resolution": resolution, "aspect_ratio": aspect_ratio,
                "duration": request.duration or 5, "num_outputs": request.num_outputs,
                "image_conditioned": bool(source_image)})
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if calibration is None and not (await asyncio.to_thread(ledger.calibration) or {}).get("supported"):
            raise HTTPException(status_code=409, detail="A measured local video profile is required")
    elif request.calibration_generation is not None:
        raise HTTPException(status_code=400, detail="Calibration is only available for local video")
    negative_prompt = (request.negative_prompt or "").strip() or None
    if negative_prompt and not media_provider_registry.capabilities(provider).negative_prompt:
        raise HTTPException(status_code=400, detail=f"{provider} does not support a negative prompt")

    maker = signed_bot(http_request)
    # Made by a private bot, or from its picture: as private as that bot.
    private_bot_id = reference.get("private_bot_id") or (
        maker if maker and await asyncio.to_thread(bot_is_private, maker) else None)
    gen_id = new_generation_id()
    await asyncio.to_thread(store.insert, {
        "id": gen_id,
        "status": "pending",
        "media_type": request.media_type,
        "prompt": request.prompt,
        "original_prompt": _original_prompt(request),
        "negative_prompt": negative_prompt,
        "provider": provider,
        "model": model,
        "aspect_ratio": aspect_ratio,
        "duration": request.duration if request.media_type == "video" else None,
        "resolution": resolution,
        "progress": 0,
        "created_at": datetime.now(timezone.utc),
        "private_bot_id": private_bot_id,
        # The person who made it; a bot reusing a picture keeps that picture's person.
        "owner_user_id": web_user(http_request) or reference.get("owner_user_id"),
    })

    try:
        if request.media_type == "image":
            with utility_usage.capture(private_bot_id or maker):  # its charge names the bot
                generated = await _generation_service.generate_image(
                    prompt=request.prompt,
                    provider=provider,
                    model=model,
                    source_image=source_image,
                    aspect_ratio=aspect_ratio,
                    resolution=resolution,
                    num_outputs=request.num_outputs,
                )
            await asyncio.to_thread(store.update, gen_id, {
                "status": "processing",
                "provider_job_id": generated.result.provider_job_id,
                "progress": 75,
                "revised_prompt": generated.result.revised_prompt,
            })
            task = asyncio.create_task(_store_image_job(gen_id, generated.data))
            _poll_tasks[gen_id] = task
        else:
            client = _get_video_client(provider)
            try:
                with utility_usage.capture(private_bot_id or maker):
                    result = await client.generate(
                        prompt=request.prompt,
                        media_type="video",
                        model=model,
                        source_image=source_image,
                        aspect_ratio=aspect_ratio,
                        duration=request.duration or 5,
                        resolution=resolution,
                        num_outputs=request.num_outputs,
                        **({"calibration_generation": request.calibration_generation}
                           if request.calibration_generation is not None else {}),
                        **({"negative_prompt": negative_prompt} if negative_prompt else {}),
                    )
            except httpx.HTTPStatusError as exc:
                await raise_if_dropped(chosen, exc)
                raise
            await asyncio.to_thread(store.update, gen_id, {
                # Finished already? The file still has to be fetched.
                "status": "processing" if result.status == "completed" else result.status,
                "provider_job_id": result.provider_job_id,
                "progress": result.progress,
                "revised_prompt": result.revised_prompt,
                "error": result.error,
            })
            if result.status != "failed":
                _follow_video_job(gen_id, provider)
    except MediaModelGone as exc:
        # Nothing was made: say so in the form instead of leaving a failed tile.
        await asyncio.to_thread(store.delete, gen_id)
        await publish_library()
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Failed to submit generation %s", gen_id)
        await asyncio.to_thread(store.update, gen_id, {"status": "failed", "error": _submit_failure(exc)})

    db_row = await asyncio.to_thread(store.get_by_id, gen_id)
    if not db_row:
        raise HTTPException(status_code=500, detail="Failed to retrieve generation after creation")
    return _row_to_response(db_row)


@router.get("/v1/media/generations/{gen_id}", response_model=MediaGenerationResponse)
def get_generation(gen_id: str, request: Request):
    """Get the status and result of a media generation."""
    return _row_to_response(_visible_row(gen_id, request), limited_to(request))


@router.get("/v1/media/generations", response_model=MediaGenerationListResponse)
def list_generations(
    request: Request,
    media_type: str | None = Query(default=None, description="Filter by media type"),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
):
    """List media generations with optional filtering and pagination."""
    store = _get_store()
    rows, total = store.list_generations(media_type=media_type, limit=limit, offset=offset,
                                         viewer=_viewer(request))
    limited = limited_to(request)
    items = [_row_to_response(r, limited) for r in rows]
    return MediaGenerationListResponse(items=items, total=total)


@router.delete("/v1/media/generations/{gen_id}")
async def delete_generation(gen_id: str, request: Request, limited: LimitedTo = None):
    """Delete a media generation and its associated files.

    A picture a bot made in chat only leaves Studio: the chat still shows it.
    """
    store = _get_store()
    storage = _get_storage()

    row = await asyncio.to_thread(_visible_row, gen_id, request)
    if not _may_delete(row, limited):
        raise HTTPException(status_code=403, detail="Only the person who made this or an admin can delete it")

    # Cancel any active polling task
    poll_task = _poll_tasks.pop(gen_id, None)
    if poll_task and not poll_task.done():
        poll_task.cancel()

    # Delete files from disk
    if row.get("file_path"):
        await storage.delete_async(row["file_path"])
    if row.get("thumbnail_path"):
        await storage.delete_async(row["thumbnail_path"])

    # Delete DB record
    await asyncio.to_thread(store.delete, gen_id)

    return {"deleted": True, "id": gen_id}


@router.get("/v1/media/generations/{gen_id}/content")
async def stream_content(gen_id: str, request: Request):
    """Serve the raw media file with HTTP Range support.

    Range passthrough (TASK-266): the client's ``Range`` header is
    forwarded verbatim to the storage backend. Garage / boto3 honors
    standard ``bytes=…`` ranges, and the FS backend has a matching
    implementation in :class:`FsBlobBackend`. Both produce a
    :class:`BlobRange` we map to either HTTP 200 (full body) or 206
    (partial content) here.

    Backend-down → 503 JSON; missing blob → 404; bad/unsatisfiable
    range → 416.
    """
    storage = _get_storage()

    row = await asyncio.to_thread(_visible_row, gen_id, request)
    if row.get("asset_id"):
        data, mime_type = await asyncio.to_thread(_read_picture, row["asset_id"], "original")
        return Response(content=data, media_type=mime_type)

    file_path = row.get("file_path")
    if not file_path:
        raise HTTPException(status_code=404, detail="Media file not yet available (generation may still be in progress)")

    range_header = request.headers.get("range")

    # Pull the (possibly Range-bounded) body via the storage backend.
    # asyncio.to_thread because the FS backend may issue blocking I/O on
    # an NFS mount and we don't want to stall the event loop.
    try:
        blob_range = await asyncio.to_thread(storage.read_range, file_path, range_header)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Media file not found")
    except ValueError:
        # Unsatisfiable Range — RFC 7233 says we should also include a
        # Content-Range: bytes */<size> header, but we don't have the
        # size to hand here without an extra HEAD. 416 alone is enough
        # for browsers / video players.
        raise HTTPException(status_code=416, detail="Requested range not satisfiable")

    mime_type = blob_range.content_type or row.get("mime_type", "application/octet-stream")

    if blob_range.partial:
        headers = {
            "Content-Range": f"bytes {blob_range.start}-{blob_range.end}/{blob_range.total_size}",
            "Accept-Ranges": "bytes",
        }
        return Response(
            content=blob_range.data,
            status_code=206,
            media_type=mime_type,
            headers=headers,
        )

    return Response(
        content=blob_range.data,
        status_code=200,
        media_type=mime_type,
        headers={"Accept-Ranges": "bytes"},
    )


@router.get("/v1/media/generations/{gen_id}/thumbnail")
async def serve_thumbnail(gen_id: str, request: Request):
    """Serve the poster frame / thumbnail image.

    Backend-aware: same error mapping as ``stream_content``
    (backend down → 503, missing blob → 404). Thumbnails are small
    enough to serve as a single Response body — no Range needed.
    """
    storage = _get_storage()

    row = await asyncio.to_thread(_visible_row, gen_id, request)
    if row.get("asset_id"):
        # Studio's tiles are up to a third of a wide screen; the small thumb would blur.
        data, mime_type = await asyncio.to_thread(_read_picture, row["asset_id"], "preview")
        return Response(content=data, media_type=mime_type)

    thumb_path = row.get("thumbnail_path")
    if not thumb_path:
        raise HTTPException(status_code=404, detail="Thumbnail not available")

    try:
        data = await asyncio.to_thread(storage.read, thumb_path)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Thumbnail file not found")

    return Response(
        content=data,
        status_code=200,
        media_type=thumbnail_mime_type(thumb_path),
    )


def thumbnail_mime_type(thumb_path: str) -> str:
    """The thumbnail's own type. A video's row mime is video/mp4, but its poster
    frame is a JPEG; Safari refuses to paint an <img> labelled video/mp4."""
    # Python 3.12 knows .webp only from the host's mime.types, which slim
    # images lack; our thumbnails are WebP, so never fall back to JPEG for them.
    if thumb_path.lower().endswith(".webp"):
        return "image/webp"
    guessed, _ = mimetypes.guess_type(thumb_path)
    return guessed if guessed and guessed.startswith("image/") else "image/jpeg"
