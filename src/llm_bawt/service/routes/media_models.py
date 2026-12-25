"""The picture and video models in the library: see, check, add, set default, remove (TASK-4127)."""

from __future__ import annotations

import asyncio
import base64
import logging
import time
from importlib.resources import files

import httpx
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query

from ...media import availability
from ...media.asset_kinds import image_format
from ...media.clients import ListedModel, media_provider_registry, provider_reason
from ...media.models import (
    KINDS,
    MediaModel,
    MediaModelError,
    MediaModelGone,
    MediaModelStore,
    company,
    display_name,
    fetch_list,
    refresh_stale,
)
from ...media.schemas import (
    ListedMediaModelResponse,
    ListedMediaModelsResponse,
    MediaModelAdd,
    MediaModelLibraryResponse,
    MediaModelPatch,
    MediaModelRef,
    MediaModelResponse,
    MediaModelTestResponse,
)
from ..dependencies import get_service
from .service_auth import require_service_token

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1/media/models", tags=["Media"])
_SERVICE = [Depends(require_service_token)]

TEST_PROMPT = "Put this same mug on a sunny beach. Keep the mug exactly as it is."


def read_library() -> MediaModelLibraryResponse:
    store = MediaModelStore()
    rows = store.rows()
    defaults = {kind: store.default(kind, rows) for kind in KINDS}
    return MediaModelLibraryResponse(
        models=[MediaModelResponse.model_validate(row.to_dict()) for row in rows],
        defaults={kind: row.id if row else None for kind, row in defaults.items()},
    )


async def publish_library() -> MediaModelLibraryResponse:
    """Send the whole library to every open window, and return it."""
    library = await asyncio.to_thread(read_library)
    subscriber = getattr(get_service(), "_redis_subscriber", None)
    if subscriber is not None:
        try:
            await subscriber.publish_global_config_event(
                {"_type": "media_models_changed", **library.model_dump(mode="json")})
        except Exception:  # noqa: BLE001 - the change is saved; windows read it again on reconnect
            logger.warning("media_models_changed publish failed", exc_info=True)
    return library


async def _refresh_and_publish(rows: list[MediaModel]) -> None:
    if await refresh_stale(rows):
        await publish_library()


def _provider(ref_provider: str, kind: str) -> str:
    """The provider's stable name, once it can make this kind and has its key."""
    try:
        capabilities = media_provider_registry.capabilities(ref_provider)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if kind not in capabilities.media_types:
        raise HTTPException(status_code=400, detail=f"{company(capabilities.provider)} can't make this kind here.")
    reason = availability.unavailable_reason(capabilities.provider)
    if reason:
        raise HTTPException(status_code=409, detail=reason)
    return capabilities.provider


async def _listed(provider: str, kind: str) -> list[ListedModel]:
    try:
        return await fetch_list(provider, kind)
    except (httpx.HTTPError, TimeoutError, ValueError) as exc:
        logger.warning("%s %s model list failed: %s", provider, kind, type(exc).__name__)
        said = f" {provider_reason(exc)}" if isinstance(exc, httpx.HTTPStatusError) else ""
        raise HTTPException(
            status_code=502, detail=f"Couldn't get the model list from {company(provider)}.{said}") from exc


async def _listed_one(provider: str, body: MediaModelRef) -> ListedModel:
    found = next((m for m in await _listed(provider, body.kind) if m.model_id == body.model_id), None)
    if found is None:
        raise HTTPException(status_code=404, detail=f"{company(provider)} doesn't offer {body.model_id} to your key.")
    return found


def _known(provider: str, kind: str) -> dict[str, MediaModel]:
    return {row.model_id: row for row in MediaModelStore().rows(provider=provider, added_only=False)
            if row.kind == kind}


def _proven(provider: str, row: MediaModel | None) -> bool:
    if media_provider_registry.capabilities(provider).list_names_kinds:
        return True
    return row is not None and row.tested_at is not None


@router.get("", response_model=MediaModelLibraryResponse)
async def list_media_models(background: BackgroundTasks):
    """The library. When a provider's answer is old it is asked again after this
    reply, and a change reaches every window as ``media_models_changed``."""
    rows = await asyncio.to_thread(MediaModelStore().rows)
    background.add_task(_refresh_and_publish, rows)
    return await asyncio.to_thread(read_library)


@router.get("/available", response_model=ListedMediaModelsResponse, dependencies=_SERVICE)
async def list_available_models(provider: str = Query(), kind: str = Query(pattern="^(image|video)$")):
    """The models this installation's key can use at one provider, asked now."""
    provider = await asyncio.to_thread(_provider, provider, kind)
    listed = await _listed(provider, kind)
    known = await asyncio.to_thread(_known, provider, kind)
    models = []
    for model in listed:
        row = known.get(model.model_id)
        models.append(ListedMediaModelResponse(
            model_id=model.model_id,
            display_name=row.display_name if row else model.display_name or display_name(model.model_id),
            image_input=model.image_input if model.image_input is not None or row is None else row.image_input,
            price_usd=model.price_usd,
            shutdown_date=model.shutdown_date.isoformat() if model.shutdown_date else None,
            added=row is not None and row.added,
            proven=_proven(provider, row),
            seconds=row.seconds if row else None,
        ))
    return ListedMediaModelsResponse(models=models)


@router.post("/test", response_model=MediaModelTestResponse, dependencies=_SERVICE)
async def test_media_model(body: MediaModelRef):
    """Have a model change the sample photo once. The provider charges for it.

    Only for a provider whose list doesn't say what a model makes. Nothing is added.
    """
    provider = await asyncio.to_thread(_provider, body.provider, body.kind)
    if body.kind != "image" or media_provider_registry.capabilities(provider).list_names_kinds:
        raise HTTPException(status_code=400, detail=f"{company(provider)} already says what this model makes.")
    listed = await _listed_one(provider, body)
    sample = _data_url(files("llm_bawt.media").joinpath("sample_photo.png").read_bytes())
    client = media_provider_registry.create_client(provider, body.kind)
    started = time.monotonic()
    try:
        made = await client.generate(prompt=TEST_PROMPT, media_type=body.kind, model=body.model_id,
                                     source_image=sample, aspect_ratio="1:1", resolution="1k")
        if not made.media_url:
            raise ValueError("no picture came back")
        picture = await client.download(made.media_url)
    except (httpx.HTTPError, ValueError) as exc:
        logger.info("Test picture with %s failed: %s", body.model_id, type(exc).__name__)
        reason = provider_reason(exc).strip().rstrip(".") or type(exc).__name__
        return MediaModelTestResponse(
            ok=False, message=f"{body.model_id} didn't make a picture: {reason}. Nothing was added.")
    finally:
        await client.close()
    seconds = round(time.monotonic() - started, 1)
    await asyncio.to_thread(MediaModelStore().save_test, provider, body.kind, listed, seconds)
    return MediaModelTestResponse(ok=True, seconds=seconds, sample=sample, result=_data_url(picture))


def _data_url(raw: bytes) -> str:
    return f"data:image/{image_format(raw) or 'png'};base64,{base64.b64encode(raw).decode('ascii')}"


@router.post("", response_model=MediaModelLibraryResponse, dependencies=_SERVICE)
async def add_media_model(body: MediaModelAdd):
    provider = await asyncio.to_thread(_provider, body.provider, body.kind)
    listed = await _listed_one(provider, body)
    known = await asyncio.to_thread(_known, provider, body.kind)
    if not _proven(provider, known.get(body.model_id)):
        raise HTTPException(status_code=409, detail=f"Make a test picture with {body.model_id} before adding it.")
    store = MediaModelStore()
    await _change(store.add, provider, body.kind, listed, make_default=body.make_default)
    return await publish_library()


@router.patch("/{row_id}", response_model=MediaModelLibraryResponse, dependencies=_SERVICE)
async def change_media_model(row_id: int, body: MediaModelPatch):
    store = MediaModelStore()
    if body.display_name is not None:
        name = body.display_name.strip()
        if not name:
            raise HTTPException(status_code=400, detail="Give the model a name.")
        await _change(store.rename, row_id, name)
    if body.is_default:
        await _change(store.set_default, row_id)
    return await publish_library()


@router.delete("/{row_id}", response_model=MediaModelLibraryResponse, dependencies=_SERVICE)
async def remove_media_model(row_id: int):
    await _change(MediaModelStore().remove, row_id)
    return await publish_library()


async def _change(action, *args, **options) -> None:
    try:
        await asyncio.to_thread(action, *args, **options)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except MediaModelGone as exc:
        raise HTTPException(status_code=410, detail=str(exc)) from exc
    except MediaModelError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
