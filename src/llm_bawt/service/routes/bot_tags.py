"""Bot tag catalog and assignment routes (TASK-1329 S5, BOT_TAGS.md §8).

Tags are operator data. MCP's one catalog write is ``bots_role_create``, which
adds a role without capabilities; callers authenticate like the
rest of ``/v1/*`` (docs/API_AUTH.md). Assignments are set through
``PATCH /v1/bots/{slug}/profile`` (``tags``); this module edits role tags and
removes single assignments, including those of a bot whose profile is gone.
"""
from __future__ import annotations

import asyncio
import logging

from fastapi import APIRouter, HTTPException

from ...bot_tags.errors import BotTagError
from ...bot_tags.store import BotTagStore, CatalogTag
from ...prompts.registry import PromptChanged
from ..dependencies import get_bot_profile_store, get_service
from . import settings as profile_routes
from .instruction_guard import WRITES_INSTRUCTIONS
from ..schemas import (
    BotTagAssignmentRemovedResponse,
    BotTagCatalogResponse,
    BotTagCreateRequest,
    BotTagInstructionsRequest,
    BotTagPatchRequest,
    BotTagResponse,
    BotTagUse,
)

logger = logging.getLogger(__name__)

router = APIRouter()


def bot_tag_store() -> BotTagStore:
    """The tag store on the profile store's engine (its bootstrap made the tables)."""
    engine = get_bot_profile_store(get_service().config).engine
    if engine is None:
        raise HTTPException(status_code=503, detail="Bot profiles DB unavailable")
    return BotTagStore(engine)


def _response(tag: CatalogTag) -> BotTagResponse:
    return BotTagResponse(
        slug=tag.slug, name=tag.name, description=tag.description, kind=tag.kind,
        prompt_key=tag.prompt_key, capabilities=list(tag.capabilities), color=tag.color,
        system=tag.system,
        used_by=[BotTagUse(bot=u.bot, has_profile=u.has_profile) for u in tag.used_by],
        created_at=tag.created_at, updated_at=tag.updated_at)


async def _run(fn, *args):
    """A store call off the event loop, with its typed failure as the HTTP status."""
    try:
        return await asyncio.to_thread(fn, *args)
    except BotTagError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    except PromptChanged as exc:
        raise HTTPException(status_code=409, detail=exc.detail) from exc


@router.get("/v1/bot-tags", response_model=BotTagCatalogResponse, tags=["System"])
async def list_bot_tags():
    """Every catalog tag with the bots that carry it (profile-less ones included)."""
    store = bot_tag_store()
    tags = [_response(t) for t in await _run(store.catalog)]
    return BotTagCatalogResponse(data=tags, capabilities=await asyncio.to_thread(_capabilities))


def _capabilities() -> list[dict]:
    """The capability registry with the setting-named ones resolved; code-only when settings fail."""
    from ...bot_tags.capabilities import registry
    try:
        from ..dependencies import get_runtime_settings_store
        settings = get_runtime_settings_store(get_service().config).get_scope_settings("global", "*")
    except Exception:  # noqa: BLE001 - the picker still lists the code-read ones
        logger.warning("bot-tags: runtime settings unreadable; capability registry without them",
                       exc_info=True)
        settings = {}
    return registry(settings)


@router.post("/v1/bot-tags", dependencies=WRITES_INSTRUCTIONS, response_model=BotTagResponse, status_code=201,
             tags=["System"])
async def create_bot_tag(request: BotTagCreateRequest):
    """Create a role tag, with its instructions when given. 409 when the slug exists (behaviour slugs always do)."""
    store = bot_tag_store()
    tag = await _run(lambda: store.create_role(
        request.slug, request.name, request.description, request.prompt_key,
        request.capabilities, request.color, request.instructions, request.updated_by))
    return _response(tag)


async def _announce_assignments_changed(tag: CatalogTag) -> None:
    """Cached Bot objects carry tag slugs; refresh them and tell each holder's UI."""
    service = get_service()
    await asyncio.to_thread(profile_routes._reload_bot_registry)
    for use in tag.used_by:
        await profile_routes._publish_bot_profile_changed(service, use.bot)


@router.patch("/v1/bot-tags/{slug}", dependencies=WRITES_INSTRUCTIONS, response_model=BotTagResponse, tags=["System"])
async def patch_bot_tag(slug: str, request: BotTagPatchRequest):
    """Edit a role tag; a new ``slug`` renames it with its assignments. System rows → 409."""
    store = bot_tag_store()
    changes = {name: getattr(request, name) for name in request.model_fields_set}
    tag = await _run(store.update_role, slug, changes)
    if tag.slug != slug:
        await _announce_assignments_changed(tag)
    return _response(tag)


@router.put("/v1/bot-tags/{slug}/instructions", dependencies=WRITES_INSTRUCTIONS, response_model=BotTagResponse,
            tags=["System"])
async def put_bot_tag_instructions(slug: str, request: BotTagInstructionsRequest):
    """Save a role tag's instructions as a versioned global prompt.

    The first save allocates the tag's ``prompt_key``; later saves add versions.
    """
    store = bot_tag_store()
    return _response(await _run(store.save_instructions, slug, request.body, request.updated_by,
                                request.expected_body))


@router.delete("/v1/bot-tags/{slug}/instructions", dependencies=WRITES_INSTRUCTIONS, response_model=BotTagResponse,
               tags=["System"])
async def delete_bot_tag_instructions(slug: str):
    """Detach a role tag's instructions; the registry prompt and its history stay."""
    store = bot_tag_store()
    return _response(await _run(store.clear_instructions, slug))


@router.delete("/v1/bot-tags/{slug}", dependencies=WRITES_INSTRUCTIONS, tags=["System"])
async def delete_bot_tag(slug: str):
    """Delete an unassigned role tag. 409 for a system tag or one still assigned."""
    store = bot_tag_store()
    await _run(store.delete_role, slug)
    return {"deleted": slug}


@router.delete("/v1/bot-tags/{slug}/assignments/{bot}", dependencies=WRITES_INSTRUCTIONS,
               response_model=BotTagAssignmentRemovedResponse, tags=["System"])
async def delete_bot_tag_assignment(slug: str, bot: str):
    """Remove one assignment; works for a bot whose profile row is gone (BOT_TAGS.md §6)."""
    service = get_service()
    store = bot_tag_store()
    removed = await _run(store.unassign, slug, bot)
    # Cached Bot objects carry tags; the resolver reads fresh either way.
    await asyncio.to_thread(profile_routes._reload_bot_registry)
    await profile_routes._publish_bot_profile_changed(service, removed.bot)
    return BotTagAssignmentRemovedResponse(tag=removed.tag, bot=removed.bot,
                                           has_profile=removed.has_profile)
