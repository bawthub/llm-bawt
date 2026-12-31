"""Unified profile routes."""

from datetime import timezone
from typing import Annotated, Any

from sqlalchemy import func
from sqlmodel import Session, select

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, Request, Response
from pydantic import BaseModel

from ..dependencies import attribute_to_response, get_profile_manager, get_service
from ..logging import get_service_logger
from ..http_errors import internal_error
from ...profiles import ALL_ROWS, EntityType, visible_to
from ...sessions.private_attachments import bot_is_private
from ..profile_summary import regenerate_summary
from .bot_visibility import current_view
from .instruction_guard import WRITES_A_FACT, WRITES_PROFILE_TEXT
from .service_auth import NO_STORE, LimitedTo, require_service_token
from .settings import _publish_bot_profile_changed, signed_bot
from .uploads import MAX_RAW_UPLOAD_BYTES, decode_data_url
from ..schemas import (
    ProfileAttributeUpdateRequest,
    ProfileAttributeListResponse,
    ProfileAttributeUpsertRequest,
    ProfileDetail,
    ProfileListResponse,
    ProfileSummaryRegenerateRequest,
    ProfileSummaryRegenerated,
    ProfileUpdateRequest,
    UserProfileAttribute,
)

router = APIRouter()
log = get_service_logger(__name__)


def _viewer(request: Request) -> Any:
    """Whose private entries this caller may see: a bot only its own, anyone else every bot's (TASK-4603)."""
    return signed_bot(request) or ALL_ROWS


#: As a route parameter: ``viewer: Viewer = ALL_ROWS``. Every route that returns or changes entries takes it.
Viewer = Annotated[Any, Depends(_viewer)]


@router.post(
    "/v1/internal/profile-summary/regenerate",
    response_model=ProfileSummaryRegenerated,
    dependencies=[Depends(require_service_token)],
    tags=["Profiles"],
)
def regenerate_profile_summary(request: ProfileSummaryRegenerateRequest, response: Response):
    """Regenerate a user's or bot's summary for the trusted caller, which checked who may change it."""
    response.headers.update(NO_STORE)
    return regenerate_summary(get_service(), EntityType(request.entity_type), request.entity_id)


def _hidden(limited: str | None, entity_id) -> bool:
    """Whether this user's profile is someone else's to a person kept to their own."""
    return limited is not None and str(entity_id).strip().lower() != limited.strip().lower()


def _get_profile_detail(manager, entity_type_enum, entity_type: str, entity_id: str, viewer: Any) -> ProfileDetail:
    missing = f"{entity_type.capitalize()} '{entity_id}' not found"
    profile = manager.get_profile(entity_type_enum, entity_id)
    if not profile:
        raise HTTPException(status_code=404, detail=missing)
    if entity_type == "bot":
        current_view().require(entity_id, missing)

    attributes = manager.get_all_attributes(entity_type_enum, entity_id, viewer)
    return _profile_detail_from(profile, attributes, entity_type, entity_id)


def _profile_detail_from(profile, attributes, entity_type: str, entity_id: str) -> ProfileDetail:
    # A bot's summary and attributes go into its instructions, which only an admin sees.
    withheld = entity_type == "bot" and current_view().limited
    return ProfileDetail(
        entity_type=entity_type,
        entity_id=entity_id,
        email=profile.email,
        is_service=profile.is_service,
        display_name=profile.display_name,
        description=profile.description,
        color=profile.color,
        avatar=profile.avatar,
        avatar_render=profile.avatar_render,
        summary=None if withheld else profile.summary,
        summary_updated_at=(profile.summary_updated_at.replace(tzinfo=timezone.utc).isoformat()
                            if profile.summary_updated_at and not withheld else None),
        attributes=[] if withheld else [attribute_to_response(attr) for attr in attributes],
        created_at=profile.created_at.isoformat() if profile.created_at else None,
    )


def _normalize_entity_type(entity_type: str | None) -> str | None:
    if entity_type is None:
        return None

    normalized = entity_type.lower()
    if normalized not in ("user", "bot"):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid entity_type '{entity_type}'. Must be 'user' or 'bot'.",
        )
    return normalized


@router.get("/v1/profiles", response_model=ProfileListResponse, tags=["Profiles"])
def list_profiles(entity_type: str | None = None, entity_id: str | None = None, limited: LimitedTo = None,
                  viewer: Viewer = ALL_ROWS):
    """List profiles: every bot, and the users the caller may see (their own, or all for an admin).

    - /v1/profiles: list all user + bot profiles
    - /v1/profiles?entity_type=user|bot: list by type
    - entity_id narrows the result to that entity's profiles (TASK-2279)
    """
    if entity_id is not None and not entity_id.strip():
        raise HTTPException(status_code=400, detail="entity_id must be nonblank")
    service = get_service()

    try:

        manager = get_profile_manager(service.config)
        normalized_entity_type = _normalize_entity_type(entity_type)

        result_profiles: list[ProfileDetail] = []
        wanted = entity_id.strip().lower() if entity_id is not None else None

        def _kept(profiles):
            if wanted is None:
                return profiles
            return [p for p in profiles if str(p.entity_id).strip().lower() == wanted]

        def _details(target_type, type_name: str) -> list[ProfileDetail]:
            # Reuse the listed rows and read all their attributes in one query.
            profiles = _kept(manager.list_profiles(target_type))
            if target_type == EntityType.USER:
                profiles = [p for p in profiles if not _hidden(limited, p.entity_id)]
            else:
                profiles = current_view().keep(profiles, lambda p: p.entity_id)
            attributes = manager.get_live_attributes_by_entity(
                target_type, [profile.entity_id for profile in profiles], viewer
            )
            return [
                _profile_detail_from(
                    profile,
                    attributes.get(str(profile.entity_id).lower().strip(), []),
                    type_name,
                    profile.entity_id,
                )
                for profile in profiles
            ]

        if normalized_entity_type:
            target_type = EntityType.USER if normalized_entity_type == "user" else EntityType.BOT
            result_profiles = _details(target_type, normalized_entity_type)
        else:
            result_profiles.extend(_details(EntityType.USER, "user"))
            result_profiles.extend(_details(EntityType.BOT, "bot"))

        return ProfileListResponse(profiles=result_profiles, total_count=len(result_profiles))
    except HTTPException:
        raise
    except Exception as e:
        raise internal_error(e, "Failed to list profiles") from e


@router.get("/v1/profiles/attribute", response_model=ProfileAttributeListResponse, tags=["Profiles"])
def list_profile_attributes(
    entity_type: str | None = Query(None, description="Filter by entity type: user or bot"),
    entity_id: str | None = Query(None, description="Filter by entity ID"),
    category: str | None = Query(None, description="Filter by attribute category"),
    key: str | None = Query(None, description="Filter by attribute key"),
    source: str | None = Query(None, description="Filter by attribute source"),
    min_confidence: float | None = Query(None, ge=0.0, le=1.0, description="Minimum confidence"),
    limit: int = Query(100, ge=1, le=500, description="Max rows to return"),
    offset: int = Query(0, ge=0, description="Pagination offset"),
    limited: LimitedTo = None,
    viewer: Viewer = ALL_ROWS,
):
    """List profile attributes with filters and pagination."""
    service = get_service()

    try:
        from ...profiles import ProfileAttribute

        manager = get_profile_manager(service.config)
        normalized_entity_type = _normalize_entity_type(entity_type)

        conditions: list = []
        if normalized_entity_type:
            target_type = EntityType.USER if normalized_entity_type == "user" else EntityType.BOT
            conditions.append(ProfileAttribute.entity_type == target_type)
        if limited is not None:
            # Their own only: a bot's go into its instructions, which are an admin's.
            conditions += [ProfileAttribute.entity_type == EntityType.USER,
                           ProfileAttribute.entity_id == limited.strip().lower()]
        if entity_id:
            conditions.append(ProfileAttribute.entity_id == entity_id.strip().lower())
        if category:
            conditions.append(ProfileAttribute.category == category.strip().lower())
        if key:
            conditions.append(ProfileAttribute.key == key.strip().lower())
        if source:
            conditions.append(ProfileAttribute.source == source.strip().lower())
        if min_confidence is not None:
            conditions.append(ProfileAttribute.confidence >= min_confidence)

        statement = visible_to(select(ProfileAttribute), viewer)
        count_statement = visible_to(select(func.count()).select_from(ProfileAttribute), viewer)
        if conditions:
            statement = statement.where(*conditions)
            count_statement = count_statement.where(*conditions)

        statement = statement.order_by(ProfileAttribute.updated_at.desc())

        with Session(manager.engine) as session:
            total_count = int(session.exec(count_statement).one() or 0)
            rows = session.exec(statement.offset(offset).limit(limit)).all()

        return ProfileAttributeListResponse(
            attributes=[attribute_to_response(attr) for attr in rows],
            total_count=total_count,
            filters={
                "entity_type": normalized_entity_type,
                "entity_id": entity_id,
                "category": category,
                "key": key,
                "source": source,
                "min_confidence": min_confidence,
                "limit": limit,
                "offset": offset,
            },
        )
    except HTTPException:
        raise
    except Exception as e:
        raise internal_error(e, "Failed to list profile attributes") from e


@router.get("/v1/profiles/lookup", tags=["Profiles"])
def lookup_profile_by_email(
    email: str = Query(..., description="Email address to look up"), limited: LimitedTo = None,
):
    """Look up a user profile by email address. Returns entity_id mapping."""
    service = get_service()

    try:
        
        manager = get_profile_manager(service.config)
        profile = manager.get_profile_by_email(email)
        if not profile or _hidden(limited, profile.entity_id):
            return {"found": False, "email": email, "entity_id": None}

        return {
            "found": True,
            "email": email,
            "entity_id": profile.entity_id,
            "display_name": profile.display_name,
        }
    except Exception as e:
        raise internal_error(e, f"Failed to look up profile by email '{email}'") from e


@router.get("/v1/profiles/{entity_id}", response_model=ProfileDetail, tags=["Profiles"])
def get_profile(entity_id: str, limited: LimitedTo = None, viewer: Viewer = ALL_ROWS):
    """Get one profile by ID (auto-detect user vs bot)."""
    service = get_service()

    try:

        manager = get_profile_manager(service.config)

        user_profile = manager.get_profile(EntityType.USER, entity_id)
        if user_profile and not _hidden(limited, entity_id):
            return _get_profile_detail(manager, EntityType.USER, "user", entity_id, viewer)

        bot_profile = manager.get_profile(EntityType.BOT, entity_id)
        if bot_profile and current_view().sees(entity_id):
            return _get_profile_detail(manager, EntityType.BOT, "bot", entity_id, viewer)

        raise HTTPException(status_code=404, detail=f"No profile found for entity '{entity_id}'")
    except HTTPException:
        raise
    except Exception as e:
        raise internal_error(e, f"Failed to get profile '{entity_id}'") from e


@router.get("/v1/profiles/{entity_type}/{entity_id}", response_model=ProfileDetail, tags=["Profiles"])
def get_typed_profile(entity_type: str, entity_id: str, limited: LimitedTo = None, viewer: Viewer = ALL_ROWS):
    """Get one profile by explicit entity type and ID."""
    service = get_service()

    try:

        normalized_entity_type = _normalize_entity_type(entity_type)
        if normalized_entity_type is None:
            raise HTTPException(status_code=400, detail="entity_type is required")

        manager = get_profile_manager(service.config)
        target_type = EntityType.USER if normalized_entity_type == "user" else EntityType.BOT
        if target_type == EntityType.USER and _hidden(limited, entity_id):
            raise HTTPException(status_code=404, detail=f"User '{entity_id}' not found")
        return _get_profile_detail(manager, target_type, normalized_entity_type, entity_id, viewer)
    except HTTPException:
        raise
    except Exception as e:
        raise internal_error(e, f"Failed to get {entity_type} profile '{entity_id}'") from e


class PortraitUpload(BaseModel):
    data_url: str


def _portrait_bot(slug: str, request: Request) -> str:
    """The bot whose portrait this is. A private bot's is out of other bots' reach."""
    from ...bots import get_bot

    bot_id = slug.strip().lower()
    if get_bot(bot_id) is None:
        raise HTTPException(status_code=404, detail=f"Bot '{slug}' not found")
    caller = signed_bot(request)
    if caller and caller != bot_id and bot_is_private(bot_id):
        raise HTTPException(status_code=403, detail="That bot is private")
    return bot_id


@router.get("/v1/profiles/bot/{slug}/portrait", tags=["Profiles"])
def get_bot_portrait(slug: str, request: Request):
    """The picture the bot makes selfies from (TASK-4121)."""
    from ...media.bot_portraits import MIME, portrait_store

    portrait = portrait_store(get_service().config).get(_portrait_bot(slug, request))
    if portrait is None:
        raise HTTPException(status_code=404, detail="No portrait", headers=NO_STORE)
    return Response(portrait.image, media_type=MIME,
                    headers={**NO_STORE, "X-Content-Type-Options": "nosniff"})


@router.put("/v1/profiles/bot/{slug}/portrait", tags=["Profiles"])
def put_bot_portrait(slug: str, body: PortraitUpload, request: Request, after: BackgroundTasks):
    """Set or replace the portrait."""
    from ...media.bot_portraits import portrait_store

    bot_id = _portrait_bot(slug, request)
    raw, _mime = decode_data_url(body.data_url)
    if len(raw) > MAX_RAW_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Pick a picture under 15 MB.")
    try:
        version = portrait_store(get_service().config).save(bot_id, raw).version
    except ValueError as e:
        raise HTTPException(status_code=415, detail="That file isn't a picture we can read. "
                                                    "Use a JPEG, PNG, GIF or WebP.") from e
    after.add_task(_publish_bot_profile_changed, get_service(), bot_id, portrait=version)
    return {"ok": True, "portrait": version}


@router.post("/v1/profiles/bot/{slug}/portrait/undo", tags=["Profiles"])
def undo_bot_portrait(slug: str, request: Request, after: BackgroundTasks):
    """Put back the portrait the current one replaced. A second undo returns to the newer one."""
    from ...media.bot_portraits import portrait_store

    bot_id = _portrait_bot(slug, request)
    version = portrait_store(get_service().config).undo(bot_id)
    if version is None:
        raise HTTPException(status_code=409, detail="There is no earlier portrait to go back to")
    after.add_task(_publish_bot_profile_changed, get_service(), bot_id, portrait=version)
    return {"ok": True, "portrait": version}


@router.delete("/v1/profiles/bot/{slug}/portrait", tags=["Profiles"])
def delete_bot_portrait(slug: str, request: Request, after: BackgroundTasks):
    """Remove the portrait; the bot can't send selfies any more."""
    from ...media.bot_portraits import portrait_store

    bot_id = _portrait_bot(slug, request)
    removed = portrait_store(get_service().config).delete(bot_id)
    after.add_task(_publish_bot_profile_changed, get_service(), bot_id, portrait=None)
    return {"ok": removed, "portrait": None}


@router.patch("/v1/profiles/attribute/{attribute_id}", dependencies=WRITES_A_FACT,
              response_model=UserProfileAttribute, tags=["Profiles"])
def update_profile_attribute(attribute_id: int, request: ProfileAttributeUpdateRequest, viewer: Viewer = ALL_ROWS):
    """Update a profile attribute by its ID."""
    service = get_service()

    try:
        
        if request.value is None and request.confidence is None and request.source is None:
            raise HTTPException(status_code=400, detail="Provide at least one field: value, confidence, or source")

        manager = get_profile_manager(service.config)
        updated = manager.update_attribute_by_id(
            attribute_id=attribute_id,
            value=request.value,
            confidence=request.confidence,
            source=request.source,
            viewer_bot_id=viewer,
        )
        if not updated:
            raise HTTPException(status_code=404, detail=f"Attribute with ID {attribute_id} not found")

        return attribute_to_response(updated)
    except HTTPException:
        raise
    except Exception as e:
        raise internal_error(e, "Failed to update profile attribute") from e


@router.patch("/v1/profiles/{entity_type}/{entity_id}", dependencies=WRITES_PROFILE_TEXT,
              response_model=ProfileDetail, tags=["Profiles"])
def update_typed_profile(entity_type: str, entity_id: str, request: ProfileUpdateRequest,
                         viewer: Viewer = ALL_ROWS):
    """Update core profile fields by explicit entity type and ID."""
    service = get_service()

    try:

        normalized_entity_type = _normalize_entity_type(entity_type)
        if normalized_entity_type is None:
            raise HTTPException(status_code=400, detail="entity_type is required")

        target_type = EntityType.USER if normalized_entity_type == "user" else EntityType.BOT
        manager = get_profile_manager(service.config)
        avatar_render = None
        if request.avatar is not None:
            from ...media.avatar import resolve_avatar_render

            avatar_render = resolve_avatar_render(request.avatar) or ""

        profile = manager.update_profile(
            target_type,
            entity_id,
            display_name=request.display_name,
            description=request.description,
            summary=request.summary,
            email=request.email,
            color=request.color,
            avatar=request.avatar,
            avatar_render=avatar_render,
            is_service=request.is_service,
        )

        if not profile:
            manager.get_or_create_profile(target_type, entity_id)
            profile = manager.update_profile(
                target_type,
                entity_id,
                display_name=request.display_name,
                description=request.description,
                summary=request.summary,
                email=request.email,
                color=request.color,
                avatar=request.avatar,
                avatar_render=avatar_render,
                is_service=request.is_service,
            )

        if not profile:
            raise HTTPException(status_code=500, detail="Failed to update profile")

        return _get_profile_detail(manager, target_type, normalized_entity_type, entity_id, viewer)
    except HTTPException:
        raise
    except Exception as e:
        raise internal_error(e, f"Failed to update {entity_type} profile '{entity_id}'") from e


@router.post("/v1/profiles/attribute", dependencies=WRITES_A_FACT,
             response_model=UserProfileAttribute, tags=["Profiles"])
def upsert_profile_attribute(request: ProfileAttributeUpsertRequest):
    """Create or update a profile attribute by entity identity and key."""
    service = get_service()

    try:

        manager = get_profile_manager(service.config)
        entity_type = EntityType.USER if request.entity_type == "user" else EntityType.BOT
        attr = manager.set_attribute(
            entity_type=entity_type,
            entity_id=request.entity_id,
            category=request.category,
            key=request.key,
            value=request.value,
            confidence=request.confidence,
            source=request.source,
        )
        return attribute_to_response(attr)
    except Exception as e:
        raise internal_error(e, "Failed to upsert profile attribute") from e


@router.delete("/v1/profiles/attribute/{attribute_id}", dependencies=WRITES_A_FACT, tags=["Profiles"])
def delete_profile_attribute(attribute_id: int, viewer: Viewer = ALL_ROWS):
    """Delete a profile attribute by its ID."""
    service = get_service()

    try:
        
        manager = get_profile_manager(service.config)

        attr = manager.get_attribute_by_id(attribute_id, viewer)
        if not attr:
            raise HTTPException(status_code=404, detail=f"Attribute with ID {attribute_id} not found")

        success = manager.delete_attribute_by_id(attribute_id)
        if success:
            return {
                "success": True,
                "message": f"Deleted attribute {attr.category}.{attr.key} from {attr.entity_type}/{attr.entity_id}",
                "deleted": {
                    "id": attribute_id,
                    "entity_type": str(attr.entity_type),
                    "entity_id": attr.entity_id,
                    "category": attr.category,
                    "key": attr.key,
                    "value": attr.value,
                },
            }

        raise HTTPException(status_code=500, detail="Failed to delete attribute")
    except HTTPException:
        raise
    except Exception as e:
        raise internal_error(e, "Failed to delete profile attribute") from e
