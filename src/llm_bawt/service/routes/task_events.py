"""Relay BawtHub's committed task, project, health and auth-settings writes.

BawtHub owns task and project state and calls these after its outermost
transaction commits. The events go out on the existing global unified stream,
the same one ``bot_profile_changed`` uses, so every open window invalidates
its affected views. These are closed event types with narrow payloads, one
route each. There is no generic publish endpoint. Callers
authenticate like the rest of ``/v1/*`` (docs/API_AUTH.md).
"""

from __future__ import annotations

import json
import logging
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator, model_validator

from ..dependencies import get_service

logger = logging.getLogger(__name__)

router = APIRouter()

# A larger or unknown set is sent as null: invalidate every task view.
MAX_IDS = 100

# A BawtHub row id (cuid). Shared so the two events can't drift apart.
RowId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]{1,64}$")]

_CLOSED = ConfigDict(extra="forbid", strict=True, populate_by_name=False)


def _unique(value: list[str] | None, field: str) -> list[str] | None:
    if value is not None and len(set(value)) != len(value):
        raise ValueError(f"{field} must be unique")
    return value


class TaskChangedEvent(BaseModel):
    """``{"_type": "task_changed", "task_ids": [AgentTask.id, ...] | null}``."""

    model_config = _CLOSED

    type: Literal["task_changed"] = Field(alias="_type")
    # Required, but null is a valid value ("everything may have changed").
    task_ids: list[RowId] | None = Field(min_length=1, max_length=MAX_IDS)
    # TASK-3180: optional BLOCKED total after the write, so open UIs update the
    # Tasks badge in place instead of re-counting.
    blocked_count: int | None = Field(default=None, ge=0)
    # Its read stamp (database clock, epoch ms): counts can be published out
    # of order, and UIs drop one older than a count they already applied.
    # Not strict: a whole-millisecond stamp arrives as a JSON integer.
    blocked_count_at: float | None = Field(default=None, gt=0, strict=False)
    # TASK-3987: the board rows after the write, read with the count and under
    # the same stamp, so open boards patch them in instead of reloading every
    # task. An id with no row is a deleted task. BawtHub owns their shape; this
    # relay only bounds the size.
    rows: list[dict] | None = Field(default=None, max_length=MAX_IDS)

    @model_validator(mode="after")
    def _count_stamp_and_rows_together(self) -> "TaskChangedEvent":
        if (self.blocked_count is None) != (self.blocked_count_at is None):
            raise ValueError("blocked_count and blocked_count_at go together")
        if self.rows is not None and (self.task_ids is None or self.blocked_count_at is None):
            raise ValueError("rows need task_ids and blocked_count_at")
        return self

    @field_validator("rows")
    @classmethod
    def _bounded(cls, value: list[dict] | None) -> list[dict] | None:
        return _bounded_snapshot(value, "rows")

    @field_validator("task_ids")
    @classmethod
    def _unique_ids(cls, value: list[str] | None) -> list[str] | None:
        return _unique(value, "task_ids")

    def to_event(self) -> dict:
        event: dict = {"_type": "task_changed", "task_ids": self.task_ids}
        if self.blocked_count is not None:
            event["blocked_count"] = self.blocked_count
            event["blocked_count_at"] = self.blocked_count_at
        if self.rows is not None:
            event["rows"] = self.rows
        return event


class ProjectChangedEvent(BaseModel):
    """``{"_type": "project_changed", "project_ids": [AgentProject.id, ...] | null}``."""

    model_config = _CLOSED

    type: Literal["project_changed"] = Field(alias="_type")
    # Required, but null is a valid value ("everything may have changed").
    project_ids: list[RowId] | None = Field(min_length=1, max_length=MAX_IDS)

    @field_validator("project_ids")
    @classmethod
    def _unique_ids(cls, value: list[str] | None) -> list[str] | None:
        return _unique(value, "project_ids")

    def to_event(self) -> dict:
        return {"_type": "project_changed", "project_ids": self.project_ids}


async def _publish(event: dict, what: str) -> dict:
    """Publish on the global unified stream; 503 if it is down."""
    subscriber = getattr(get_service(), "_redis_subscriber", None)
    if subscriber is None:
        logger.warning("%s change not published: the event stream is unavailable", what.capitalize())
        raise HTTPException(status_code=503, detail=f"{what} event stream unavailable")
    stream_id = await subscriber.publish_global_config_event(event)
    if stream_id is None:
        # publish_tool_event already logged the Redis error.
        raise HTTPException(status_code=503, detail=f"{what} event stream unavailable")
    return {"stream_id": stream_id}


async def _publish_user_rows(user_id: str, event: dict, what: str) -> dict:
    subscriber = getattr(get_service(), "_redis_subscriber", None)
    stream_id = None if subscriber is None else await subscriber.publish_user_rows_event(user_id, event)
    if stream_id is None:
        raise HTTPException(status_code=503, detail=f"{what} event stream unavailable")
    return {"stream_id": stream_id}


@router.post("/v1/events/task-changed", status_code=status.HTTP_202_ACCEPTED, tags=["Events"])
async def publish_task_changed(event: TaskChangedEvent):
    """Tell open UIs these tasks changed. 503 if the event stream is down.

    Callers treat this as best-effort: the task write already committed, and
    the UI reconciles on SSE reconnect.
    """
    return await _publish(event.to_event(), "task")


@router.post("/v1/events/project-changed", status_code=status.HTTP_202_ACCEPTED, tags=["Events"])
async def publish_project_changed(event: ProjectChangedEvent):
    """Tell open UIs these projects were created, renamed or deleted.

    Best-effort, like task-changed. UIs treat it as a full task refresh,
    since task rows show their project's name and color.
    """
    return await _publish(event.to_event(), "project")


class HealthChangedEvent(BaseModel):
    """``{"_type": "health_changed", "status": "ok"|"degraded"|"down"}`` (TASK-2105 S4).

    BawtHub sends it when a health run's verdict differs from the last one.
    TASK-3210: ``health`` carries the whole verdict BawtHub's
    ``/api/system/health`` returns, so open UIs write it into their cache
    instead of refetching. BawtHub owns and validates its shape; this relay
    only bounds its size. ``non_admin_health`` is the same verdict as a
    non-admin may read it; each window is sent one of the two, as ``health``.
    """

    model_config = _CLOSED

    type: Literal["health_changed"] = Field(alias="_type")
    status: Literal["ok", "degraded", "down"]
    health: dict | None = None
    non_admin_health: dict | None = None

    @field_validator("health", "non_admin_health")
    @classmethod
    def _bounded(cls, value: dict | None) -> dict | None:
        return _bounded_snapshot(value, "health")

    def to_event(self) -> dict:
        event: dict = {"_type": "health_changed", "status": self.status}
        if self.health is not None:
            event["health"] = self.health
        if self.non_admin_health is not None:
            event["non_admin_health"] = self.non_admin_health
        return event


def health_for_viewer(event: dict, *, admin: bool) -> dict:
    """One window's ``health_changed``: the verdict its viewer may read, as ``health``.

    An event without a non-admin copy reaches a non-admin as the status alone,
    and the window then reads its own copy from BawtHub.
    """
    sent = {key: value for key, value in event.items() if key != "non_admin_health"}
    if admin:
        return sent
    sent.pop("health", None)
    limited = event.get("non_admin_health")
    return sent if limited is None else {**sent, "health": limited}


@router.post("/v1/events/health-changed", status_code=status.HTTP_202_ACCEPTED, tags=["Events"])
async def publish_health_changed(event: HealthChangedEvent):
    """Tell open UIs the system health verdict changed. Best-effort, like task-changed."""
    return await _publish(event.to_event(), "health")


# A snapshot BawtHub reads (health verdict, service inventory) is usually a
# few KB; the supported inventory bounds (16 services x 2,048 instances) reach
# ~300 KB. The cap sits well above that and only keeps a runaway payload off
# every window's stream.
MAX_SNAPSHOT_BYTES = 4 * 1024 * 1024


def _bounded_snapshot[T: dict | list[dict]](value: T | None, field: str) -> T | None:
    if value is not None and len(json.dumps(value, separators=(",", ":"))) > MAX_SNAPSHOT_BYTES:
        raise ValueError(f"{field} exceeds {MAX_SNAPSHOT_BYTES} bytes")
    return value


class ServicesChangedEvent(BaseModel):
    """``{"_type": "services_changed", "services": {...}}`` (TASK-3210).

    BawtHub sends it when the first-party service inventory moves (an
    instance added, replaced, or its state or health changed). ``services``
    is exactly what ``/api/system/ops/services`` returns, so the Services view
    replaces its rows from it without a refetch.
    """

    model_config = _CLOSED

    type: Literal["services_changed"] = Field(alias="_type")
    services: dict

    @field_validator("services")
    @classmethod
    def _bounded(cls, value: dict) -> dict:
        return _bounded_snapshot(value, "services")  # type: ignore[return-value]

    def to_event(self) -> dict:
        return {"_type": "services_changed", "services": self.services}


class OutsideAiChangedEvent(BaseModel):
    """``{"_type": "outside_ai_changed", "companies": [...]}`` (TASK-4766).

    BawtHub sends it when the list at ``GET /v1/outside-ai`` changes, with the
    whole list. It names no private bot, so every window may have it.
    """

    model_config = _CLOSED

    type: Literal["outside_ai_changed"] = Field(alias="_type")
    companies: list[dict] = Field(max_length=MAX_IDS)

    @field_validator("companies")
    @classmethod
    def _bounded(cls, value: list[dict]) -> list[dict]:
        return _bounded_snapshot(value, "companies")  # type: ignore[return-value]

    def to_event(self) -> dict:
        return {"_type": "outside_ai_changed", "companies": self.companies}


@router.post("/v1/events/outside-ai-changed", status_code=status.HTTP_202_ACCEPTED, tags=["Events"])
async def publish_outside_ai_changed(event: OutsideAiChangedEvent):
    """Send open UIs the changed list of outside AI companies. Best-effort, like task-changed."""
    return await _publish(event.to_event(), "outside AI")


@router.post("/v1/events/services-changed", status_code=status.HTTP_202_ACCEPTED, tags=["Events"])
async def publish_services_changed(event: ServicesChangedEvent):
    """Send open UIs the changed service inventory. Best-effort, like task-changed."""
    return await _publish(event.to_event(), "services")


class AuthSettingsChangedEvent(BaseModel):
    """Content-free invalidation; never carry credentials or provider metadata."""

    model_config = _CLOSED

    type: Literal["auth_settings_changed"] = Field(alias="_type")

    def to_event(self) -> dict:
        return {"_type": "auth_settings_changed"}


@router.post("/v1/events/auth-settings-changed", status_code=status.HTTP_202_ACCEPTED, tags=["Events"])
async def publish_auth_settings_changed(event: AuthSettingsChangedEvent):
    """Relay a committed sign-in configuration change on the existing stream."""
    return await _publish(event.to_event(), "auth settings")


# ── TASK-3183: events that carry the changed rows ───────────────────────────
#
# Open UIs patch their caches from these instead of refetching. Rows are
# exactly what the matching BawtHub read returns, so a patch and a reload
# converge. ``at`` is BawtHub's clock when it read the rows: a client keeps
# whichever of a reload or an event is newer (replays after a reconnect may
# arrive after the reload).

UserId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.@:-]{0,127}$")]
_ROWS = ConfigDict(extra="forbid", strict=True)
MAX_NOTIFICATION_ITEMS = 100


class NotificationRow(BaseModel):
    """One bell entry, shaped like BawtHub's GET /api/notifications item."""

    model_config = _ROWS

    id: RowId
    botId: Annotated[str, StringConstraints(min_length=1, max_length=128)]
    turnId: Annotated[str, StringConstraints(min_length=1, max_length=512)]
    title: Annotated[str, StringConstraints(max_length=2000)]
    body: Annotated[str, StringConstraints(max_length=20000)] | None
    severity: Literal["INFO", "WARNING", "CRITICAL"]
    kind: Annotated[str, StringConstraints(min_length=1, max_length=64)]
    createdAt: Annotated[str, StringConstraints(min_length=1, max_length=64)]
    readAt: Annotated[str, StringConstraints(min_length=1, max_length=64)] | None
    metadata: dict | None


class NotificationReadScope(BaseModel):
    """A committed mark-read: which unread entries it stamped, and when."""

    model_config = _ROWS

    read_at: Annotated[str, StringConstraints(min_length=1, max_length=64)]
    all: bool = False
    ids: list[RowId] = Field(default_factory=list, max_length=MAX_NOTIFICATION_ITEMS)
    bot_id: Annotated[str, StringConstraints(max_length=128)] | None = None
    approval_request_ids: list[Annotated[str, StringConstraints(min_length=1, max_length=256)]] = Field(
        default_factory=list, max_length=MAX_NOTIFICATION_ITEMS)


class NotificationChangedEvent(BaseModel):
    """``{"_type": "notification_changed", user_id, at, items, read, unread_by_bot}``.

    Goes only to ``user_id``'s windows (``user_rows:{user_id}``), never the
    global stream: it carries entry text.
    """

    model_config = _ROWS

    type: Literal["notification_changed"] = Field(alias="_type")
    user_id: UserId
    at: int = Field(ge=0)
    items: list[NotificationRow] = Field(default_factory=list, max_length=MAX_NOTIFICATION_ITEMS)
    read: NotificationReadScope | None = None
    # {botId: {INFO|WARNING|CRITICAL: count}}: the full unread aggregate.
    unread_by_bot: dict[str, dict[str, int]]
    # Entries that were deleted, by id.
    removed: list[RowId] = Field(default_factory=list, max_length=MAX_NOTIFICATION_ITEMS)
    # A changed row this event can't carry (BawtHub stores longer text than the
    # caps above): windows reload the bell instead of losing it.
    reload: bool = False

    def to_event(self) -> dict:
        event = self.model_dump(mode="json", by_alias=True)
        event["_type"] = "notification_changed"
        return event


@router.post("/v1/events/notification-changed", status_code=status.HTTP_202_ACCEPTED, tags=["Events"])
async def publish_notification_changed(event: NotificationChangedEvent):
    """Tell one user's open windows which bell entries changed, with the rows.

    Best-effort, like task-changed: the write already committed, and the bell
    reloads on the next resync.
    """
    return await _publish_user_rows(event.user_id, event.to_event(), "notification")


MAX_BOT_COLORS = 500


class BotColorRow(BaseModel):
    """One palette entry, shaped like BawtHub's GET /api/bot-colors row."""

    model_config = ConfigDict(extra="allow", strict=True)

    richName: Annotated[str, StringConstraints(min_length=1, max_length=128)]
    hex: Annotated[str, StringConstraints(min_length=1, max_length=32)]


class BotColorsChangedEvent(BaseModel):
    """``{"_type": "bot_colors_changed", at, colors: [...]}``: the whole palette.

    Bot colors are tenant-wide display settings every window already reads.
    """

    model_config = _ROWS

    type: Literal["bot_colors_changed"] = Field(alias="_type")
    at: int = Field(ge=0)
    colors: list[BotColorRow] = Field(max_length=MAX_BOT_COLORS)

    def to_event(self) -> dict:
        event = self.model_dump(mode="json", by_alias=True)
        event["_type"] = "bot_colors_changed"
        return event


@router.post("/v1/events/bot-colors-changed", status_code=status.HTTP_202_ACCEPTED, tags=["Events"])
async def publish_bot_colors_changed(event: BotColorsChangedEvent):
    """Relay a committed bot-color edit, with the full palette. Best-effort."""
    return await _publish(event.to_event(), "bot colors")


#: BawtHub caps a coordinator's own items at 4, but adds one per review card
#: waiting on a Playground item, with no cap.
MAX_LOOK_AT_ITEMS = 200


class LookAtRow(BaseModel):
    """One active "Look at" item, shaped like BawtHub's GET row (TASK-3335)."""

    model_config = _ROWS

    id: Annotated[str, StringConstraints(min_length=1, max_length=64)]
    text: Annotated[str, StringConstraints(min_length=1, max_length=500)]
    ask: Annotated[str, StringConstraints(min_length=1, max_length=500)] | None = None
    task: Annotated[str, StringConstraints(min_length=1, max_length=64)] | None = None
    link: Annotated[str, StringConstraints(min_length=1, max_length=2000)] | None
    #: Empty for a review card with no owner.
    setBy: Annotated[str, StringConstraints(max_length=64)]
    setAt: Annotated[str, StringConstraints(min_length=1, max_length=64)]
    dismissedAt: Annotated[str, StringConstraints(min_length=1, max_length=64)] | None


class LookAtChangedEvent(BaseModel):
    """``{"_type": "look_at_changed", user_id, at, items}``: the whole active list.

    Goes only to ``user_id``'s windows, like ``notification_changed``.
    """

    model_config = _ROWS

    type: Literal["look_at_changed"] = Field(alias="_type")
    user_id: UserId
    at: int = Field(ge=0)
    items: list[LookAtRow] = Field(max_length=MAX_LOOK_AT_ITEMS)

    def to_event(self) -> dict:
        event = self.model_dump(mode="json", by_alias=True)
        event["_type"] = "look_at_changed"
        return event


@router.post("/v1/events/look-at-changed", status_code=status.HTTP_202_ACCEPTED, tags=["Events"])
async def publish_look_at_changed(event: LookAtChangedEvent):
    """Tell one user's open windows their homepage Look at list. Best-effort."""
    return await _publish_user_rows(event.user_id, event.to_event(), "look-at")


class AvatarPresetRow(BaseModel):
    """One saved avatar preset, shaped like BawtHub's GET /api/avatar/presets row (TASK-3460)."""

    model_config = ConfigDict(extra="ignore", strict=True)

    id: Annotated[str, StringConstraints(min_length=1, max_length=64)]
    name: Annotated[str, StringConstraints(min_length=1, max_length=200)]
    meshVisibility: dict[str, bool]
    morphOverrides: dict[str, float]
    materialOverrides: dict | None = None


class AvatarPresetChangedEvent(BaseModel):
    """``{"_type": "avatar_preset_changed", user_id, at, modelPath, preset, by}``.

    A bot put a saved preset on the user's avatar; open viewers of ``modelPath``
    apply ``preset`` as if picked in the Presets panel. Only ``user_id``'s windows.
    """

    model_config = _ROWS

    type: Literal["avatar_preset_changed"] = Field(alias="_type")
    user_id: UserId
    at: int = Field(ge=0)
    modelPath: Annotated[str, StringConstraints(min_length=1, max_length=500)]
    preset: AvatarPresetRow
    by: Annotated[str, StringConstraints(min_length=1, max_length=64)]

    def to_event(self) -> dict:
        event = self.model_dump(mode="json", by_alias=True)
        event["_type"] = "avatar_preset_changed"
        return event


@router.post("/v1/events/avatar-preset-changed", status_code=status.HTTP_202_ACCEPTED, tags=["Events"])
async def publish_avatar_preset_changed(event: AvatarPresetChangedEvent):
    """Tell one user's open avatar viewers a bot changed the preset. Best-effort."""
    return await _publish_user_rows(event.user_id, event.to_event(), "avatar")


class AvatarModelChangedEvent(BaseModel):
    """``{"_type": "avatar_model_changed", user_id, at, modelPath}`` (TASK-3889).

    The user picked another avatar on one device; their open viewers on every
    device switch to it. Only ``user_id``'s windows.

    TASK-4741: ``scope`` says what changed: the user's ``default`` avatar,
    ``bot``'s own ``pin`` (null ``modelPath``: unpinned), or what ``bot`` wears
    just for ``now`` (nothing saved).
    """

    model_config = _ROWS

    type: Literal["avatar_model_changed"] = Field(alias="_type")
    user_id: UserId
    at: int = Field(ge=0)
    modelPath: Annotated[str, StringConstraints(min_length=1, max_length=500)] | None
    scope: Literal["default", "pin", "now"] = "default"
    bot: Annotated[str, StringConstraints(min_length=1, max_length=128)] | None = None

    @model_validator(mode="after")
    def _scope_names_its_bot(self) -> "AvatarModelChangedEvent":
        if (self.scope == "default") != (self.bot is None):
            raise ValueError("pin and now name a bot; default doesn't")
        if self.modelPath is None and self.scope != "pin":
            raise ValueError("only a removed pin has no modelPath")
        return self

    def to_event(self) -> dict:
        event = self.model_dump(mode="json", by_alias=True, exclude_unset=True)
        event["_type"] = "avatar_model_changed"
        return event


@router.post("/v1/events/avatar-model-changed", status_code=status.HTTP_202_ACCEPTED, tags=["Events"])
async def publish_avatar_model_changed(event: AvatarModelChangedEvent):
    """Tell one user's open avatar viewers another avatar was picked. Best-effort."""
    return await _publish_user_rows(event.user_id, event.to_event(), "avatar")


class AvatarClipTuningChangedEvent(BaseModel):
    """``{"_type": "avatar_clip_tuning_changed", user_id, at, modelPath, clipId, vetoedSlots, speed}``.

    TASK-3589: a vote changed one clip's stored tuning; that user's open
    viewers of ``modelPath`` apply the row. Only ``user_id``'s windows.
    """

    model_config = _ROWS

    type: Literal["avatar_clip_tuning_changed"] = Field(alias="_type")
    user_id: UserId
    at: int = Field(ge=0)
    modelPath: Annotated[str, StringConstraints(min_length=1, max_length=500)]
    clipId: Annotated[str, StringConstraints(min_length=1, max_length=300)]
    vetoedSlots: list[Annotated[str, StringConstraints(min_length=1, max_length=40)]] = Field(max_length=20)
    speed: float

    def to_event(self) -> dict:
        event = self.model_dump(mode="json", by_alias=True)
        event["_type"] = "avatar_clip_tuning_changed"
        return event


class FeedbackChangedEvent(BaseModel):
    """``{"_type": "feedback_changed", user_id, at, item | deletedId}`` (TASK-3646).

    One feedback item was created or changed (``item``, shaped like BawtHub's
    GET /api/feedback row) or deleted (``deletedId``); open feedback lists
    patch it in. Only ``user_id``'s windows.
    """

    model_config = _ROWS

    type: Literal["feedback_changed"] = Field(alias="_type")
    user_id: UserId
    at: int = Field(ge=0)
    item: dict | None = None
    deletedId: Annotated[str, StringConstraints(min_length=1, max_length=64)] | None = None

    @model_validator(mode="after")
    def _one_change(self):
        if (self.item is None) == (self.deletedId is None):
            raise ValueError("send exactly one of item or deletedId")
        if self.item is not None and len(json.dumps(self.item, default=str)) > 64_000:
            raise ValueError("item is too large to carry")
        return self

    def to_event(self) -> dict:
        event = self.model_dump(mode="json", by_alias=True, exclude_none=True)
        event["_type"] = "feedback_changed"
        return event


@router.post("/v1/events/avatar-clip-tuning-changed", status_code=status.HTTP_202_ACCEPTED, tags=["Events"])
async def publish_avatar_clip_tuning_changed(event: AvatarClipTuningChangedEvent):
    """Tell one user's open avatar viewers a clip's tuning changed. Best-effort."""
    return await _publish_user_rows(event.user_id, event.to_event(), "avatar")


@router.post("/v1/events/feedback-changed", status_code=status.HTTP_202_ACCEPTED, tags=["Events"])
async def publish_feedback_changed(event: FeedbackChangedEvent):
    """Tell one user's open feedback lists an item changed or was deleted. Best-effort."""
    return await _publish_user_rows(event.user_id, event.to_event(), "feedback")
